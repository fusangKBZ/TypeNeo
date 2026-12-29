package com.typeneo.ime.meeting

import android.Manifest
import android.annotation.SuppressLint
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Handler
import android.os.Looper
import android.os.ParcelFileDescriptor
import android.widget.Toast
import androidx.core.content.ContextCompat
import com.typeneo.ai.AiWorkerServicePort
import com.typeneo.ai.AndroidAsrSessionTransport
import com.typeneo.ai.AndroidSystemSpeechRecognizer
import com.typeneo.ai.AsrTranscribeResult
import com.typeneo.ai.ByokGateway
import com.typeneo.ai.CredentialAuthResult
import com.typeneo.ai.PrivacySanitizer
import com.typeneo.ai.SystemSpeechRecognizerCallback
import com.typeneo.ai.WorkerBinderAsrCallback
import com.typeneo.ai.gateway.AiGatewayCatalog
import com.typeneo.ai.gateway.AiGatewayRoutingStore
import com.typeneo.contracts.AiActionTxn
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AiTextClientPort
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.PrefStorePort
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.ScopedRead
import com.typeneo.ime.host.PermissionProxyActivity
import com.typeneo.ime.voice.AdaptiveSpeechVad
import com.typeneo.ime.voice.PcmAudioPreProcessor
import com.typeneo.worker.ModelPackKind
import com.typeneo.worker.ModelPackRegistry
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.ByteArrayOutputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * Pure-Kotlin chronological commit barrier for parallel async transcription chunks.
 * Completing a failed/empty chunk with `null` advances [nextSeq] so later chunks never wedge.
 */
internal class OrderedChunkCommitter<T> {
    private var nextSeq: Long = 0L
    private val pending = HashMap<Long, T?>()

    @Synchronized
    fun allocateSeq(): Long {
        return allocatedSeqCounter.also { allocatedSeqCounter++ }
    }

    private var allocatedSeqCounter: Long = 0L

    @Synchronized
    fun complete(seq: Long, value: T?): List<T> {
        if (seq < nextSeq) return emptyList()
        pending[seq] = value
        val emitted = mutableListOf<T>()
        while (pending.containsKey(nextSeq)) {
            val item = pending.remove(nextSeq)
            nextSeq++
            if (item != null) {
                emitted.add(item)
            }
        }
        return emitted
    }

    @Synchronized
    fun reset() {
        nextSeq = 0L
        allocatedSeqCounter = 0L
        pending.clear()
    }
}

/**
 * Strict 3-mode capture routing resolved from `ONLINE_ASR` scene binding.
 */
sealed interface MeetingCaptureMode {
    data object OfflineSenseVoice : MeetingCaptureMode
    data class CloudAsr(val providerId: String, val modelIdOverride: String? = null) : MeetingCaptureMode
    data object SystemAsr : MeetingCaptureMode
    data class Unavailable(val reason: String) : MeetingCaptureMode
}

/**
 * Coordinates continuous live microphone capture, silence-based VAD chunking,
 * real-time local SenseVoice `:ai_worker` transcription, single-flight live partial preview,
 * parallel sequence-ordered cloud ASR (`transcribeWavWithSpeakers`), consistent cross-chunk
 * acoustic speaker clustering, system-ASR fallback, in-panel engine switching, optional BYOK
 * meeting summary, and `.md` export.
 */
class MeetingRecorderController(
    private val context: Context,
    private val byokGateway: ByokGateway,
    private val asrTransport: AndroidAsrSessionTransport,
    private val aiTextClient: AiTextClientPort,
    private val prefStore: PrefStorePort? = null,
    private val modelPackRegistry: ModelPackRegistry? = null,
    private val aiGatewayRoutingStore: AiGatewayRoutingStore? = null,
    private val offlineWorkerProvider: () -> AiWorkerServicePort? = { null },
    private val prewarmOfflineWorker: () -> Unit = {},
    private val onRecordingStateChanged: (Boolean) -> Unit = {},
    private val speakerEmbeddingProvider: SpeakerEmbeddingProvider? = null,
    private val whisperModeProvider: () -> Boolean = { false },
    private val onToggleWhisperMode: ((Boolean) -> Unit)? = null,
) {
    private data class ChunkCommitPayload(
        val pcmBytes: ByteArray,
        val startOffsetMs: Long,
        val endOffsetMs: Long,
        val result: AsrTranscribeResult,
        val uttGen: Long,
    )

    private val appCtx = context.applicationContext ?: context
    private val mainHandler = Handler(Looper.getMainLooper())
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    private val cloudUploadExecutor = Executors.newFixedThreadPool(3) { r ->
        Thread(r, "typeneo-meeting-cloud").apply { isDaemon = true }
    }
    private val offlineDecodeExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "typeneo-meeting-offline").apply { isDaemon = true }
    }
    private val partialDecodeExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "typeneo-meeting-partial").apply { isDaemon = true }
    }
    private val pipeWriterExecutor = Executors.newCachedThreadPool { r ->
        Thread(r, "typeneo-meeting-pipe").apply { isDaemon = true }
    }

    private val clusterer = MeetingSpeakerClusterer(
        sampleRateHz = SAMPLE_RATE_HZ,
        embeddingProvider = speakerEmbeddingProvider,
    )
    private val committer = OrderedChunkCommitter<ChunkCommitPayload>()
    private val clusterLock = Any()

    private val segmentIdGen = AtomicLong(1L)
    private val sessionGen = AtomicLong(1L)
    private val captureGen = AtomicLong(1L)
    private val utteranceGen = AtomicLong(0L)
    private val summaryGen = AtomicLong(0L)
    private val offlineTxnIdGen = AtomicLong(1_000_000L)
    private val offlineCapIdGen = AtomicLong(1L)

    private val recordingFlag = AtomicBoolean(false)
    private val pausedFlag = AtomicBoolean(false)
    private val partialInFlight = AtomicBoolean(false)
    private val finalInFlightCount = AtomicInteger(0)
    private val offlineWorkerWarm = AtomicBoolean(false)

    private val _state = MutableStateFlow(
        MeetingState(
            neuralSpeakerIdReady = speakerEmbeddingProvider?.isAvailable == true,
            activeEngineLabel = computeActiveEngineLabel(byokGateway, modelPackRegistry, aiGatewayRoutingStore),
            activeEngineBinding = effectiveEngineBinding(byokGateway),
            availableEngines = buildEngineOptions(byokGateway, modelPackRegistry, aiGatewayRoutingStore),
            whisperPickupOn = whisperModeProvider(),
        ),
    )
    val state: StateFlow<MeetingState> = _state.asStateFlow()

    @Volatile
    private var captureThread: Thread? = null
    @Volatile
    private var pausedCaptureThread: Thread? = null
    @Volatile
    private var activeAudioRecord: AudioRecord? = null
    @Volatile
    private var activeCaptureMode: MeetingCaptureMode = MeetingCaptureMode.SystemAsr
    @Volatile
    private var sessionStartMs: Long = 0L
    @Volatile
    private var elapsedBeforePauseMs: Long = 0L
    @Volatile
    private var chunkStartOffsetMs: Long = 0L
    @Volatile
    private var systemRecognizer: AndroidSystemSpeechRecognizer? = null
    @Volatile
    private var activeSummaryTxnId: Long = -1L

    private val timerRunnable = object : Runnable {
        override fun run() {
            if (!recordingFlag.get()) return
            if (!pausedFlag.get()) {
                val nowElapsed = elapsedBeforePauseMs + (System.currentTimeMillis() - sessionStartMs)
                updateState { it.copy(elapsedMs = nowElapsed) }
            }
            mainHandler.postDelayed(this, 500L)
        }
    }

    fun hasMicPermission(): Boolean =
        ContextCompat.checkSelfPermission(appCtx, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    fun refreshAvailableEngines() {
        val options = buildEngineOptions(byokGateway, modelPackRegistry, aiGatewayRoutingStore)
        val activeLabel = computeActiveEngineLabel(byokGateway, modelPackRegistry, aiGatewayRoutingStore)
        val activeBinding = effectiveEngineBinding(byokGateway)
        val neuralReady = speakerEmbeddingProvider?.isAvailable == true
        val whisperOn = whisperModeProvider()
        updateState {
            it.copy(
                neuralSpeakerIdReady = neuralReady,
                availableEngines = options,
                activeEngineLabel = activeLabel,
                activeEngineBinding = activeBinding,
                whisperPickupOn = whisperOn,
            )
        }
    }

    fun toggleWhisperPickup(): Boolean {
        val current = if (onToggleWhisperMode != null) whisperModeProvider() else _state.value.whisperPickupOn
        val next = !current
        onToggleWhisperMode?.invoke(next)
        updateState { it.copy(whisperPickupOn = next) }
        return next
    }

    fun selectEngine(binding: RouteBinding): Boolean {
        val result = applyEngineSelection(
            binding = binding,
            byokGateway = byokGateway,
            prefStore = prefStore,
            modelPackRegistry = modelPackRegistry,
            aiGatewayRoutingStore = aiGatewayRoutingStore,
        )
        if (result.isFailure) {
            val reason = result.exceptionOrNull()?.message ?: "所选语音引擎不可用"
            updateState { it.copy(errorMessage = reason) }
            mainHandler.post { Toast.makeText(appCtx, reason, Toast.LENGTH_SHORT).show() }
            refreshAvailableEngines()
            return false
        }

        val options = buildEngineOptions(byokGateway, modelPackRegistry, aiGatewayRoutingStore)
        val activeLabel = computeActiveEngineLabel(byokGateway, modelPackRegistry, aiGatewayRoutingStore)
        val activeBinding = effectiveEngineBinding(byokGateway)
        val neuralReady = speakerEmbeddingProvider?.isAvailable == true
        val newMode = resolveCaptureMode()

        if (recordingFlag.get()) {
            // Bump generation BEFORE stopping previous capture so oldThread never flushes stale audio
            val mySessionGen = sessionGen.get()
            val myCaptureGen = captureGen.incrementAndGet()
            utteranceGen.incrementAndGet()
            synchronized(clusterLock) { committer.reset() }
            val prevThread = stopActiveCaptureOnly() ?: pausedCaptureThread
            pausedCaptureThread = null
            activeCaptureMode = newMode

            if (newMode is MeetingCaptureMode.Unavailable) {
                pausedFlag.set(true)
                onRecordingStateChanged(false)
                updateState {
                    it.copy(
                        isPaused = true,
                        audioLevel = 0f,
                        livePartialText = "",
                        neuralSpeakerIdReady = neuralReady,
                        activeEngineLabel = activeLabel,
                        activeEngineBinding = activeBinding,
                        availableEngines = options,
                        errorMessage = newMode.reason,
                        statusText = newMode.reason,
                    )
                }
                return true
            }

            if (shouldPrewarmOfflineWorker(newMode)) {
                runCatching { prewarmOfflineWorker() }
            }

            updateState {
                it.copy(
                    neuralSpeakerIdReady = neuralReady,
                    activeEngineLabel = activeLabel,
                    activeEngineBinding = activeBinding,
                    availableEngines = options,
                    livePartialText = "",
                    errorMessage = null,
                    statusText = if (pausedFlag.get()) "已暂停 · $activeLabel" else statusLabelForMode(newMode),
                )
            }

            if (!pausedFlag.get()) {
                launchCaptureForMode(newMode, mySessionGen, myCaptureGen, prevThread)
            } else {
                pausedCaptureThread = prevThread
            }
        } else {
            activeCaptureMode = newMode
            updateState {
                it.copy(
                    neuralSpeakerIdReady = neuralReady,
                    activeEngineLabel = activeLabel,
                    activeEngineBinding = activeBinding,
                    availableEngines = options,
                    errorMessage = null,
                    statusText = if (_state.value.segments.isEmpty()) {
                        "已切换：$activeLabel"
                    } else {
                        "已停止 · $activeLabel"
                    },
                )
            }
        }
        return true
    }

    fun startOrResume() {
        if (!hasMicPermission()) {
            PermissionProxyActivity.AndroidPermissionProxy(appCtx).requestPermission(
                permission = com.typeneo.contracts.RuntimePermissionKind.RECORD_AUDIO,
                rationale = "会议实时转写需要麦克风权限",
            ) { granted ->
                if (granted) {
                    mainHandler.post { startOrResume() }
                } else {
                    mainHandler.post {
                        Toast.makeText(appCtx, "未授予麦克风权限，无法开始监听", Toast.LENGTH_SHORT).show()
                    }
                }
            }
            return
        }

        val resolvedMode = resolveCaptureMode()
        refreshAvailableEngines()
        if (resolvedMode is MeetingCaptureMode.Unavailable) {
            updateState { it.copy(errorMessage = resolvedMode.reason, statusText = resolvedMode.reason) }
            mainHandler.post { Toast.makeText(appCtx, resolvedMode.reason, Toast.LENGTH_LONG).show() }
            return
        }

        if (recordingFlag.get() && pausedFlag.get()) {
            pausedFlag.set(false)
            sessionStartMs = System.currentTimeMillis()
            activeCaptureMode = resolvedMode
            val mySessionGen = sessionGen.get()
            val myCaptureGen = captureGen.incrementAndGet()
            utteranceGen.incrementAndGet()
            synchronized(clusterLock) { committer.reset() }
            val prevThread = stopActiveCaptureOnly() ?: pausedCaptureThread
            pausedCaptureThread = null
            updateState {
                it.copy(
                    isPaused = false,
                    errorMessage = null,
                    statusText = statusLabelForMode(resolvedMode),
                )
            }
            onRecordingStateChanged(true)
            if (shouldPrewarmOfflineWorker(resolvedMode)) {
                runCatching { prewarmOfflineWorker() }
            }
            launchCaptureForMode(resolvedMode, mySessionGen, myCaptureGen, prevThread)
            return
        }
        if (recordingFlag.get()) return

        val mySessionGen = sessionGen.get()
        val myCaptureGen = captureGen.incrementAndGet()
        utteranceGen.incrementAndGet()
        val startedAt = if (_state.value.startedAtMillis > 0L && _state.value.segments.isNotEmpty()) {
            _state.value.startedAtMillis
        } else {
            System.currentTimeMillis()
        }
        if (_state.value.segments.isEmpty()) {
            synchronized(clusterLock) {
                clusterer.reset()
                committer.reset()
            }
            elapsedBeforePauseMs = 0L
        } else {
            synchronized(clusterLock) { committer.reset() }
        }
        sessionStartMs = System.currentTimeMillis()
        recordingFlag.set(true)
        pausedFlag.set(false)
        activeCaptureMode = resolvedMode
        MeetingForegroundService.start(appCtx)
        onRecordingStateChanged(true)

        if (shouldPrewarmOfflineWorker(resolvedMode)) {
            runCatching { prewarmOfflineWorker() }
        }

        updateState {
            it.copy(
                isRecording = true,
                isPaused = false,
                startedAtMillis = startedAt,
                neuralSpeakerIdReady = speakerEmbeddingProvider?.isAvailable == true,
                whisperPickupOn = whisperModeProvider(),
                errorMessage = null,
                statusText = statusLabelForMode(resolvedMode),
            )
        }
        mainHandler.removeCallbacks(timerRunnable)
        mainHandler.postDelayed(timerRunnable, 500L)

        val prevThread = pausedCaptureThread
        pausedCaptureThread = null
        launchCaptureForMode(resolvedMode, mySessionGen, myCaptureGen, prevThread)
    }

    fun pause() {
        if (!recordingFlag.get() || pausedFlag.get()) return
        elapsedBeforePauseMs += (System.currentTimeMillis() - sessionStartMs)
        pausedFlag.set(true)
        utteranceGen.incrementAndGet()
        // Release AudioRecord / mic and system recognizer immediately while paused.
        pausedCaptureThread = stopActiveCaptureOnly()
        updateState { it.copy(isPaused = true, audioLevel = 0f, livePartialText = "", statusText = "已暂停") }
        onRecordingStateChanged(false)
    }

    fun stop() {
        if (!recordingFlag.get()) return
        if (!pausedFlag.get()) {
            elapsedBeforePauseMs += (System.currentTimeMillis() - sessionStartMs)
        }
        recordingFlag.set(false)
        pausedFlag.set(false)
        utteranceGen.incrementAndGet()
        mainHandler.removeCallbacks(timerRunnable)
        pausedCaptureThread = null
        stopActiveCaptureOnly()
        synchronized(clusterLock) {
            clusterer.releaseResources()
        }
        MeetingForegroundService.stop(appCtx)
        onRecordingStateChanged(false)
        updateState {
            it.copy(
                isRecording = false,
                isPaused = false,
                elapsedMs = elapsedBeforePauseMs,
                audioLevel = 0f,
                livePartialText = "",
                statusText = "已停止 · 可导出 Markdown",
            )
        }
    }

    fun renameSpeaker(speakerId: String, newName: String) {
        val clean = newName.trim()
        if (clean.isEmpty()) return
        updateState { st ->
            st.copy(speakerNames = st.speakerNames + (speakerId to clean))
        }
    }

    fun clear() {
        sessionGen.incrementAndGet()
        captureGen.incrementAndGet()
        utteranceGen.incrementAndGet()
        summaryGen.incrementAndGet()
        val prevTxn = activeSummaryTxnId
        if (prevTxn >= 0L) {
            activeSummaryTxnId = -1L
            runCatching { aiTextClient.cancelRequest(prevTxn) }
        }
        stop()
        synchronized(clusterLock) {
            clusterer.reset()
            clusterer.releaseResources()
            committer.reset()
        }
        elapsedBeforePauseMs = 0L
        _state.value = MeetingState(
            neuralSpeakerIdReady = speakerEmbeddingProvider?.isAvailable == true,
            activeEngineLabel = computeActiveEngineLabel(byokGateway, modelPackRegistry, aiGatewayRoutingStore),
            activeEngineBinding = effectiveEngineBinding(byokGateway),
            availableEngines = buildEngineOptions(byokGateway, modelPackRegistry, aiGatewayRoutingStore),
            whisperPickupOn = whisperModeProvider(),
        )
    }

    fun buildMarkdown(): String {
        val st = _state.value
        return MeetingMarkdownExporter.formatMarkdown(
            startedAtMillis = st.startedAtMillis.takeIf { it > 0L } ?: System.currentTimeMillis(),
            durationMs = st.elapsedMs,
            speakerNames = st.speakerNames,
            segments = st.segments,
            summary = st.summaryMarkdown,
            speakerGenders = st.speakerGenders,
        )
    }

    fun copyMarkdown(): Boolean {
        val md = buildMarkdown()
        return runCatching {
            val cm = appCtx.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                ?: return@runCatching false
            cm.setPrimaryClip(ClipData.newPlainText("TypeNeo 会议纪要", md))
            true
        }.getOrDefault(false)
    }

    fun exportMarkdown(): Result<String> {
        val st = _state.value
        val fileName = MeetingMarkdownExporter.defaultFileName(
            st.startedAtMillis.takeIf { it > 0L } ?: System.currentTimeMillis(),
        )
        val result = MeetingMarkdownExporter.exportToDocuments(appCtx, buildMarkdown(), fileName)
        result.onSuccess { path ->
            updateState { it.copy(lastExportPath = path, statusText = "已导出：$path") }
        }.onFailure { err ->
            updateState { it.copy(errorMessage = "导出失败：${err.message}") }
        }
        return result
    }

    fun generateSummary() {
        val st = _state.value
        if (st.segments.isEmpty()) {
            mainHandler.post { Toast.makeText(appCtx, "暂无可总结的会议记录", Toast.LENGTH_SHORT).show() }
            return
        }
        if (byokGateway.getBinding(AiScene.THINK_REWRITE_ASK) == RouteBinding.Unconfigured) {
            mainHandler.post { Toast.makeText(appCtx, "请先在设置中配置对话大模型（BYOK）", Toast.LENGTH_SHORT).show() }
            return
        }
        val prevTxn = activeSummaryTxnId
        if (prevTxn >= 0L) {
            runCatching { aiTextClient.cancelRequest(prevTxn) }
        }
        val mySessionGen = sessionGen.get()
        val mySumGen = summaryGen.incrementAndGet()
        val transcript = st.segments.joinToString("\n") { seg ->
            "${st.displayNameFor(seg.speakerId)}: ${seg.text}"
        }
        updateState { it.copy(isSummarizing = true, summaryMarkdown = "", errorMessage = null) }
        val buf = StringBuilder()
        val rawPrompt = "请把以下会议记录总结为精炼的 Markdown 摘要，包含：核心议题、关键结论、待办事项（含负责人）。\n\n$transcript"
        val sanitizer = PrivacySanitizer()
        val sanitized = sanitizer.sanitize(rawPrompt, emptySet())
        val txnId = System.nanoTime()
        activeSummaryTxnId = txnId
        val txn = AiActionTxn(
            aiTxnId = txnId,
            target = InputTarget.ASK_PANEL,
            sessionId = 0L,
            conversationId = 0L,
            editVersion = 0L,
            policyRev = 0L,
            readScope = ScopedRead.Unreadable("meeting_summary"),
            sanitizedRequest = sanitized,
        )
        scope.launch {
            aiTextClient.streamAsk(
                txn = txn,
                historyPairs = emptyList(),
                onDelta = { _, delta ->
                    if (sessionGen.get() != mySessionGen || summaryGen.get() != mySumGen) return@streamAsk
                    val snapshot = synchronized(buf) {
                        buf.append(delta)
                        buf.toString()
                    }
                    updateState { it.copy(summaryMarkdown = sanitizer.restore(snapshot, sanitized.redactions)) }
                },
                onComplete = { _, finalText ->
                    if (sessionGen.get() != mySessionGen || summaryGen.get() != mySumGen) return@streamAsk
                    activeSummaryTxnId = -1L
                    val merged = synchronized(buf) { finalText.ifBlank { buf.toString() } }
                    updateState {
                        it.copy(
                            isSummarizing = false,
                            summaryMarkdown = sanitizer.restore(merged, sanitized.redactions),
                        )
                    }
                },
                onError = { _, _, message ->
                    if (sessionGen.get() != mySessionGen || summaryGen.get() != mySumGen) return@streamAsk
                    activeSummaryTxnId = -1L
                    updateState { it.copy(isSummarizing = false, errorMessage = "摘要失败：$message") }
                },
            )
        }
    }

    private fun stopActiveCaptureOnly(): Thread? {
        val oldThread = captureThread
        captureThread = null
        runCatching { activeAudioRecord?.stop() }
        oldThread?.interrupt()
        val oldRec = systemRecognizer
        systemRecognizer = null
        if (oldRec != null) {
            if (Looper.myLooper() == Looper.getMainLooper()) {
                runCatching { oldRec.cancel() }
                runCatching { oldRec.destroy() }
            } else {
                mainHandler.post {
                    runCatching { oldRec.cancel() }
                    runCatching { oldRec.destroy() }
                }
            }
        }
        return oldThread
    }

    private fun shouldPrewarmOfflineWorker(mode: MeetingCaptureMode): Boolean =
        mode is MeetingCaptureMode.OfflineSenseVoice ||
            (mode is MeetingCaptureMode.CloudAsr &&
                isOfflineSenseVoiceReady() &&
                prefStore?.prefs?.value?.workerEnabled == true)

    private fun launchCaptureForMode(
        mode: MeetingCaptureMode,
        mySessionGen: Long,
        myCaptureGen: Long,
        previousThread: Thread? = null,
    ) {
        when (mode) {
            is MeetingCaptureMode.OfflineSenseVoice,
            is MeetingCaptureMode.CloudAsr,
            -> startPcmVadCaptureLoop(mode, mySessionGen, myCaptureGen, previousThread)
            MeetingCaptureMode.SystemAsr -> startSystemSpeechFallbackLoop(mySessionGen, myCaptureGen)
            is MeetingCaptureMode.Unavailable -> {
                updateState { it.copy(errorMessage = mode.reason, statusText = mode.reason) }
            }
        }
    }

    private fun isOfflineSenseVoiceReady(): Boolean =
        modelPackRegistry?.isKindReady(ModelPackKind.OFFLINE_ASR) == true

    private fun ensureWorkerEnabledIfOfflineReady() {
        if (isOfflineSenseVoiceReady() && prefStore?.prefs?.value?.workerEnabled == false) {
            prefStore.update { it.copy(workerEnabled = true) }
        }
    }

    private fun resolveCaptureMode(): MeetingCaptureMode =
        resolveCaptureModeForState(
            byokGateway = byokGateway,
            prefStore = prefStore,
            modelPackRegistry = modelPackRegistry,
            aiGatewayRoutingStore = aiGatewayRoutingStore,
        )

    private fun statusLabelForMode(mode: MeetingCaptureMode): String = when (mode) {
        MeetingCaptureMode.OfflineSenseVoice -> "监听中 · 离线 SenseVoice（端侧实时）"
        is MeetingCaptureMode.CloudAsr -> {
            val p = byokGateway.getProvider(mode.providerId)
            val model = mode.modelIdOverride?.takeIf { it.isNotBlank() }
                ?: aiGatewayRoutingStore?.getPrimaryModelOverride(AiScene.ONLINE_ASR)?.takeIf { it.isNotBlank() }
                ?: p?.asrModelId.orEmpty()
            if (p?.id == "doubao_asr" || model.contains("bigasr")) {
                "监听中 · 豆包 ASR"
            } else {
                "监听中 · ${p?.name ?: mode.providerId}"
            }
        }
        MeetingCaptureMode.SystemAsr -> "监听中 · 系统语音"
        is MeetingCaptureMode.Unavailable -> mode.reason
    }

    /**
     * One-shot PCM16 transcription over `:ai_worker` Binder IPC using an anti-deadlock pipe.
     *
     * Contract C-4 Invariant #1:
     * 1. Call `worker.openAsrSession(...)` passing `readFd`.
     * 2. Immediately close `:ime`'s local `readFd` in `finally` right after `openAsrSession` returns.
     * 3. Write `pcmBytes` into `writeFd` on a dedicated writer thread so >64 KB chunks never deadlock.
     */
    private fun transcribeViaOfflineWorker(
        pcmBytes: ByteArray,
        timeoutMs: Long,
    ): Result<String> {
        if (pcmBytes.isEmpty()) return Result.success("")
        val worker = offlineWorkerProvider()
            ?: return Result.failure(IllegalStateException("离线语音引擎未连接，请稍后重试"))
        val fds = runCatching { ParcelFileDescriptor.createPipe() }.getOrNull()
            ?: return Result.failure(IllegalStateException("无法创建离线语音管道"))
        val readFd = fds[0]
        val writeFd = fds[1]

        val vTxnId = offlineTxnIdGen.incrementAndGet()
        val capId = offlineCapIdGen.incrementAndGet()
        val latch = CountDownLatch(1)
        val resultRef = AtomicReference<Result<String>?>(null)

        val callback = object : WorkerBinderAsrCallback {
            override fun onPartialResult(voiceTxnId: Long, captureId: Long, partialText: String) = Unit

            override fun onFinalResult(
                voiceTxnId: Long,
                captureId: Long,
                finalText: String,
                droppedFramesAck: Long,
            ) {
                offlineWorkerWarm.set(true)
                resultRef.compareAndSet(null, Result.success(finalText))
                latch.countDown()
            }

            override fun onAsrError(
                voiceTxnId: Long,
                captureId: Long,
                errorCode: Int,
                message: String,
                lastPartial: String,
            ) {
                resultRef.compareAndSet(
                    null,
                    Result.failure(IllegalStateException("WORKER_ASR_ERROR_$errorCode: $message")),
                )
                latch.countDown()
            }
        }

        val openResult = try {
            worker.openAsrSession(
                voiceTxnId = vTxnId,
                captureId = capId,
                readPipeFd = readFd,
                sampleRateHz = SAMPLE_RATE_HZ,
                channelCount = 1,
                pcmBitDepth = 16,
                localOnlyHotwords = emptyList(),
                callback = callback,
            )
            Result.success(Unit)
        } catch (e: Throwable) {
            Result.failure(e)
        } finally {
            // MANDATORY Contract C-4 Invariant #1: immediately close :ime's local readFd copy.
            runCatching { readFd.close() }
        }

        if (openResult.isFailure) {
            runCatching { writeFd.close() }
            return Result.failure(openResult.exceptionOrNull() ?: IllegalStateException("openAsrSession failed"))
        }

        try {
            pipeWriterExecutor.execute {
                try {
                    ParcelFileDescriptor.AutoCloseOutputStream(writeFd).use { out ->
                        out.write(pcmBytes)
                        out.flush()
                    }
                } catch (_: Throwable) {
                    runCatching { writeFd.close() }
                }
            }
        } catch (e: Throwable) {
            runCatching { writeFd.close() }
            runCatching { worker.cancelAsrSession(vTxnId, capId) }
            return Result.failure(e)
        }

        runCatching { worker.finishAudioDeadline(vTxnId, capId, timeoutMs) }

        val completed = try {
            latch.await(timeoutMs, TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
            runCatching { worker.cancelAsrSession(vTxnId, capId) }
            return Result.failure(InterruptedException("离线转写已取消"))
        }

        if (!completed) {
            runCatching { worker.cancelAsrSession(vTxnId, capId) }
            return Result.failure(IllegalStateException("离线转写超时 (${timeoutMs}ms)"))
        }
        return resultRef.get() ?: Result.failure(IllegalStateException("离线转写未返回结果"))
    }

    @SuppressLint("MissingPermission")
    private fun startPcmVadCaptureLoop(
        mode: MeetingCaptureMode,
        mySessionGen: Long,
        myCaptureGen: Long,
        previousThread: Thread? = null,
    ) {
        val maxChunkMs = if (mode is MeetingCaptureMode.OfflineSenseVoice) {
            VAD_MAX_CHUNK_MS_OFFLINE
        } else {
            VAD_MAX_CHUNK_MS_CLOUD
        }
        val partialIntervalMs = if (mode is MeetingCaptureMode.OfflineSenseVoice) {
            PARTIAL_INTERVAL_OFFLINE_MS
        } else {
            PARTIAL_INTERVAL_CLOUD_MS
        }

        val t = Thread({
            if (previousThread != null && previousThread !== Thread.currentThread()) {
                runCatching { previousThread.join(600L) }
            }
            if (!recordingFlag.get() ||
                pausedFlag.get() ||
                sessionGen.get() != mySessionGen ||
                captureGen.get() != myCaptureGen ||
                Thread.currentThread().isInterrupted
            ) {
                return@Thread
            }

            val minBuf = AudioRecord.getMinBufferSize(
                SAMPLE_RATE_HZ,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
            ).coerceAtLeast(SAMPLE_RATE_HZ / 2)
            val recorder = runCatching {
                AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    SAMPLE_RATE_HZ,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    minBuf * 2,
                )
            }.getOrNull()?.takeIf { it.state == AudioRecord.STATE_INITIALIZED }
                ?: runCatching {
                    AudioRecord(
                        MediaRecorder.AudioSource.MIC,
                        SAMPLE_RATE_HZ,
                        AudioFormat.CHANNEL_IN_MONO,
                        AudioFormat.ENCODING_PCM_16BIT,
                        minBuf * 2,
                    )
                }.getOrNull()?.takeIf { it.state == AudioRecord.STATE_INITIALIZED }

            if (recorder == null) {
                if (sessionGen.get() == mySessionGen && captureGen.get() == myCaptureGen) {
                    updateState { it.copy(errorMessage = "麦克风初始化失败，已切换系统语音") }
                    mainHandler.post { startSystemSpeechFallbackLoop(mySessionGen, myCaptureGen) }
                }
                return@Thread
            }

            // Re-check generation before claiming activeAudioRecord or starting mic
            if (!recordingFlag.get() ||
                pausedFlag.get() ||
                sessionGen.get() != mySessionGen ||
                captureGen.get() != myCaptureGen ||
                Thread.currentThread().isInterrupted
            ) {
                runCatching { recorder.release() }
                return@Thread
            }

            activeAudioRecord = recorder
            val readBuf = ByteArray(3200) // 100ms at 16kHz PCM16
            val chunkOut = ByteArrayOutputStream()
            val vad = AdaptiveSpeechVad(
                sampleRateHz = SAMPLE_RATE_HZ,
                preRollMs = 160,
                whisperModeProvider = whisperModeProvider,
            )
            var speaking = false
            var silenceMs = 0L
            var speechMs = 0L
            var lastPartialTriggerMs = 0L

            try {
                recorder.startRecording()
                while (recordingFlag.get() &&
                    sessionGen.get() == mySessionGen &&
                    captureGen.get() == myCaptureGen &&
                    !Thread.currentThread().isInterrupted
                ) {
                    val read = recorder.read(readBuf, 0, readBuf.size)
                    if (pausedFlag.get()) {
                        if (speaking) {
                            chunkOut.reset()
                            vad.reset()
                            speaking = false
                            silenceMs = 0L
                            speechMs = 0L
                            lastPartialTriggerMs = 0L
                        }
                        Thread.sleep(30L)
                        continue
                    }
                    if (read <= 0) {
                        Thread.sleep(30L)
                        continue
                    }
                    val rms = PcmAudioPreProcessor.computeNormalizedRms(readBuf, read)
                    val whisper = whisperModeProvider()
                    val level = (rms / if (whisper) 0.055f else 0.12f).coerceIn(0f, 1f)
                    updateState { it.copy(audioLevel = level) }

                    val isVoice = vad.processFrame(readBuf, 0, read, rms)
                    val frameMs = (read / 2) * 1000L / SAMPLE_RATE_HZ
                    if (isVoice) {
                        if (!speaking) {
                            speaking = true
                            val preRollBytes = vad.drainPreRoll()
                            val preRollMsActual = if (preRollBytes.isNotEmpty()) {
                                (preRollBytes.size / 2) * 1000L / SAMPLE_RATE_HZ
                            } else {
                                0L
                            }
                            chunkStartOffsetMs = (elapsedBeforePauseMs + (System.currentTimeMillis() - sessionStartMs) - preRollMsActual)
                                .coerceAtLeast(0L)
                            if (preRollBytes.isNotEmpty()) {
                                chunkOut.write(preRollBytes)
                                speechMs += preRollMsActual
                            }
                            lastPartialTriggerMs = 0L
                        }
                        chunkOut.write(readBuf, 0, read)
                        speechMs += frameMs
                        silenceMs = 0L
                    } else if (speaking) {
                        chunkOut.write(readBuf, 0, read)
                        silenceMs += frameMs
                        speechMs += frameMs
                    }

                    // Single-flight rolling live partial preview via local SenseVoice
                    val nowMs = System.currentTimeMillis()
                    val canRunPartial = (mode is MeetingCaptureMode.OfflineSenseVoice) ||
                        (mode is MeetingCaptureMode.CloudAsr &&
                            isOfflineSenseVoiceReady() &&
                            prefStore?.prefs?.value?.workerEnabled == true)
                    if (speaking &&
                        canRunPartial &&
                        speechMs >= PARTIAL_MIN_SPEECH_MS &&
                        speechMs <= OFFLINE_PARTIAL_MAX_SPEECH_MS &&
                        (nowMs - lastPartialTriggerMs) >= partialIntervalMs &&
                        finalInFlightCount.get() == 0 &&
                        partialInFlight.compareAndSet(false, true)
                    ) {
                        lastPartialTriggerMs = nowMs
                        val partialPcm = PcmAudioPreProcessor.normalizePcm16Le(
                            pcmBytes = chunkOut.toByteArray(),
                            sampleRateHz = SAMPLE_RATE_HZ,
                            whisperMode = whisperModeProvider(),
                        )
                        val myUttGen = utteranceGen.get()
                        partialDecodeExecutor.execute {
                            try {
                                if (sessionGen.get() != mySessionGen ||
                                    captureGen.get() != myCaptureGen ||
                                    utteranceGen.get() != myUttGen ||
                                    !recordingFlag.get() ||
                                    pausedFlag.get()
                                ) {
                                    return@execute
                                }
                                val timeout = if (offlineWorkerWarm.get()) {
                                    WARM_DECODE_TIMEOUT_MS
                                } else {
                                    COLD_DECODE_TIMEOUT_MS
                                }
                                val partialRes = transcribeViaOfflineWorker(partialPcm, timeout)
                                if (sessionGen.get() == mySessionGen &&
                                    captureGen.get() == myCaptureGen &&
                                    utteranceGen.get() == myUttGen &&
                                    !pausedFlag.get()
                                ) {
                                    partialRes.onSuccess { text ->
                                        val clean = text.trim()
                                        if (clean.isNotEmpty()) {
                                            updateState { it.copy(livePartialText = clean) }
                                        }
                                    }
                                }
                            } finally {
                                partialInFlight.set(false)
                            }
                        }
                    }

                    val shouldFlush = speaking && (silenceMs >= VAD_SILENCE_FLUSH_MS || speechMs >= maxChunkMs)
                    if (shouldFlush) {
                        val pcm = chunkOut.toByteArray()
                        val startOff = chunkStartOffsetMs
                        val endOff = startOff + speechMs
                        val flushedUttGen = utteranceGen.incrementAndGet()
                        chunkOut.reset()
                        vad.reset()
                        speaking = false
                        silenceMs = 0L
                        speechMs = 0L
                        lastPartialTriggerMs = 0L
                        if (pcm.size >= MIN_UTTERANCE_BYTES) {
                            dispatchFinalChunk(mode, pcm, startOff, endOff, mySessionGen, myCaptureGen, flushedUttGen)
                        } else {
                            updateState { it.copy(livePartialText = "") }
                        }
                    }
                }
                // Flush trailing speech on clean stop only if session & capture gen still match
                if (speaking &&
                    sessionGen.get() == mySessionGen &&
                    captureGen.get() == myCaptureGen &&
                    chunkOut.size() >= MIN_UTTERANCE_BYTES
                ) {
                    val pcm = chunkOut.toByteArray()
                    val startOff = chunkStartOffsetMs
                    val endOff = startOff + speechMs
                    val flushedUttGen = utteranceGen.incrementAndGet()
                    dispatchFinalChunk(mode, pcm, startOff, endOff, mySessionGen, myCaptureGen, flushedUttGen)
                }
            } catch (_: InterruptedException) {
                // Clean exit
            } catch (e: Throwable) {
                if (sessionGen.get() == mySessionGen && captureGen.get() == myCaptureGen) {
                    updateState { it.copy(errorMessage = "录音异常：${e.message}") }
                }
            } finally {
                if (activeAudioRecord === recorder) {
                    activeAudioRecord = null
                }
                runCatching { recorder.stop() }
                runCatching { recorder.release() }
            }
        }, "typeneo-meeting-audio").apply { isDaemon = true }
        captureThread = t
        t.start()
    }

    private fun dispatchFinalChunk(
        mode: MeetingCaptureMode,
        pcmBytes: ByteArray,
        startOffsetMs: Long,
        endOffsetMs: Long,
        mySessionGen: Long,
        myCaptureGen: Long,
        flushedUttGen: Long,
    ) {
        if (sessionGen.get() != mySessionGen || captureGen.get() != myCaptureGen) return
        val normalizedPcm = PcmAudioPreProcessor.normalizePcm16Le(
            pcmBytes = pcmBytes,
            sampleRateHz = SAMPLE_RATE_HZ,
            whisperMode = whisperModeProvider(),
        )
        val seq = committer.allocateSeq()
        finalInFlightCount.incrementAndGet()

        when (mode) {
            MeetingCaptureMode.OfflineSenseVoice -> {
                offlineDecodeExecutor.execute {
                    try {
                        if (sessionGen.get() != mySessionGen || captureGen.get() != myCaptureGen) {
                            return@execute
                        }
                        val timeout = if (offlineWorkerWarm.get()) WARM_DECODE_TIMEOUT_MS else COLD_DECODE_TIMEOUT_MS
                        val res = transcribeViaOfflineWorker(normalizedPcm, timeout)
                        if (sessionGen.get() != mySessionGen || captureGen.get() != myCaptureGen) {
                            return@execute
                        }
                        res.onSuccess { text ->
                            val clean = text.trim()
                            val payload = if (clean.isNotEmpty()) {
                                ChunkCommitPayload(
                                    pcmBytes = normalizedPcm,
                                    startOffsetMs = startOffsetMs,
                                    endOffsetMs = endOffsetMs,
                                    result = AsrTranscribeResult(text = clean),
                                    uttGen = flushedUttGen,
                                )
                            } else {
                                null
                            }
                            commitOrdered(seq, payload, mySessionGen, myCaptureGen, flushedUttGen)
                        }.onFailure { err ->
                            updateState { it.copy(errorMessage = "离线转写失败：${err.message}") }
                            commitOrdered(seq, null, mySessionGen, myCaptureGen, flushedUttGen)
                        }
                    } finally {
                        finalInFlightCount.decrementAndGet()
                    }
                }
            }

            is MeetingCaptureMode.CloudAsr -> {
                val wavBytes = AndroidAsrSessionTransport.buildWavBytes(normalizedPcm)
                cloudUploadExecutor.execute {
                    try {
                        if (sessionGen.get() != mySessionGen || captureGen.get() != myCaptureGen) {
                            return@execute
                        }
                        var res = asrTransport.transcribeWavWithSpeakers(
                            wavBytes = wavBytes,
                            providerId = mode.providerId,
                            modelIdOverride = mode.modelIdOverride,
                            requestSpeakerInfo = false,
                            callTimeoutMs = CLOUD_ASR_CALL_TIMEOUT_MS,
                            alreadyNormalized = true,
                        )
                        if (res.isFailure) {
                            val fbRes = tryPerChunkFallback(mode.providerId, normalizedPcm, wavBytes)
                            if (fbRes != null) {
                                res = fbRes
                            }
                        }
                        if (sessionGen.get() != mySessionGen || captureGen.get() != myCaptureGen) {
                            return@execute
                        }
                        res.onSuccess { result ->
                            val hasContent = result.segments.any { it.text.isNotBlank() } || result.text.isNotBlank()
                            val payload = if (hasContent) {
                                ChunkCommitPayload(
                                    pcmBytes = normalizedPcm,
                                    startOffsetMs = startOffsetMs,
                                    endOffsetMs = endOffsetMs,
                                    result = result,
                                    uttGen = flushedUttGen,
                                )
                            } else {
                                null
                            }
                            commitOrdered(seq, payload, mySessionGen, myCaptureGen, flushedUttGen)
                        }.onFailure { err ->
                            updateState { it.copy(errorMessage = "转写失败：${err.message}") }
                            commitOrdered(seq, null, mySessionGen, myCaptureGen, flushedUttGen)
                        }
                    } finally {
                        finalInFlightCount.decrementAndGet()
                    }
                }
            }

            else -> {
                finalInFlightCount.decrementAndGet()
                commitOrdered(seq, null, mySessionGen, myCaptureGen, flushedUttGen)
            }
        }
    }

    private fun tryPerChunkFallback(
        failedProviderId: String,
        pcmBytes: ByteArray,
        wavBytes: ByteArray,
    ): Result<AsrTranscribeResult>? {
        val fb = aiGatewayRoutingStore?.getFallback(AiScene.ONLINE_ASR) ?: return null
        return when {
            fb.providerId == AiGatewayRoutingStore.OFFLINE_ASR_FALLBACK_PROVIDER_ID &&
                isOfflineSenseVoiceReady() -> {
                ensureWorkerEnabledIfOfflineReady()
                val timeout = if (offlineWorkerWarm.get()) WARM_DECODE_TIMEOUT_MS else COLD_DECODE_TIMEOUT_MS
                transcribeViaOfflineWorker(pcmBytes, timeout).map { AsrTranscribeResult(text = it) }
            }
            fb.providerId.isNotBlank() && fb.providerId != failedProviderId -> {
                val fbAuth = byokGateway.resolveAuthorizedCredential(fb.providerId) as? CredentialAuthResult.Authorized
                val fbModelOverride = fb.modelId.takeIf { it.isNotBlank() }
                    ?: fbAuth?.provider?.let { p ->
                        if (p.asrModelId.isNullOrBlank()) {
                            AiGatewayCatalog.asrPresetIdsFor(p.id).firstOrNull()?.takeIf { it.isNotBlank() }
                        } else {
                            null
                        }
                    }
                asrTransport.transcribeWavWithSpeakers(
                    wavBytes = wavBytes,
                    providerId = fb.providerId,
                    modelIdOverride = fbModelOverride,
                    requestSpeakerInfo = false,
                    callTimeoutMs = CLOUD_ASR_CALL_TIMEOUT_MS,
                    alreadyNormalized = true,
                )
            }
            else -> null
        }
    }

    private fun commitOrdered(
        seq: Long,
        payload: ChunkCommitPayload?,
        mySessionGen: Long,
        myCaptureGen: Long,
        flushedUttGen: Long,
    ) {
        synchronized(clusterLock) {
            if (sessionGen.get() != mySessionGen || captureGen.get() != myCaptureGen) return
            val ready = committer.complete(seq, payload)
            if (payload == null && flushedUttGen >= utteranceGen.get()) {
                updateState { it.copy(livePartialText = "") }
            }
            for (item in ready) {
                var emittedAny = false
                if (item.result.segments.isNotEmpty()) {
                    item.result.segments.forEach { seg ->
                        val text = seg.text.trim()
                        if (text.isNotEmpty()) {
                            emittedAny = true
                            // Always run MeetingSpeakerClusterer so stateless per-chunk cloud labels
                            // like "发言人 1" never conflict across chunks.
                            val subPcm = if (seg.endMs > seg.startMs) {
                                MeetingSpeakerClusterer.slicePcm(item.pcmBytes, seg.startMs, seg.endMs, SAMPLE_RATE_HZ)
                            } else {
                                ByteArray(0)
                            }
                            val (speaker, _) = clusterer.assignSpeakerWithGender(if (subPcm.isNotEmpty()) subPcm else item.pcmBytes)
                            appendSegment(
                                speakerId = speaker,
                                startOffsetMs = item.startOffsetMs + seg.startMs,
                                endOffsetMs = item.startOffsetMs + seg.endMs.coerceAtLeast(seg.startMs + 400L),
                                text = text,
                                clearPartial = item.uttGen >= utteranceGen.get(),
                                genders = clusterer.allSpeakerGenders(),
                            )
                        }
                    }
                } else {
                    val text = item.result.text.trim()
                    if (text.isNotEmpty()) {
                        emittedAny = true
                        val (speaker, _) = clusterer.assignSpeakerWithGender(item.pcmBytes)
                        appendSegment(
                            speakerId = speaker,
                            startOffsetMs = item.startOffsetMs,
                            endOffsetMs = item.endOffsetMs,
                            text = text,
                            clearPartial = item.uttGen >= utteranceGen.get(),
                            genders = clusterer.allSpeakerGenders(),
                        )
                    }
                }
                if (!emittedAny && item.uttGen >= utteranceGen.get()) {
                    updateState { it.copy(livePartialText = "") }
                }
            }
        }
    }

    private fun startSystemSpeechFallbackLoop(mySessionGen: Long, myCaptureGen: Long) {
        mainHandler.post {
            if (!recordingFlag.get() ||
                pausedFlag.get() ||
                sessionGen.get() != mySessionGen ||
                captureGen.get() != myCaptureGen
            ) {
                return@post
            }
            val rec = AndroidSystemSpeechRecognizer(appCtx)
            systemRecognizer = rec
            val segStart = elapsedBeforePauseMs + (System.currentTimeMillis() - sessionStartMs)
            rec.startListening(
                hotwords = emptyList(),
                callback = object : SystemSpeechRecognizerCallback {
                    override fun onPartial(text: String) {
                        if (sessionGen.get() != mySessionGen ||
                            captureGen.get() != myCaptureGen ||
                            pausedFlag.get()
                        ) {
                            return
                        }
                        updateState { it.copy(livePartialText = text) }
                    }

                    override fun onFinal(text: String) {
                        if (sessionGen.get() != mySessionGen || captureGen.get() != myCaptureGen) {
                            runCatching { rec.destroy() }
                            return
                        }
                        updateState { it.copy(livePartialText = "") }
                        val clean = text.trim()
                        if (clean.isNotEmpty()) {
                            val nowOff = elapsedBeforePauseMs + (System.currentTimeMillis() - sessionStartMs)
                            appendSegment("发言人 A", segStart, nowOff, clean, clearPartial = true)
                        }
                        runCatching { rec.destroy() }
                        if (recordingFlag.get() &&
                            !pausedFlag.get() &&
                            sessionGen.get() == mySessionGen &&
                            captureGen.get() == myCaptureGen
                        ) {
                            mainHandler.postDelayed({ startSystemSpeechFallbackLoop(mySessionGen, myCaptureGen) }, 200L)
                        }
                    }

                    override fun onError(errorCode: Int, message: String) {
                        if (sessionGen.get() != mySessionGen || captureGen.get() != myCaptureGen) {
                            runCatching { rec.destroy() }
                            return
                        }
                        updateState { it.copy(livePartialText = "") }
                        runCatching { rec.destroy() }
                        if (recordingFlag.get() &&
                            !pausedFlag.get() &&
                            sessionGen.get() == mySessionGen &&
                            captureGen.get() == myCaptureGen
                        ) {
                            mainHandler.postDelayed({ startSystemSpeechFallbackLoop(mySessionGen, myCaptureGen) }, 600L)
                        }
                    }
                },
            )
        }
    }

    private fun appendSegment(
        speakerId: String,
        startOffsetMs: Long,
        endOffsetMs: Long,
        text: String,
        clearPartial: Boolean = false,
        genders: Map<String, SpeakerGender>? = null,
    ) {
        updateState { st ->
            val segs = st.segments.toMutableList()
            val last = segs.lastOrNull()
            // Merge immediately adjacent short chunks from the exact same speaker within 2s
            if (last != null &&
                last.speakerId == speakerId &&
                (startOffsetMs - last.endOffsetMs) in 0L..2000L &&
                last.text.length < 180
            ) {
                segs[segs.lastIndex] = last.copy(
                    endOffsetMs = endOffsetMs,
                    text = "${last.text}${if (last.text.endsWith("。") || last.text.endsWith("？") || last.text.endsWith("！")) "" else " "}$text",
                )
            } else {
                segs.add(
                    MeetingSegment(
                        id = segmentIdGen.getAndIncrement(),
                        speakerId = speakerId,
                        startOffsetMs = startOffsetMs,
                        endOffsetMs = endOffsetMs,
                        text = text,
                    ),
                )
            }
            st.copy(
                segments = segs,
                speakerGenders = genders ?: st.speakerGenders,
                neuralSpeakerIdReady = speakerEmbeddingProvider?.isAvailable == true,
                livePartialText = if (clearPartial) "" else st.livePartialText,
                errorMessage = null,
            )
        }
    }

    private fun updateState(transform: (MeetingState) -> MeetingState) {
        _state.update(transform)
    }

    fun destroy() {
        stop()
        synchronized(clusterLock) {
            clusterer.releaseResources()
        }
        scope.cancel()
        cloudUploadExecutor.shutdownNow()
        offlineDecodeExecutor.shutdownNow()
        partialDecodeExecutor.shutdownNow()
        pipeWriterExecutor.shutdownNow()
    }

    companion object {
        const val SAMPLE_RATE_HZ = 16_000
        private const val VAD_SILENCE_FLUSH_MS = 380L
        private const val VAD_MAX_CHUNK_MS_OFFLINE = 3_000L
        private const val VAD_MAX_CHUNK_MS_CLOUD = 3_200L
        private const val PARTIAL_INTERVAL_OFFLINE_MS = 1_500L
        private const val PARTIAL_INTERVAL_CLOUD_MS = 1_500L
        private const val PARTIAL_MIN_SPEECH_MS = 900L
        private const val OFFLINE_PARTIAL_MAX_SPEECH_MS = 2_400L
        private const val CLOUD_ASR_CALL_TIMEOUT_MS = 9_000L
        private const val COLD_DECODE_TIMEOUT_MS = 20_000L
        private const val WARM_DECODE_TIMEOUT_MS = 6_000L
        private const val MIN_UTTERANCE_BYTES = SAMPLE_RATE_HZ * 2 / 2 // 0.5s

        internal fun effectiveEngineBinding(byokGateway: ByokGateway): RouteBinding =
            when (val binding = byokGateway.getBinding(AiScene.ONLINE_ASR)) {
                RouteBinding.Unconfigured -> RouteBinding.SystemNativeAsr
                else -> binding
            }

        internal fun resolveCaptureModeForState(
            byokGateway: ByokGateway,
            prefStore: PrefStorePort?,
            modelPackRegistry: ModelPackRegistry?,
            aiGatewayRoutingStore: AiGatewayRoutingStore?,
        ): MeetingCaptureMode {
            val offlineReady = modelPackRegistry?.isKindReady(ModelPackKind.OFFLINE_ASR) == true
            fun enableWorkerIfOfflineReady() {
                if (offlineReady && prefStore?.prefs?.value?.workerEnabled == false) {
                    prefStore.update { it.copy(workerEnabled = true) }
                }
            }
            return when (val binding = byokGateway.getBinding(AiScene.ONLINE_ASR)) {
                RouteBinding.OfflineOnly -> {
                    if (!offlineReady) {
                        MeetingCaptureMode.Unavailable("离线 SenseVoice 模型尚未下载，请前往设置页下载或切换其他语音引擎")
                    } else {
                        enableWorkerIfOfflineReady()
                        MeetingCaptureMode.OfflineSenseVoice
                    }
                }

                is RouteBinding.Provider -> {
                    val pid = binding.providerId
                    val auth = byokGateway.resolveAuthorizedCredential(pid)
                    val primaryOverride = if (auth is CredentialAuthResult.Authorized) {
                        aiGatewayRoutingStore?.getPrimaryModelOverride(AiScene.ONLINE_ASR)?.takeIf { it.isNotBlank() }
                    } else {
                        null
                    }
                    val providerModel = if (auth is CredentialAuthResult.Authorized) {
                        auth.provider.asrModelId?.takeIf { it.isNotBlank() }
                    } else {
                        null
                    }
                    val presetModel = if (auth is CredentialAuthResult.Authorized) {
                        AiGatewayCatalog.asrPresetIdsFor(pid).firstOrNull()?.takeIf { it.isNotBlank() }
                    } else {
                        null
                    }
                    val effectiveModel = primaryOverride ?: providerModel ?: presetModel
                    if (auth is CredentialAuthResult.Authorized && !effectiveModel.isNullOrBlank()) {
                        val neededOverride = if (primaryOverride == null && providerModel == null) {
                            presetModel
                        } else {
                            null
                        }
                        MeetingCaptureMode.CloudAsr(providerId = pid, modelIdOverride = neededOverride)
                    } else {
                        val fb = aiGatewayRoutingStore?.getFallback(AiScene.ONLINE_ASR)
                        when {
                            fb?.providerId == AiGatewayRoutingStore.OFFLINE_ASR_FALLBACK_PROVIDER_ID &&
                                offlineReady -> {
                                enableWorkerIfOfflineReady()
                                MeetingCaptureMode.OfflineSenseVoice
                            }
                            fb != null && fb.providerId.isNotBlank() && fb.providerId != pid -> {
                                val fbAuth = byokGateway.resolveAuthorizedCredential(fb.providerId)
                                val fbExplicit = fb.modelId.takeIf { it.isNotBlank() }
                                val fbProviderModel = (fbAuth as? CredentialAuthResult.Authorized)
                                    ?.provider?.asrModelId?.takeIf { it.isNotBlank() }
                                val fbPresetModel = if (fbAuth is CredentialAuthResult.Authorized) {
                                    AiGatewayCatalog.asrPresetIdsFor(fb.providerId).firstOrNull()?.takeIf { it.isNotBlank() }
                                } else {
                                    null
                                }
                                val fbEffective = fbExplicit ?: fbProviderModel ?: fbPresetModel
                                if (fbAuth is CredentialAuthResult.Authorized && !fbEffective.isNullOrBlank()) {
                                    MeetingCaptureMode.CloudAsr(
                                        providerId = fb.providerId,
                                        modelIdOverride = fbExplicit ?: if (fbProviderModel == null) fbPresetModel else null,
                                    )
                                } else {
                                    MeetingCaptureMode.Unavailable(unavailableReasonForProvider(auth))
                                }
                            }
                            else -> MeetingCaptureMode.Unavailable(unavailableReasonForProvider(auth))
                        }
                    }
                }

                RouteBinding.SystemNativeAsr,
                RouteBinding.Unconfigured,
                -> MeetingCaptureMode.SystemAsr
            }
        }

        private fun unavailableReasonForProvider(auth: CredentialAuthResult): String = when (auth) {
            is CredentialAuthResult.Denied -> when (auth.errorKind) {
                com.typeneo.contracts.ProbeErrorKind.ENDPOINT_REAUTH_REQUIRED ->
                    "供应商端点已变更，请前往设置页重新授权或切换离线 SenseVoice"
                else ->
                    "该供应商尚未配置 API Key，请前往设置页填写或切换离线 SenseVoice"
            }
            is CredentialAuthResult.Authorized ->
                "该供应商尚未配置 ASR 模型，请前往设置页选择模型或切换离线 SenseVoice"
        }

        internal fun buildEngineOptions(
            byokGateway: ByokGateway,
            modelPackRegistry: ModelPackRegistry?,
            aiGatewayRoutingStore: AiGatewayRoutingStore?,
        ): List<MeetingEngineOption> {
            val options = mutableListOf<MeetingEngineOption>()
            val offlineReady = modelPackRegistry?.isKindReady(ModelPackKind.OFFLINE_ASR) == true
            options.add(
                MeetingEngineOption(
                    id = "offline_sensevoice",
                    label = "离线 SenseVoice",
                    subLabel = if (offlineReady) "端侧已下载 · 实时低延迟" else "未下载 · 请前往设置页下载",
                    binding = RouteBinding.OfflineOnly,
                    isAvailable = offlineReady,
                ),
            )

            val currentBinding = byokGateway.getBinding(AiScene.ONLINE_ASR)
            val providers = byokGateway.listProviders()
                .filter { p ->
                    !p.asrModelId.isNullOrBlank() || AiGatewayCatalog.asrPresetIdsFor(p.id).isNotEmpty()
                }
                .sortedWith(compareBy({ AiGatewayCatalog.priorityOrderFor(it.id) }, { it.name }))

            providers.forEach { p ->
                val auth = byokGateway.resolveAuthorizedCredential(p.id)
                val hasAuthorizedCred = auth is CredentialAuthResult.Authorized
                val isSelected = currentBinding == RouteBinding.Provider(p.id)
                val modelText = (if (isSelected) {
                    aiGatewayRoutingStore?.getPrimaryModelOverride(AiScene.ONLINE_ASR)?.takeIf { it.isNotBlank() }
                } else {
                    null
                }) ?: p.asrModelId?.takeIf { it.isNotBlank() }
                    ?: AiGatewayCatalog.asrPresetIdsFor(p.id).firstOrNull().orEmpty()
                val keyStatus = when {
                    hasAuthorizedCred -> "已配 Key"
                    auth is CredentialAuthResult.Denied &&
                        auth.errorKind == com.typeneo.contracts.ProbeErrorKind.ENDPOINT_REAUTH_REQUIRED -> "需重新授权"
                    else -> "未配 Key"
                }
                val sub = if (modelText.isNotBlank()) "$modelText · $keyStatus" else keyStatus
                options.add(
                    MeetingEngineOption(
                        id = "cloud:${p.id}",
                        label = p.name,
                        subLabel = sub,
                        binding = RouteBinding.Provider(p.id),
                        isAvailable = hasAuthorizedCred && modelText.isNotBlank(),
                    ),
                )
            }

            options.add(
                MeetingEngineOption(
                    id = "system_asr",
                    label = "系统语音",
                    subLabel = "免 Key 系统语音",
                    binding = RouteBinding.SystemNativeAsr,
                    isAvailable = true,
                ),
            )
            return options
        }

        internal fun computeActiveEngineLabel(
            byokGateway: ByokGateway,
            modelPackRegistry: ModelPackRegistry?,
            aiGatewayRoutingStore: AiGatewayRoutingStore?,
        ): String {
            return when (val binding = byokGateway.getBinding(AiScene.ONLINE_ASR)) {
                RouteBinding.OfflineOnly -> {
                    val ready = modelPackRegistry?.isKindReady(ModelPackKind.OFFLINE_ASR) == true
                    if (ready) "离线 SenseVoice" else "离线 SenseVoice（未下载）"
                }
                is RouteBinding.Provider -> {
                    val p = byokGateway.getProvider(binding.providerId)
                    val base = p?.name ?: binding.providerId
                    val model = aiGatewayRoutingStore?.getPrimaryModelOverride(AiScene.ONLINE_ASR)
                        ?.takeIf { it.isNotBlank() }
                        ?: p?.asrModelId?.takeIf { it.isNotBlank() }
                    when {
                        p?.id == "doubao_asr" || model?.contains("bigasr") == true -> "豆包 ASR"
                        p?.id == "siliconflow" -> "硅基流动"
                        p?.id == "dashscope" -> "通义千问 ASR"
                        else -> base
                    }
                }
                RouteBinding.SystemNativeAsr,
                RouteBinding.Unconfigured,
                -> "系统语音"
            }
        }

        internal fun applyEngineSelection(
            binding: RouteBinding,
            byokGateway: ByokGateway,
            prefStore: PrefStorePort?,
            modelPackRegistry: ModelPackRegistry?,
            aiGatewayRoutingStore: AiGatewayRoutingStore?,
        ): Result<Unit> {
            when (binding) {
                RouteBinding.OfflineOnly -> {
                    if (modelPackRegistry?.isKindReady(ModelPackKind.OFFLINE_ASR) != true) {
                        return Result.failure(IllegalStateException("请先在设置页下载离线 SenseVoice 模型"))
                    }
                }
                is RouteBinding.Provider -> {
                    val auth = byokGateway.resolveAuthorizedCredential(binding.providerId)
                    if (auth is CredentialAuthResult.Denied) {
                        val msg = if (auth.errorKind == com.typeneo.contracts.ProbeErrorKind.ENDPOINT_REAUTH_REQUIRED) {
                            "供应商端点已变更，请先在设置页重新授权"
                        } else {
                            "请先在设置页填写该供应商 API Key"
                        }
                        return Result.failure(IllegalStateException(msg))
                    }
                    val p = (auth as CredentialAuthResult.Authorized).provider
                    val hasModel = !p.asrModelId.isNullOrBlank() ||
                        AiGatewayCatalog.asrPresetIdsFor(p.id).isNotEmpty()
                    if (!hasModel) {
                        return Result.failure(IllegalStateException("该供应商暂不支持 ASR 语音识别"))
                    }
                }
                RouteBinding.SystemNativeAsr -> Unit
                RouteBinding.Unconfigured -> Unit
            }

            if (byokGateway.getBinding(AiScene.ONLINE_ASR) != binding) {
                aiGatewayRoutingStore?.setPrimaryModelOverride(AiScene.ONLINE_ASR, null)
            }
            byokGateway.bindScene(AiScene.ONLINE_ASR, binding)
            if (binding == RouteBinding.OfflineOnly && prefStore?.prefs?.value?.workerEnabled == false) {
                prefStore.update { it.copy(workerEnabled = true) }
            }
            return Result.success(Unit)
        }
    }
}
