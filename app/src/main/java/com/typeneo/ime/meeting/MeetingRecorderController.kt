package com.typeneo.ime.meeting

import android.Manifest
import android.annotation.SuppressLint
import android.content.BroadcastReceiver
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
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
import com.typeneo.ai.AsrCapabilityProfile
import com.typeneo.ai.AsrCapabilityResolver
import com.typeneo.ai.AsrTranscribeResult
import com.typeneo.ai.AsrTransportProtocol
import com.typeneo.ai.ByokGateway
import com.typeneo.ai.CloudStreamingAsrSession
import com.typeneo.ai.CredentialAuthResult
import com.typeneo.ai.DoubaoSaucWebSocketClient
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
import com.typeneo.ime.voice.SpeechLift
import com.typeneo.worker.ModelPackKind
import com.typeneo.worker.ModelPackRegistry
import com.typeneo.worker.SecondPassGuard
import com.typeneo.worker.StreamingAsrProvider
import com.typeneo.worker.StreamingAsrSession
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
 * Tracks soft-pause quiet runs inside a continuous speech buffer and chooses the longest
 * quiet midpoint (minimum [MIN_PAUSE_MS]) for graceful chunk splitting instead of slicing mid-word.
 */
internal class SoftPauseTracker(
    private val sampleRateHz: Int = MeetingRecorderController.SAMPLE_RATE_HZ,
    private val minPauseMs: Long = MIN_PAUSE_MS,
) {
    private data class PauseRun(var midByte: Int, var durationMs: Long)

    private var inQuiet: Boolean = false
    private var quietStartByte: Int = 0
    private var quietDurationMs: Long = 0L
    private var activeRun: PauseRun? = null
    private val runs = ArrayList<PauseRun>()

    fun onFrame(isQuiet: Boolean, frameStartByte: Int, frameLenBytes: Int, frameMs: Long) {
        if (isQuiet) {
            if (!inQuiet) {
                inQuiet = true
                quietStartByte = frameStartByte
                quietDurationMs = 0L
                activeRun = null
            }
            quietDurationMs += frameMs
            if (quietDurationMs >= minPauseMs) {
                val endByte = frameStartByte + frameLenBytes
                val mid = ((quietStartByte + endByte) / 2) and 1.inv()
                val cur = activeRun
                if (cur == null) {
                    val run = PauseRun(mid, quietDurationMs)
                    activeRun = run
                    runs.add(run)
                } else {
                    cur.midByte = mid
                    cur.durationMs = quietDurationMs
                }
            }
        } else {
            inQuiet = false
            quietDurationMs = 0L
            activeRun = null
        }
    }

    /**
     * Returns the even-byte midpoint offset of the longest qualifying soft pause strictly inside
     * `[minLeftBytes, totalBytes - 2]`, or `-1` if no qualifying soft pause falls in that window.
     */
    fun bestSplitByte(totalBytes: Int, minLeftBytes: Int): Int {
        var bestMid = -1
        var bestDur = -1L
        val upper = totalBytes - 2
        for (r in runs) {
            if (r.durationMs >= minPauseMs && r.midByte >= minLeftBytes && r.midByte < upper && r.durationMs >= bestDur) {
                bestDur = r.durationMs
                bestMid = r.midByte
            }
        }
        return if (bestMid >= 0) bestMid and 1.inv() else -1
    }

    fun reset() {
        inQuiet = false
        quietStartByte = 0
        quietDurationMs = 0L
        activeRun = null
        runs.clear()
    }

    companion object {
        const val MIN_PAUSE_MS: Long = 256L
    }
}

/**
 * Rolling non-VAD PCM16 buffer (up to [maxDurationMs]) that rescues quiet utterances
 * missed by energy VAD whenever [SpeechLift.hasSpeechLift] detects >= 27 dB lift
 * over the 10th-percentile floor.
 */
internal class QuietSpeechRescueBuffer(
    private val sampleRateHz: Int = MeetingRecorderController.SAMPLE_RATE_HZ,
    minDurationMs: Long = 1_500L,
    maxDurationMs: Long = 2_500L,
    private val liftThresholdDb: Float = SpeechLift.SPEECH_LIFT_DB,
) {
    private val minBytes: Int = (((sampleRateHz * 2L) * minDurationMs) / 1000L).toInt() and 1.inv()
    private val maxBytes: Int = (((sampleRateHz * 2L) * maxDurationMs) / 1000L).toInt() and 1.inv()
    private var buf = ByteArray(0)

    val sizeBytes: Int
        get() = buf.size

    fun append(data: ByteArray, offset: Int = 0, length: Int = data.size - offset) {
        val alignedLen = length.coerceAtLeast(0).coerceAtMost((data.size - offset).coerceAtLeast(0)) and 1.inv()
        if (alignedLen <= 0 || maxBytes <= 0) return
        if (alignedLen >= maxBytes) {
            val start = offset + (alignedLen - maxBytes)
            buf = data.copyOfRange(start, start + maxBytes)
            return
        }
        val keepFromOld = (maxBytes - alignedLen).coerceAtMost(buf.size) and 1.inv()
        val oldStart = buf.size - keepFromOld
        val next = ByteArray(keepFromOld + alignedLen)
        if (keepFromOld > 0) {
            System.arraycopy(buf, oldStart, next, 0, keepFromOld)
        }
        System.arraycopy(data, offset, next, keepFromOld, alignedLen)
        buf = next
    }

    fun maybeRescue(): ByteArray? {
        if (buf.size < minBytes) return null
        if (!SpeechLift.hasSpeechLift(buf, thresholdDb = liftThresholdDb)) return null
        val peakWinRms = maxWindowRms(buf)
        if (peakWinRms < MIN_AUDIBLE_PEAK_WINDOW_RMS) return null
        // Before hitting maxBytes, wait until the trailing ~64ms drops back down so a soft
        // utterance is rescued intact instead of being sliced after its first ~0.1s.
        if (buf.size < maxBytes) {
            val tailBytes = SpeechLift.FRAME_SAMPLES * 2 * 2 // 2 × 32ms = 64ms
            val tailStart = (buf.size - tailBytes).coerceAtLeast(0) and 1.inv()
            val tailRms = sliceRms(buf, tailStart, buf.size - tailStart)
            if (tailRms > peakWinRms * TAIL_QUIET_RATIO) return null
        }
        val rescued = buf
        buf = ByteArray(0)
        return rescued
    }

    fun reset() {
        buf = ByteArray(0)
    }

    private fun maxWindowRms(pcmBytes: ByteArray): Double {
        val totalSamples = pcmBytes.size / 2
        val frameCount = totalSamples / SpeechLift.FRAME_SAMPLES
        if (frameCount <= 0) return 0.0
        val frameMeanSq = DoubleArray(frameCount)
        for (f in 0 until frameCount) {
            val baseByte = f * SpeechLift.FRAME_SAMPLES * 2
            var sumSq = 0.0
            for (i in 0 until SpeechLift.FRAME_SAMPLES) {
                val idx = baseByte + i * 2
                val lo = pcmBytes[idx].toInt() and 0xFF
                val hi = pcmBytes[idx + 1].toInt()
                val s = ((hi shl 8) or lo).toShort().toInt() / 32768.0
                sumSq += s * s
            }
            frameMeanSq[f] = sumSq / SpeechLift.FRAME_SAMPLES
        }
        val win = SpeechLift.WINDOW_FRAMES.coerceAtMost(frameCount)
        var winSum = 0.0
        for (i in 0 until win) winSum += frameMeanSq[i]
        var maxMean = winSum / win
        for (i in win until frameCount) {
            winSum += frameMeanSq[i] - frameMeanSq[i - win]
            val mean = winSum / win
            if (mean > maxMean) maxMean = mean
        }
        return kotlin.math.sqrt(maxMean)
    }

    private fun sliceRms(pcmBytes: ByteArray, offset: Int, length: Int): Double {
        val samples = length / 2
        if (samples <= 0) return 0.0
        var sumSq = 0.0
        for (i in 0 until samples) {
            val idx = offset + i * 2
            val lo = pcmBytes[idx].toInt() and 0xFF
            val hi = pcmBytes[idx + 1].toInt()
            val s = ((hi shl 8) or lo).toShort().toInt() / 32768.0
            sumSq += s * s
        }
        return kotlin.math.sqrt(sumSq / samples)
    }

    companion object {
        private const val MIN_AUDIBLE_PEAK_WINDOW_RMS: Double = 0.0003
        private const val TAIL_QUIET_RATIO: Double = 0.35
    }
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
    private val knownVoicesStore: KnownVoicesStore? = null,
    private val allowMeetingWhileScreenOffProvider: () -> Boolean = { false },
    private val onExternalPauseOrStop: () -> Unit = {},
    private val streamingAsrProvider: StreamingAsrProvider? = null,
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

    private val cloudUploadExecutor = newIdleReclaimingPool(
        coreSize = 3,
        maxSize = 3,
        keepAliveSec = 30L,
        threadName = "typeneo-meeting-cloud",
    )
    private val offlineDecodeExecutor = newIdleReclaimingPool(
        coreSize = 1,
        maxSize = 1,
        keepAliveSec = 30L,
        threadName = "typeneo-meeting-offline",
    )
    private val partialDecodeExecutor = newIdleReclaimingPool(
        coreSize = 1,
        maxSize = 1,
        keepAliveSec = 30L,
        threadName = "typeneo-meeting-partial",
    )
    private val pipeWriterExecutor = newIdleReclaimingPool(
        coreSize = 4,
        maxSize = 4,
        keepAliveSec = 30L,
        threadName = "typeneo-meeting-pipe",
    )

    private val clusterer = MeetingSpeakerClusterer(
        sampleRateHz = SAMPLE_RATE_HZ,
        embeddingProvider = speakerEmbeddingProvider,
    )
    private val committer = OrderedChunkCommitter<ChunkCommitPayload>()
    private val stablePartial = StableText()
    private val clusterLock = Any()
    private val screenOffReceiverRegistered = AtomicBoolean(false)
    private val screenOffReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action != Intent.ACTION_SCREEN_OFF) return
            if (recordingFlag.get() && !pausedFlag.get() && !allowMeetingWhileScreenOffProvider()) {
                pauseWithStatus("已息屏自动暂停录音", userInitiated = true)
            }
        }
    }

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
        ).let { base ->
            val cap = resolveActiveCapability(
                resolveCaptureModeForState(byokGateway, prefStore, modelPackRegistry, aiGatewayRoutingStore),
            )
            base.copy(
                cloudDiarizationActive = cap.supportsSessionDiarization,
                activeCapabilityBadge = cap.summaryBadge,
                activeCapabilityNote = cap.orchestrationNote,
            )
        },
    )
    val state: StateFlow<MeetingState> = _state.asStateFlow()

    @Volatile
    private var captureThread: Thread? = null
    @Volatile
    private var pausedCaptureThread: Thread? = null
    @Volatile
    private var activeAudioRecord: AudioRecord? = null
    @Volatile
    private var activeSaucSession: CloudStreamingAsrSession? = null
    @Volatile
    private var persistedSpeakerContextProviderId: String? = null
    @Volatile
    private var persistedSpeakerContextId: String? = null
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
        val cap = resolveActiveCapability(resolveCaptureMode())
        val neuralReady = speakerEmbeddingProvider?.isAvailable == true
        val whisperOn = whisperModeProvider()
        updateState {
            it.copy(
                neuralSpeakerIdReady = neuralReady,
                cloudDiarizationActive = cap.supportsSessionDiarization,
                availableEngines = options,
                activeEngineLabel = activeLabel,
                activeEngineBinding = activeBinding,
                whisperPickupOn = whisperOn,
                activeCapabilityBadge = cap.summaryBadge,
                activeCapabilityNote = cap.orchestrationNote,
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
        val newCap = resolveActiveCapability(newMode)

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
                        cloudDiarizationActive = newCap.supportsSessionDiarization,
                        activeEngineLabel = activeLabel,
                        activeEngineBinding = activeBinding,
                        availableEngines = options,
                        activeCapabilityBadge = newCap.summaryBadge,
                        activeCapabilityNote = newCap.orchestrationNote,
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
                    cloudDiarizationActive = newCap.supportsSessionDiarization,
                    activeEngineLabel = activeLabel,
                    activeEngineBinding = activeBinding,
                    availableEngines = options,
                    activeCapabilityBadge = newCap.summaryBadge,
                    activeCapabilityNote = newCap.orchestrationNote,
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
                    cloudDiarizationActive = newCap.supportsSessionDiarization,
                    activeEngineLabel = activeLabel,
                    activeEngineBinding = activeBinding,
                    availableEngines = options,
                    activeCapabilityBadge = newCap.summaryBadge,
                    activeCapabilityNote = newCap.orchestrationNote,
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
            val cap = resolveActiveCapability(resolvedMode)
            updateState {
                it.copy(
                    isPaused = false,
                    cloudDiarizationActive = cap.supportsSessionDiarization,
                    activeCapabilityBadge = cap.summaryBadge,
                    activeCapabilityNote = cap.orchestrationNote,
                    errorMessage = null,
                    statusText = statusLabelForMode(resolvedMode),
                )
            }
            registerScreenOffReceiver()
            onRecordingStateChanged(true)
            if (shouldPrewarmOfflineWorker(resolvedMode)) {
                runCatching { prewarmOfflineWorker() }
            }
            mainHandler.removeCallbacks(timerRunnable)
            mainHandler.postDelayed(timerRunnable, 500L)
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
                knownVoicesStore?.loadAllWithPrints()?.let { known ->
                    if (known.isNotEmpty()) {
                        clusterer.seedKnownVoices(known.map { it.name to it.embedding })
                    }
                }
                committer.reset()
                stablePartial.reset()
            }
            elapsedBeforePauseMs = 0L
            persistedSpeakerContextProviderId = null
            persistedSpeakerContextId = null
        } else {
            synchronized(clusterLock) {
                committer.reset()
                stablePartial.reset()
            }
        }
        sessionStartMs = System.currentTimeMillis()
        recordingFlag.set(true)
        pausedFlag.set(false)
        activeCaptureMode = resolvedMode
        registerScreenOffReceiver()
        MeetingForegroundService.start(appCtx)
        onRecordingStateChanged(true)

        if (shouldPrewarmOfflineWorker(resolvedMode)) {
            runCatching { prewarmOfflineWorker() }
        }

        val startCap = resolveActiveCapability(resolvedMode)
        updateState {
            it.copy(
                isRecording = true,
                isPaused = false,
                startedAtMillis = startedAt,
                neuralSpeakerIdReady = speakerEmbeddingProvider?.isAvailable == true,
                cloudDiarizationActive = startCap.supportsSessionDiarization,
                activeCapabilityBadge = startCap.summaryBadge,
                activeCapabilityNote = startCap.orchestrationNote,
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

    fun isActivelyListening(): Boolean = recordingFlag.get() && !pausedFlag.get()

    fun pause() {
        pauseWithStatus("已暂停", userInitiated = true)
    }

    fun pauseForDictation() {
        pauseWithStatus("键盘语音中 · 会议已暂挂", userInitiated = false)
    }

    fun resumeFromDictation() {
        if (!recordingFlag.get() || !pausedFlag.get()) return
        startOrResume()
    }

    private fun pauseWithStatus(statusText: String, userInitiated: Boolean) {
        if (!recordingFlag.get() || pausedFlag.get()) return
        if (userInitiated) {
            onExternalPauseOrStop()
        }
        elapsedBeforePauseMs += (System.currentTimeMillis() - sessionStartMs)
        pausedFlag.set(true)
        utteranceGen.incrementAndGet()
        synchronized(clusterLock) { stablePartial.reset() }
        unregisterScreenOffReceiver()
        mainHandler.removeCallbacks(timerRunnable)
        // Release AudioRecord / mic and system recognizer immediately while paused.
        pausedCaptureThread = stopActiveCaptureOnly()
        updateState { it.copy(isPaused = true, audioLevel = 0f, livePartialText = "", statusText = statusText) }
        onRecordingStateChanged(false)
    }

    fun stop() {
        if (!recordingFlag.get()) return
        onExternalPauseOrStop()
        unregisterScreenOffReceiver()
        if (!pausedFlag.get()) {
            elapsedBeforePauseMs += (System.currentTimeMillis() - sessionStartMs)
        }
        recordingFlag.set(false)
        pausedFlag.set(false)
        utteranceGen.incrementAndGet()
        synchronized(clusterLock) { stablePartial.reset() }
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
        val centroid = synchronized(clusterLock) {
            clusterer.lockSpeakerName(speakerId)
            clusterer.getEmbeddingCentroid(speakerId)
        }
        if (centroid != null) {
            val store = knownVoicesStore
            if (store != null) {
                scope.launch(Dispatchers.IO) {
                    store.save(clean, centroid)
                }
            }
        }
        updateState { st ->
            st.copy(speakerNames = st.speakerNames + (speakerId to clean))
        }
    }

    fun clearKnownVoices() {
        knownVoicesStore?.clearAll()
    }

    private fun registerScreenOffReceiver() {
        if (!screenOffReceiverRegistered.compareAndSet(false, true)) return
        runCatching {
            val filter = IntentFilter(Intent.ACTION_SCREEN_OFF)
            ContextCompat.registerReceiver(
                appCtx,
                screenOffReceiver,
                filter,
                ContextCompat.RECEIVER_NOT_EXPORTED,
            )
        }.onFailure {
            screenOffReceiverRegistered.set(false)
        }
    }

    private fun unregisterScreenOffReceiver() {
        if (!screenOffReceiverRegistered.compareAndSet(true, false)) return
        runCatching {
            appCtx.unregisterReceiver(screenOffReceiver)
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
        persistedSpeakerContextProviderId = null
        persistedSpeakerContextId = null
        val resetCap = resolveActiveCapability(resolveCaptureMode())
        _state.value = MeetingState(
            neuralSpeakerIdReady = speakerEmbeddingProvider?.isAvailable == true,
            cloudDiarizationActive = resetCap.supportsSessionDiarization,
            activeEngineLabel = computeActiveEngineLabel(byokGateway, modelPackRegistry, aiGatewayRoutingStore),
            activeEngineBinding = effectiveEngineBinding(byokGateway),
            availableEngines = buildEngineOptions(byokGateway, modelPackRegistry, aiGatewayRoutingStore),
            whisperPickupOn = whisperModeProvider(),
            activeCapabilityBadge = resetCap.summaryBadge,
            activeCapabilityNote = resetCap.orchestrationNote,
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

    fun copySummaryToClipboard(): Boolean {
        val summary = _state.value.summaryMarkdown?.trim().orEmpty()
        if (summary.isEmpty()) return false
        return runCatching {
            val cm = appCtx.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                ?: return@runCatching false
            cm.setPrimaryClip(ClipData.newPlainText("TypeNeo AI 会议纪要", summary))
            true
        }.getOrDefault(false)
    }

    fun generateSummary() {
        generateAiSummary()
    }

    fun generateAiSummary() {
        val st = _state.value
        if (st.isSummarizing) return
        if (st.segments.isEmpty()) {
            mainHandler.post { Toast.makeText(appCtx, "暂无可总结的会议记录", Toast.LENGTH_SHORT).show() }
            return
        }
        if (byokGateway.getBinding(AiScene.THINK_REWRITE_ASK) == RouteBinding.Unconfigured) {
            updateState { it.copy(errorMessage = "请先在设置中配置对话大模型（BYOK）") }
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
        val generator = MeetingSummaryGenerator(aiTextClient)
        scope.launch(Dispatchers.IO) {
            when (
                val res = generator.generate(
                    rawTranscript = transcript,
                    onPartialDelta = { partial ->
                        if (sessionGen.get() != mySessionGen || summaryGen.get() != mySumGen) return@generate
                        updateState { it.copy(summaryMarkdown = partial) }
                    },
                    onActiveTxnChanged = { id ->
                        if (sessionGen.get() == mySessionGen && summaryGen.get() == mySumGen) {
                            activeSummaryTxnId = id
                        }
                    },
                )
            ) {
                is MeetingSummaryGenerator.SummaryResult.Success -> {
                    if (sessionGen.get() != mySessionGen || summaryGen.get() != mySumGen) return@launch
                    activeSummaryTxnId = -1L
                    updateState {
                        it.copy(
                            isSummarizing = false,
                            summaryMarkdown = res.markdown,
                            errorMessage = null,
                        )
                    }
                }
                is MeetingSummaryGenerator.SummaryResult.Error -> {
                    if (sessionGen.get() != mySessionGen || summaryGen.get() != mySumGen) return@launch
                    activeSummaryTxnId = -1L
                    updateState {
                        it.copy(
                            isSummarizing = false,
                            errorMessage = "AI 纪要失败：${res.message}",
                        )
                    }
                }
            }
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

    private fun effectiveCloudModel(mode: MeetingCaptureMode.CloudAsr): String {
        val explicit = mode.modelIdOverride?.takeIf { it.isNotBlank() }
        if (explicit != null) return explicit
        val isPrimary = byokGateway.getBinding(AiScene.ONLINE_ASR) == RouteBinding.Provider(mode.providerId)
        val override = if (isPrimary) {
            aiGatewayRoutingStore?.getPrimaryModelOverride(AiScene.ONLINE_ASR)?.takeIf { it.isNotBlank() }
        } else {
            null
        }
        return override ?: byokGateway.getProvider(mode.providerId)?.asrModelId.orEmpty()
    }

    private fun resolveActiveCapability(mode: MeetingCaptureMode): AsrCapabilityProfile = when (mode) {
        MeetingCaptureMode.OfflineSenseVoice -> AsrCapabilityResolver.resolveForBinding(RouteBinding.OfflineOnly)
        is MeetingCaptureMode.CloudAsr -> {
            val p = byokGateway.getProvider(mode.providerId)
            AsrCapabilityResolver.resolveForBinding(
                binding = RouteBinding.Provider(mode.providerId),
                provider = p,
                modelIdOverride = effectiveCloudModel(mode),
            )
        }
        MeetingCaptureMode.SystemAsr,
        is MeetingCaptureMode.Unavailable,
        -> AsrCapabilityResolver.resolveForBinding(RouteBinding.SystemNativeAsr)
    }

    private fun shouldPrewarmOfflineWorker(mode: MeetingCaptureMode): Boolean =
        mode is MeetingCaptureMode.OfflineSenseVoice ||
            (mode is MeetingCaptureMode.CloudAsr &&
                resolveActiveCapability(mode).needsLocalStreamingPreview &&
                streamingAsrProvider?.isAvailable != true &&
                isOfflineSenseVoiceReady() &&
                prefStore?.prefs?.value?.workerEnabled == true)

    private fun launchCaptureForMode(
        mode: MeetingCaptureMode,
        mySessionGen: Long,
        myCaptureGen: Long,
        previousThread: Thread? = null,
    ) {
        when (mode) {
            is MeetingCaptureMode.CloudAsr -> {
                if (AsrCapabilityResolver.isCloudStreamingWs(resolveActiveCapability(mode).protocol)) {
                    startCloudSaucMeetingLoop(mode, mySessionGen, myCaptureGen, previousThread)
                } else {
                    startPcmVadCaptureLoop(mode, mySessionGen, myCaptureGen, previousThread)
                }
            }
            is MeetingCaptureMode.OfflineSenseVoice ->
                startPcmVadCaptureLoop(mode, mySessionGen, myCaptureGen, previousThread)
            MeetingCaptureMode.SystemAsr -> startSystemSpeechFallbackLoop(mySessionGen, myCaptureGen)
            is MeetingCaptureMode.Unavailable -> {
                updateState { it.copy(errorMessage = mode.reason, statusText = mode.reason) }
            }
        }
    }

    @SuppressLint("MissingPermission")
    private fun startCloudSaucMeetingLoop(
        mode: MeetingCaptureMode.CloudAsr,
        mySessionGen: Long,
        myCaptureGen: Long,
        previousThread: Thread? = null,
    ) {
        val thread = Thread({
            if (previousThread != null && previousThread !== Thread.currentThread()) {
                runCatching { previousThread.join(500L) }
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
            val effectiveModel = effectiveCloudModel(mode)
            val isXfyun = AsrCapabilityResolver.isXfyunRtasrModel(
                effectiveModel,
                byokGateway.getProvider(mode.providerId)?.baseUrl.orEmpty(),
                mode.providerId,
            )
            val providerLabel = if (isXfyun) "讯飞流式" else "豆包流式"
            val tracker = SaucUtteranceTracker(initialBaseOffsetMs = elapsedBeforePauseMs)
            val stateLock = Any()
            var wsErrorMessage: String? = null
            var wsClosed = false
            var wsReconnects = 0
            var wsFlushLatch = java.util.concurrent.CountDownLatch(1)
            var currentSauc: CloudStreamingAsrSession? = null

            fun currentSpeakerContextForProvider(): String? =
                if (persistedSpeakerContextProviderId == mode.providerId) {
                    persistedSpeakerContextId
                } else {
                    null
                }

            fun captureSpeakerContext(session: CloudStreamingAsrSession?) {
                val ctxId = session?.speakerContextId?.trim()
                if (!ctxId.isNullOrEmpty() && sessionGen.get() == mySessionGen) {
                    persistedSpeakerContextProviderId = mode.providerId
                    persistedSpeakerContextId = ctxId
                }
            }

            fun openFreshSaucSession(baseOffsetMs: Long): CloudStreamingAsrSession? {
                val latch = java.util.concurrent.CountDownLatch(1)
                synchronized(stateLock) {
                    wsFlushLatch = latch
                    tracker.resetForNewConnection(baseOffsetMs)
                    wsErrorMessage = null
                    wsClosed = false
                }
                val session = asrTransport.openCloudStreamingMeetingSession(
                    providerId = mode.providerId,
                    modelIdOverride = effectiveModel,
                    hotwords = emptyList(),
                    speakerContextId = currentSpeakerContextForProvider(),
                    listener = object : DoubaoSaucWebSocketClient.SaucSessionListener {
                        override fun onResponse(event: DoubaoSaucWebSocketClient.SaucServerEvent.Response) {
                            if (sessionGen.get() != mySessionGen || captureGen.get() != myCaptureGen) return
                            val nowOff = elapsedBeforePauseMs + (System.currentTimeMillis() - sessionStartMs)
                            val update = synchronized(stateLock) {
                                // Reset retry budget once this session proves healthy with a live response.
                                wsReconnects = 0
                                tracker.onResponse(event, nowOffsetMs = nowOff)
                            }
                            update.committed.forEach { seg ->
                                appendSegment(
                                    speakerId = seg.speakerId,
                                    startOffsetMs = seg.startOffsetMs,
                                    endOffsetMs = seg.endOffsetMs,
                                    text = seg.text,
                                    clearPartial = false,
                                )
                            }
                            val partial = update.partialText
                            if (partial != null) {
                                updateState { it.copy(livePartialText = partial) }
                            }
                            if (event.isFinalPacket) {
                                latch.countDown()
                            }
                        }

                        override fun onError(code: Int, message: String) {
                            synchronized(stateLock) {
                                wsErrorMessage = "${providerLabel}连接异常 ($code): $message"
                                wsClosed = true
                            }
                            latch.countDown()
                        }

                        override fun onClosed() {
                            synchronized(stateLock) {
                                wsClosed = true
                            }
                            latch.countDown()
                        }
                    },
                )
                activeSaucSession = session
                return session
            }

            fun finishAndCloseSauc(session: CloudStreamingAsrSession?, awaitFlush: Boolean) {
                if (session == null) return
                captureSpeakerContext(session)
                val latch = synchronized(stateLock) { wsFlushLatch }
                runCatching { session.finishAudio() }
                if (awaitFlush) {
                    val deadlineNs = System.nanoTime() + 2_500_000_000L
                    while (System.nanoTime() < deadlineNs && latch.count > 0L) {
                        if (sessionGen.get() != mySessionGen || captureGen.get() != myCaptureGen) break
                        try {
                            latch.await(100L, java.util.concurrent.TimeUnit.MILLISECONDS)
                        } catch (_: InterruptedException) {
                            // Clear interrupt briefly only if gracefully stopping/pausing current session.
                            if (sessionGen.get() != mySessionGen || captureGen.get() != myCaptureGen) break
                        }
                    }
                }
                captureSpeakerContext(session)
                runCatching { session.cancel() }
                if (activeSaucSession === session) {
                    activeSaucSession = null
                }
            }

            val readBuf = ByteArray(3200) // 100ms at 16kHz PCM16
            val sendBuf = ByteArray(3200)
            try {
                recorder.startRecording()
                currentSauc = openFreshSaucSession(elapsedBeforePauseMs)
                if (currentSauc == null) {
                    updateState {
                        it.copy(
                            errorMessage = "${providerLabel} ASR 未配置有效凭证或模型不支持",
                            statusText = "${providerLabel}启动失败",
                        )
                    }
                    return@Thread
                }

                while (recordingFlag.get() &&
                    sessionGen.get() == mySessionGen &&
                    captureGen.get() == myCaptureGen &&
                    !Thread.currentThread().isInterrupted
                ) {
                    if (pausedFlag.get()) {
                        finishAndCloseSauc(currentSauc, awaitFlush = true)
                        currentSauc = null
                        updateState { it.copy(livePartialText = "") }
                        Thread.sleep(30L)
                        continue
                    }

                    if (currentSauc == null) {
                        currentSauc = openFreshSaucSession(elapsedBeforePauseMs)
                        if (currentSauc == null) break
                    }

                    val (errMsg, closedUnexpectedly) = synchronized(stateLock) {
                        wsErrorMessage to wsClosed
                    }
                    if (errMsg != null || closedUnexpectedly) {
                        val displayMsg = errMsg ?: "${providerLabel}连接已断开，正在尝试重连"
                        updateState { it.copy(errorMessage = displayMsg) }
                        finishAndCloseSauc(currentSauc, awaitFlush = false)
                        currentSauc = null
                        if (wsReconnects < 1 &&
                            recordingFlag.get() &&
                            !pausedFlag.get() &&
                            sessionGen.get() == mySessionGen &&
                            captureGen.get() == myCaptureGen
                        ) {
                            synchronized(stateLock) { wsReconnects++ }
                            Thread.sleep(1_200L)
                            if (recordingFlag.get() &&
                                !pausedFlag.get() &&
                                sessionGen.get() == mySessionGen &&
                                captureGen.get() == myCaptureGen
                            ) {
                                val nextBase = elapsedBeforePauseMs + (System.currentTimeMillis() - sessionStartMs)
                                currentSauc = openFreshSaucSession(nextBase)
                                continue
                            }
                        }
                        break
                    }

                    val read = recorder.read(readBuf, 0, readBuf.size)
                    if (read <= 0) {
                        Thread.sleep(20L)
                        continue
                    }

                    val rms = PcmAudioPreProcessor.computeNormalizedRms(readBuf, read)
                    val whisper = whisperModeProvider()
                    val level = (rms / if (whisper) 0.055f else 0.12f).coerceIn(0f, 1f)
                    updateState { it.copy(audioLevel = level) }

                    System.arraycopy(readBuf, 0, sendBuf, 0, read)
                    val exactChunk = if (read == sendBuf.size) sendBuf else sendBuf.copyOf(read)
                    val normalized = PcmAudioPreProcessor.normalizePcm16Le(exactChunk, SAMPLE_RATE_HZ, whisper)
                    currentSauc?.sendPcm(normalized, 0, normalized.size)
                }
            } catch (_: InterruptedException) {
                // Expected on pause/stop/engine switch.
            } catch (e: Throwable) {
                if (sessionGen.get() == mySessionGen && captureGen.get() == myCaptureGen) {
                    updateState { it.copy(errorMessage = "${providerLabel}录音异常：${e.message ?: e::class.java.simpleName}") }
                }
            } finally {
                // Release AudioRecord BEFORE flushing final WS frame so resume/switch never waits for mic.
                runCatching { recorder.stop() }
                runCatching { recorder.release() }
                if (activeAudioRecord === recorder) {
                    activeAudioRecord = null
                }
                val gracefulFlush = sessionGen.get() == mySessionGen && captureGen.get() == myCaptureGen
                finishAndCloseSauc(currentSauc, awaitFlush = gracefulFlush)
                if (captureThread === Thread.currentThread()) {
                    captureThread = null
                }
            }
        }, "typeneo-meeting-sauc").apply { isDaemon = true }
        captureThread = thread
        thread.start()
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
            val model = effectiveCloudModel(mode)
            if (AsrCapabilityResolver.isXfyunRtasrModel(model, p?.baseUrl.orEmpty(), mode.providerId)) {
                "监听中 · 讯飞实时大模型（原生流式+方言+声纹）"
            } else if (p?.id == "doubao_asr" || model.contains("bigasr") || model.contains("sauc") || model.contains("seed-asr-realtime")) {
                if (AsrCapabilityResolver.isDoubaoRealtimeModel(model, p?.baseUrl.orEmpty())) {
                    val ver = if (model.contains("2.0", ignoreCase = true)) "2.0" else "2.5"
                    "监听中 · 豆包实时 $ver（原生流式+声纹）"
                } else if (AsrCapabilityResolver.isDoubaoSaucModel(model, p?.baseUrl.orEmpty())) {
                    "监听中 · 豆包流式 ASR（原生流式+声纹）"
                } else {
                    "监听中 · 豆包 ASR"
                }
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
            val softPauseTracker = SoftPauseTracker(SAMPLE_RATE_HZ)
            val quietRescueBuffer = QuietSpeechRescueBuffer(SAMPLE_RATE_HZ)
            val streamingBridge = MeetingStreamingCaptionBridge(
                provider = streamingAsrProvider,
                stableText = stablePartial,
                stableLock = clusterLock,
                onPreviewUpdate = { preview -> updateState { it.copy(livePartialText = preview) } },
            )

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
                            streamingBridge.discard()
                            chunkOut.reset()
                            vad.reset()
                            softPauseTracker.reset()
                            synchronized(clusterLock) { stablePartial.reset() }
                            speaking = false
                            silenceMs = 0L
                            speechMs = 0L
                            lastPartialTriggerMs = 0L
                        }
                        quietRescueBuffer.reset()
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
                            quietRescueBuffer.reset()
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
                            streamingBridge.onUtteranceStart(preRollBytes)
                            softPauseTracker.reset()
                            lastPartialTriggerMs = 0L
                        }
                        val frameStartByte = chunkOut.size()
                        chunkOut.write(readBuf, 0, read)
                        softPauseTracker.onFrame(isQuiet = false, frameStartByte, read, frameMs)
                        speechMs += frameMs
                        silenceMs = 0L
                    } else if (speaking) {
                        val frameStartByte = chunkOut.size()
                        chunkOut.write(readBuf, 0, read)
                        softPauseTracker.onFrame(isQuiet = true, frameStartByte, read, frameMs)
                        silenceMs += frameMs
                        speechMs += frameMs
                    } else {
                        quietRescueBuffer.append(readBuf, 0, read)
                        val rescued = quietRescueBuffer.maybeRescue()
                        if (rescued != null && rescued.size >= MIN_UTTERANCE_BYTES) {
                            val rescuedMs = (rescued.size / 2) * 1000L / SAMPLE_RATE_HZ
                            val endOff = (elapsedBeforePauseMs + (System.currentTimeMillis() - sessionStartMs))
                                .coerceAtLeast(0L)
                            val startOff = (endOff - rescuedMs).coerceAtLeast(0L)
                            val flushedUttGen = utteranceGen.incrementAndGet()
                            dispatchFinalChunk(mode, rescued, startOff, endOff, mySessionGen, myCaptureGen, flushedUttGen)
                        }
                    }

                    // Plan A: true ~100 ms word-by-word streaming via Zipformer-14M INT8
                    val streamingActive = speaking && streamingBridge.hasActiveSession
                    if (streamingActive) {
                        streamingBridge.onFrame(readBuf, 0, read)
                    }

                    // Plan B: single-flight 600 ms rolling preview via local SenseVoice when streaming pack is absent
                    val nowMs = System.currentTimeMillis()
                    val canRunPartial = !streamingActive && (
                        (mode is MeetingCaptureMode.OfflineSenseVoice) ||
                            (mode is MeetingCaptureMode.CloudAsr &&
                                isOfflineSenseVoiceReady() &&
                                prefStore?.prefs?.value?.workerEnabled == true)
                        )
                    if (speaking &&
                        canRunPartial &&
                        speechMs >= PARTIAL_MIN_SPEECH_MS &&
                        speechMs <= OFFLINE_PARTIAL_MAX_SPEECH_MS &&
                        (nowMs - lastPartialTriggerMs) >= partialIntervalMs &&
                        finalInFlightCount.get() == 0 &&
                        partialInFlight.compareAndSet(false, true)
                    ) {
                        lastPartialTriggerMs = nowMs
                        val rawChunk = chunkOut.toByteArray()
                        val partialRaw = capPartialPreviewPcm(rawChunk)
                        val partialPcm = PcmAudioPreProcessor.normalizePcm16Le(
                            pcmBytes = partialRaw,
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
                                            val stable = synchronized(clusterLock) {
                                                stablePartial.update(clean).ifEmpty { clean }
                                            }
                                            updateState { it.copy(livePartialText = stable) }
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
                        val allPcm = chunkOut.toByteArray()
                        val startOff = chunkStartOffsetMs
                        val hitMaxChunk = speechMs >= maxChunkMs && silenceMs < VAD_SILENCE_FLUSH_MS
                        val splitByte = if (hitMaxChunk) {
                            val tailWindowMin = (allPcm.size / 2).coerceAtLeast(MIN_UTTERANCE_BYTES)
                            softPauseTracker.bestSplitByte(allPcm.size, tailWindowMin)
                        } else {
                            -1
                        }
                        if (splitByte > 0) {
                            val leftPcm = allPcm.copyOfRange(0, splitByte)
                            val rightPcm = allPcm.copyOfRange(splitByte, allPcm.size)
                            val leftMs = (leftPcm.size / 2) * 1000L / SAMPLE_RATE_HZ
                            val rightMs = (rightPcm.size / 2) * 1000L / SAMPLE_RATE_HZ
                            val splitOff = startOff + leftMs
                            val flushedUttGen = utteranceGen.incrementAndGet()
                            // Close combined streaming session without passing it to SecondPassGuard
                            // for leftPcm alone: the session spanned leftPcm + rightPcm and would
                            // falsely trigger truncation fallback and duplicate rightPcm text.
                            streamingBridge.finishAndClose()
                            chunkOut.reset()
                            chunkOut.write(rightPcm)
                            synchronized(clusterLock) { stablePartial.reset() }
                            updateState { it.copy(livePartialText = "") }
                            streamingBridge.onUtteranceStart(rightPcm)
                            softPauseTracker.reset()
                            chunkStartOffsetMs = splitOff
                            speechMs = rightMs
                            silenceMs = silenceMs.coerceAtMost(rightMs)
                            lastPartialTriggerMs = 0L
                            dispatchFinalChunk(
                                mode = mode,
                                pcmBytes = leftPcm,
                                startOffsetMs = startOff,
                                endOffsetMs = splitOff,
                                mySessionGen = mySessionGen,
                                myCaptureGen = myCaptureGen,
                                flushedUttGen = flushedUttGen,
                                streamingPreviewText = "",
                            )
                        } else {
                            val endOff = startOff + speechMs
                            val flushedUttGen = utteranceGen.incrementAndGet()
                            val streamPreview = streamingBridge.finishAndClose()
                            chunkOut.reset()
                            vad.reset()
                            softPauseTracker.reset()
                            synchronized(clusterLock) { stablePartial.reset() }
                            speaking = false
                            silenceMs = 0L
                            speechMs = 0L
                            lastPartialTriggerMs = 0L
                            if (allPcm.size >= MIN_UTTERANCE_BYTES) {
                                dispatchFinalChunk(
                                    mode = mode,
                                    pcmBytes = allPcm,
                                    startOffsetMs = startOff,
                                    endOffsetMs = endOff,
                                    mySessionGen = mySessionGen,
                                    myCaptureGen = myCaptureGen,
                                    flushedUttGen = flushedUttGen,
                                    streamingPreviewText = streamPreview,
                                )
                            } else {
                                updateState { it.copy(livePartialText = "") }
                            }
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
                    val streamPreview = streamingBridge.finishAndClose()
                    dispatchFinalChunk(
                        mode = mode,
                        pcmBytes = pcm,
                        startOffsetMs = startOff,
                        endOffsetMs = endOff,
                        mySessionGen = mySessionGen,
                        myCaptureGen = myCaptureGen,
                        flushedUttGen = flushedUttGen,
                        streamingPreviewText = streamPreview,
                    )
                }
            } catch (_: InterruptedException) {
                // Clean exit
            } catch (e: Throwable) {
                if (sessionGen.get() == mySessionGen && captureGen.get() == myCaptureGen) {
                    updateState { it.copy(errorMessage = "录音异常：${e.message}") }
                }
            } finally {
                streamingBridge.discard()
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
        streamingPreviewText: String = "",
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
                            val clean = SecondPassGuard.chooseFinal(streamingPreviewText, text.trim())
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
                            val merges = clusterer.drainPendingMerges()
                            if (merges.isNotEmpty()) applyClusterMerges(merges)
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
                        val merges = clusterer.drainPendingMerges()
                        if (merges.isNotEmpty()) applyClusterMerges(merges)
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
                        val stable = synchronized(clusterLock) {
                            stablePartial.update(text).ifEmpty { text.trim() }
                        }
                        updateState { it.copy(livePartialText = stable) }
                    }

                    override fun onFinal(text: String) {
                        if (sessionGen.get() != mySessionGen || captureGen.get() != myCaptureGen) {
                            runCatching { rec.destroy() }
                            return
                        }
                        val clean = synchronized(clusterLock) { stablePartial.final(text) }
                        updateState { it.copy(livePartialText = "") }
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

    private fun applyClusterMerges(merges: Map<String, String>) {
        if (merges.isEmpty()) return
        fun resolve(label: String): String {
            var cur = label
            val seen = HashSet<String>()
            while (merges.containsKey(cur) && seen.add(cur)) {
                cur = merges.getValue(cur)
            }
            return cur
        }
        updateState { st ->
            val remappedSegs = st.segments.map { seg ->
                val target = resolve(seg.speakerId)
                if (target != seg.speakerId) seg.copy(speakerId = target) else seg
            }
            val remappedNames = LinkedHashMap<String, String>()
            for ((k, v) in st.speakerNames) {
                val target = resolve(k)
                if (target == k || !remappedNames.containsKey(target)) {
                    remappedNames[target] = v
                }
            }
            val remappedGenders = LinkedHashMap<String, SpeakerGender>()
            for ((k, v) in st.speakerGenders) {
                val target = resolve(k)
                if (target == k || remappedGenders[target] == null || remappedGenders[target] == SpeakerGender.UNKNOWN) {
                    remappedGenders[target] = v
                }
            }
            st.copy(
                segments = remappedSegs,
                speakerNames = remappedNames,
                speakerGenders = remappedGenders,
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
        unregisterScreenOffReceiver()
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
        internal const val PARTIAL_INTERVAL_OFFLINE_MS = 600L
        internal const val PARTIAL_INTERVAL_CLOUD_MS = 600L
        internal const val PARTIAL_MIN_SPEECH_MS = 450L
        internal fun newIdleReclaimingPool(
            coreSize: Int,
            maxSize: Int,
            keepAliveSec: Long = 30L,
            threadName: String,
        ): java.util.concurrent.ThreadPoolExecutor {
            val safeCore = coreSize.coerceAtLeast(1)
            val safeMax = maxSize.coerceAtLeast(safeCore)
            return java.util.concurrent.ThreadPoolExecutor(
                safeCore,
                safeMax,
                keepAliveSec,
                java.util.concurrent.TimeUnit.SECONDS,
                java.util.concurrent.LinkedBlockingQueue(),
            ) { r ->
                Thread(r, threadName).apply { isDaemon = true }
            }.apply {
                allowCoreThreadTimeOut(true)
            }
        }

        internal const val OFFLINE_PARTIAL_MAX_SPEECH_MS = 15_000L
        internal const val OFFLINE_PARTIAL_SNAPSHOT_MAX_BYTES = 12 * SAMPLE_RATE_HZ * 2
        private const val CLOUD_ASR_CALL_TIMEOUT_MS = 9_000L
        private const val COLD_DECODE_TIMEOUT_MS = 20_000L
        private const val WARM_DECODE_TIMEOUT_MS = 6_000L
        private const val MIN_UTTERANCE_BYTES = SAMPLE_RATE_HZ * 2 / 2 // 0.5s

        internal class SaucUtteranceTracker(
            initialBaseOffsetMs: Long = 0L,
        ) {
            data class CommittedUtterance(
                val speakerId: String,
                val startOffsetMs: Long,
                val endOffsetMs: Long,
                val text: String,
            )

            data class TrackerUpdate(
                val committed: List<CommittedUtterance>,
                val partialText: String?,
            )

            private val cloudSpeakerLabelMap = mutableMapOf<String, String>()
            private val committedEndMs = HashSet<Long>()
            private val committedNoTimeIndices = HashSet<Int>()
            private var hasCommittedAny = false
            private var lastCommittedWholeText = ""
            var wsBaseOffsetMs: Long = initialBaseOffsetMs
                private set

            fun resetForNewConnection(baseOffsetMs: Long) {
                wsBaseOffsetMs = baseOffsetMs.coerceAtLeast(0L)
                committedEndMs.clear()
                committedNoTimeIndices.clear()
                hasCommittedAny = false
                lastCommittedWholeText = ""
            }

            fun mapSpeakerLabel(rawSpeaker: String): String {
                val trimmed = rawSpeaker.trim()
                if (trimmed.isEmpty()) return "发言人 A"
                return cloudSpeakerLabelMap.getOrPut(trimmed) {
                    val idx = cloudSpeakerLabelMap.size
                    if (idx < 26) "发言人 ${('A' + idx)}" else "发言人 ${idx + 1}"
                }
            }

            fun onResponse(
                event: DoubaoSaucWebSocketClient.SaucServerEvent.Response,
                nowOffsetMs: Long,
            ): TrackerUpdate {
                val committed = mutableListOf<CommittedUtterance>()
                if (event.utterances.isNotEmpty()) {
                    event.utterances.forEachIndexed { idx, utt ->
                        val isDef = utt.definite || event.isFinalPacket
                        val text = utt.text.trim()
                        if (isDef && text.isNotEmpty()) {
                            val fresh = if (utt.endMs > 0L) {
                                committedEndMs.add(utt.endMs)
                            } else {
                                committedNoTimeIndices.add(idx)
                            }
                            if (fresh) {
                                hasCommittedAny = true
                                val startOff = (wsBaseOffsetMs + utt.startMs).coerceAtLeast(0L)
                                val endOff = (wsBaseOffsetMs + maxOf(utt.endMs, utt.startMs)).coerceAtLeast(startOff)
                                committed.add(
                                    CommittedUtterance(
                                        speakerId = mapSpeakerLabel(utt.speaker),
                                        startOffsetMs = startOff,
                                        endOffsetMs = endOff,
                                        text = text,
                                    ),
                                )
                            }
                        }
                    }
                    val partial = if (event.isFinalPacket) {
                        ""
                    } else {
                        event.utterances
                            .filter { !it.definite }
                            .joinToString("") { it.text }
                            .trim()
                    }
                    return TrackerUpdate(committed = committed, partialText = partial)
                }

                val cleanText = event.text.trim()
                return if (event.isFinalPacket) {
                    if (!hasCommittedAny && cleanText.isNotEmpty() && cleanText != lastCommittedWholeText) {
                        hasCommittedAny = true
                        lastCommittedWholeText = cleanText
                        val startOff = wsBaseOffsetMs.coerceAtLeast(0L)
                        committed.add(
                            CommittedUtterance(
                                speakerId = "发言人 A",
                                startOffsetMs = startOff,
                                endOffsetMs = nowOffsetMs.coerceAtLeast(startOff),
                                text = cleanText,
                            ),
                        )
                    }
                    TrackerUpdate(committed = committed, partialText = "")
                } else {
                    TrackerUpdate(
                        committed = committed,
                        partialText = if (cleanText.isNotEmpty()) cleanText else null,
                    )
                }
            }
        }

        internal fun capPartialPreviewPcm(
            pcmBytes: ByteArray,
            maxBytes: Int = OFFLINE_PARTIAL_SNAPSHOT_MAX_BYTES,
        ): ByteArray {
            if (pcmBytes.size <= maxBytes) return pcmBytes
            val start = (pcmBytes.size - maxBytes) and 1.inv()
            return pcmBytes.copyOfRange(start, pcmBytes.size)
        }

        internal class MeetingStreamingCaptionBridge(
            private val provider: StreamingAsrProvider?,
            private val stableText: StableText,
            private val stableLock: Any = Any(),
            private val onPreviewUpdate: (String) -> Unit,
        ) {
            private var session: StreamingAsrSession? = null
            private var lastRaw: String = ""
            private var lastEmitted: String = ""

            val hasActiveSession: Boolean
                get() = session != null

            fun onUtteranceStart(preRollBytes: ByteArray = ByteArray(0)): Boolean {
                discard()
                val activeProvider = provider ?: return false
                if (!activeProvider.isAvailable) return false
                val created = runCatching { activeProvider.createSession() }.getOrNull() ?: return false
                session = created
                if (preRollBytes.isNotEmpty()) {
                    onFrame(preRollBytes, 0, preRollBytes.size)
                }
                return true
            }

            fun onFrame(pcmBytes: ByteArray, offset: Int = 0, length: Int = pcmBytes.size - offset): String? {
                val active = session ?: return null
                if (length <= 0) return null
                val raw = runCatching { active.acceptPcm16Le(pcmBytes, offset, length) }.getOrNull()?.trim().orEmpty()
                if (raw.isEmpty()) return null
                lastRaw = raw
                // Always feed raw (including repeated readings) into StableText so its two-reading
                // consensus can confirm and reveal newly spoken trailing characters immediately.
                val stable = synchronized(stableLock) {
                    stableText.update(raw).ifEmpty { raw }
                }
                if (stable.isNotEmpty() && stable != lastEmitted) {
                    lastEmitted = stable
                    onPreviewUpdate(stable)
                    return stable
                }
                return null
            }

            fun finishAndClose(): String {
                val active = session
                session = null
                val text = if (active != null) {
                    try {
                        runCatching { active.finish() }.getOrDefault("").trim().ifEmpty { lastRaw }
                    } finally {
                        runCatching { active.close() }
                    }
                } else {
                    lastRaw
                }
                lastRaw = ""
                lastEmitted = ""
                return text
            }

            fun discard() {
                val active = session
                session = null
                lastRaw = ""
                lastEmitted = ""
                if (active != null) {
                    runCatching { active.close() }
                }
            }
        }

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
