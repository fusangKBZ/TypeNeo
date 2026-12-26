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
import android.widget.Toast
import androidx.core.content.ContextCompat
import com.typeneo.ai.AndroidAsrSessionTransport
import com.typeneo.ai.AndroidSystemSpeechRecognizer
import com.typeneo.ai.ByokGateway
import com.typeneo.ai.PrivacySanitizer
import com.typeneo.ai.SystemSpeechRecognizerCallback
import com.typeneo.contracts.AiActionTxn
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AiTextClientPort
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.ScopedRead
import com.typeneo.ime.host.PermissionProxyActivity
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
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.sqrt

/**
 * Coordinates continuous live microphone capture, silence-based VAD chunking,
 * speaker-diarized cloud ASR (`transcribeWavWithSpeakers`), acoustic speaker clustering
 * fallback, system-ASR continuous fallback, optional BYOK meeting summary, and `.md` export.
 */
class MeetingRecorderController(
    private val context: Context,
    private val byokGateway: ByokGateway,
    private val asrTransport: AndroidAsrSessionTransport,
    private val aiTextClient: AiTextClientPort,
    private val onRecordingStateChanged: (Boolean) -> Unit = {},
) {
    private val appCtx = context.applicationContext ?: context
    private val mainHandler = Handler(Looper.getMainLooper())
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val transcodeExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "typeneo-meeting-asr").apply { isDaemon = true }
    }
    private val clusterer = MeetingSpeakerClusterer(sampleRateHz = SAMPLE_RATE_HZ)
    private val clusterLock = Any()
    private val segmentIdGen = AtomicLong(1L)
    private val sessionGen = AtomicLong(1L)
    private val summaryGen = AtomicLong(0L)
    private val recordingFlag = AtomicBoolean(false)
    private val pausedFlag = AtomicBoolean(false)

    private val _state = MutableStateFlow(MeetingState())
    val state: StateFlow<MeetingState> = _state.asStateFlow()

    @Volatile
    private var captureThread: Thread? = null
    @Volatile
    private var sessionStartMs: Long = 0L
    @Volatile
    private var elapsedBeforePauseMs: Long = 0L
    @Volatile
    private var chunkStartOffsetMs: Long = 0L
    @Volatile
    private var systemRecognizer: AndroidSystemSpeechRecognizer? = null
    @Volatile
    private var activeCloudProviderId: String? = null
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

        if (recordingFlag.get() && pausedFlag.get()) {
            pausedFlag.set(false)
            sessionStartMs = System.currentTimeMillis()
            updateState { it.copy(isPaused = false, statusText = currentEngineStatusLabel()) }
            onRecordingStateChanged(true)
            if (activeCloudProviderId == null) {
                startSystemSpeechFallbackLoop(sessionGen.get())
            }
            return
        }
        if (recordingFlag.get()) return

        val mySessionGen = sessionGen.get()
        val startedAt = if (_state.value.startedAtMillis > 0L && _state.value.segments.isNotEmpty()) {
            _state.value.startedAtMillis
        } else {
            System.currentTimeMillis()
        }
        if (_state.value.segments.isEmpty()) {
            synchronized(clusterLock) { clusterer.reset() }
            elapsedBeforePauseMs = 0L
        }
        sessionStartMs = System.currentTimeMillis()
        recordingFlag.set(true)
        pausedFlag.set(false)
        MeetingForegroundService.start(appCtx)
        onRecordingStateChanged(true)

        val providerBinding = byokGateway.getBinding(AiScene.ONLINE_ASR)
        val cloudProviderId = (providerBinding as? RouteBinding.Provider)?.providerId
            ?.takeIf { id -> byokGateway.getProvider(id)?.asrModelId?.isNotBlank() == true }
        activeCloudProviderId = cloudProviderId

        updateState {
            it.copy(
                isRecording = true,
                isPaused = false,
                startedAtMillis = startedAt,
                errorMessage = null,
                statusText = currentEngineStatusLabel(),
            )
        }
        mainHandler.removeCallbacks(timerRunnable)
        mainHandler.postDelayed(timerRunnable, 500L)

        if (cloudProviderId != null) {
            startPcmVadCaptureLoop(cloudProviderId, mySessionGen)
        } else {
            startSystemSpeechFallbackLoop(mySessionGen)
        }
    }

    fun pause() {
        if (!recordingFlag.get() || pausedFlag.get()) return
        elapsedBeforePauseMs += (System.currentTimeMillis() - sessionStartMs)
        pausedFlag.set(true)
        mainHandler.post {
            runCatching { systemRecognizer?.cancel() }
            runCatching { systemRecognizer?.destroy() }
            systemRecognizer = null
        }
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
        mainHandler.removeCallbacks(timerRunnable)
        captureThread?.interrupt()
        captureThread = null
        mainHandler.post {
            runCatching { systemRecognizer?.cancel() }
            runCatching { systemRecognizer?.destroy() }
            systemRecognizer = null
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
        summaryGen.incrementAndGet()
        val prevTxn = activeSummaryTxnId
        if (prevTxn >= 0L) {
            activeSummaryTxnId = -1L
            runCatching { aiTextClient.cancelRequest(prevTxn) }
        }
        stop()
        synchronized(clusterLock) { clusterer.reset() }
        elapsedBeforePauseMs = 0L
        activeCloudProviderId = null
        _state.value = MeetingState()
    }

    fun buildMarkdown(): String {
        val st = _state.value
        return MeetingMarkdownExporter.formatMarkdown(
            startedAtMillis = st.startedAtMillis.takeIf { it > 0L } ?: System.currentTimeMillis(),
            durationMs = st.elapsedMs,
            speakerNames = st.speakerNames,
            segments = st.segments,
            summary = st.summaryMarkdown,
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

    private fun currentEngineStatusLabel(): String {
        val binding = byokGateway.getBinding(AiScene.ONLINE_ASR)
        return when (binding) {
            is RouteBinding.Provider -> {
                val p = byokGateway.getProvider(binding.providerId)
                if (p?.id == "doubao_asr" || p?.asrModelId?.contains("bigasr") == true) {
                    "监听中 · 豆包原生说话人分离"
                } else {
                    "监听中 · ${p?.name ?: binding.providerId}"
                }
            }
            RouteBinding.SystemNativeAsr -> "监听中 · 系统语音（建议配置豆包/硅基流动以提升多人准确率）"
            else -> "监听中 · 本地兜底"
        }
    }

    @SuppressLint("MissingPermission")
    private fun startPcmVadCaptureLoop(providerId: String, mySessionGen: Long) {
        val t = Thread({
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
                activeCloudProviderId = null
                updateState { it.copy(errorMessage = "麦克风初始化失败，已切换系统语音") }
                mainHandler.post { startSystemSpeechFallbackLoop(mySessionGen) }
                return@Thread
            }

            val readBuf = ByteArray(3200) // 100ms at 16kHz PCM16
            val chunkOut = ByteArrayOutputStream()
            var speaking = false
            var silenceMs = 0L
            var speechMs = 0L

            try {
                recorder.startRecording()
                while (recordingFlag.get() && sessionGen.get() == mySessionGen && !Thread.currentThread().isInterrupted) {
                    val read = recorder.read(readBuf, 0, readBuf.size)
                    if (pausedFlag.get()) {
                        if (speaking) {
                            chunkOut.reset()
                            speaking = false
                            silenceMs = 0L
                            speechMs = 0L
                        }
                        Thread.sleep(30L)
                        continue
                    }
                    if (read <= 0) {
                        Thread.sleep(30L)
                        continue
                    }
                    val rms = computeRms(readBuf, read)
                    val level = (rms / 0.14f).coerceIn(0f, 1f)
                    updateState { it.copy(audioLevel = level) }

                    val isVoice = rms >= VAD_RMS_THRESHOLD
                    val frameMs = (read / 2) * 1000L / SAMPLE_RATE_HZ
                    if (isVoice) {
                        if (!speaking) {
                            speaking = true
                            chunkStartOffsetMs = elapsedBeforePauseMs + (System.currentTimeMillis() - sessionStartMs)
                        }
                        chunkOut.write(readBuf, 0, read)
                        speechMs += frameMs
                        silenceMs = 0L
                    } else if (speaking) {
                        chunkOut.write(readBuf, 0, read)
                        silenceMs += frameMs
                        speechMs += frameMs
                    }

                    val shouldFlush = speaking && (silenceMs >= VAD_SILENCE_FLUSH_MS || speechMs >= VAD_MAX_CHUNK_MS)
                    if (shouldFlush) {
                        val pcm = chunkOut.toByteArray()
                        val startOff = chunkStartOffsetMs
                        val endOff = startOff + speechMs
                        chunkOut.reset()
                        speaking = false
                        silenceMs = 0L
                        speechMs = 0L
                        if (pcm.size >= MIN_UTTERANCE_BYTES) {
                            dispatchChunkToCloud(providerId, pcm, startOff, endOff, mySessionGen)
                        }
                    }
                }
                // Flush trailing speech on stop only if session has not been cleared
                if (speaking && sessionGen.get() == mySessionGen && chunkOut.size() >= MIN_UTTERANCE_BYTES) {
                    val pcm = chunkOut.toByteArray()
                    val startOff = chunkStartOffsetMs
                    val endOff = startOff + speechMs
                    dispatchChunkToCloud(providerId, pcm, startOff, endOff, mySessionGen)
                }
            } catch (_: InterruptedException) {
                // Clean exit
            } catch (e: Throwable) {
                if (sessionGen.get() == mySessionGen) {
                    updateState { it.copy(errorMessage = "录音异常：${e.message}") }
                }
            } finally {
                runCatching { recorder.stop() }
                runCatching { recorder.release() }
            }
        }, "typeneo-meeting-audio").apply { isDaemon = true }
        captureThread = t
        t.start()
    }

    private fun dispatchChunkToCloud(
        providerId: String,
        pcmBytes: ByteArray,
        startOffsetMs: Long,
        endOffsetMs: Long,
        mySessionGen: Long,
    ) {
        if (sessionGen.get() != mySessionGen) return
        val acousticSpeaker = synchronized(clusterLock) { clusterer.assignSpeaker(pcmBytes) }
        val wavBytes = AndroidAsrSessionTransport.buildWavBytes(pcmBytes)
        transcodeExecutor.execute {
            if (sessionGen.get() != mySessionGen) return@execute
            val res = asrTransport.transcribeWavWithSpeakers(
                wavBytes = wavBytes,
                providerId = providerId,
            )
            if (sessionGen.get() != mySessionGen) return@execute
            res.onSuccess { result ->
                if (result.segments.isNotEmpty()) {
                    result.segments.forEach { seg ->
                        val text = seg.text.trim()
                        if (text.isNotEmpty()) {
                            val speaker = seg.speaker.ifBlank { acousticSpeaker }
                            appendSegment(
                                speakerId = speaker,
                                startOffsetMs = startOffsetMs + seg.startMs,
                                endOffsetMs = startOffsetMs + seg.endMs.coerceAtLeast(seg.startMs + 400L),
                                text = text,
                            )
                        }
                    }
                } else {
                    val text = result.text.trim()
                    if (text.isNotEmpty()) {
                        appendSegment(
                            speakerId = acousticSpeaker,
                            startOffsetMs = startOffsetMs,
                            endOffsetMs = endOffsetMs,
                            text = text,
                        )
                    }
                }
            }.onFailure { err ->
                if (sessionGen.get() == mySessionGen) {
                    updateState { it.copy(errorMessage = "转写失败：${err.message}") }
                }
            }
        }
    }

    private fun startSystemSpeechFallbackLoop(mySessionGen: Long) {
        mainHandler.post {
            if (!recordingFlag.get() || pausedFlag.get() || sessionGen.get() != mySessionGen) return@post
            val rec = AndroidSystemSpeechRecognizer(appCtx)
            systemRecognizer = rec
            val segStart = elapsedBeforePauseMs + (System.currentTimeMillis() - sessionStartMs)
            rec.startListening(
                hotwords = emptyList(),
                callback = object : SystemSpeechRecognizerCallback {
                    override fun onPartial(text: String) {
                        if (sessionGen.get() != mySessionGen || pausedFlag.get()) return
                        updateState { it.copy(livePartialText = text) }
                    }

                    override fun onFinal(text: String) {
                        if (sessionGen.get() != mySessionGen) {
                            runCatching { rec.destroy() }
                            return
                        }
                        updateState { it.copy(livePartialText = "") }
                        val clean = text.trim()
                        if (clean.isNotEmpty()) {
                            val nowOff = elapsedBeforePauseMs + (System.currentTimeMillis() - sessionStartMs)
                            appendSegment("发言人 A", segStart, nowOff, clean)
                        }
                        runCatching { rec.destroy() }
                        if (recordingFlag.get() && !pausedFlag.get() && sessionGen.get() == mySessionGen) {
                            mainHandler.postDelayed({ startSystemSpeechFallbackLoop(mySessionGen) }, 200L)
                        }
                    }

                    override fun onError(errorCode: Int, message: String) {
                        if (sessionGen.get() != mySessionGen) {
                            runCatching { rec.destroy() }
                            return
                        }
                        updateState { it.copy(livePartialText = "") }
                        runCatching { rec.destroy() }
                        if (recordingFlag.get() && !pausedFlag.get() && sessionGen.get() == mySessionGen) {
                            mainHandler.postDelayed({ startSystemSpeechFallbackLoop(mySessionGen) }, 600L)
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
    ) {
        updateState { st ->
            val segs = st.segments.toMutableList()
            val last = segs.lastOrNull()
            // Merge immediately adjacent short chunks from the exact same speaker within 2s
            if (last != null && last.speakerId == speakerId && (startOffsetMs - last.endOffsetMs) in 0L..2000L && last.text.length < 180) {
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
                errorMessage = null,
            )
        }
    }

    private fun computeRms(buf: ByteArray, len: Int): Float {
        val samples = len / 2
        if (samples <= 0) return 0f
        var sumSq = 0.0
        for (i in 0 until samples) {
            val lo = buf[i * 2].toInt() and 0xFF
            val hi = buf[i * 2 + 1].toInt()
            val s = ((hi shl 8) or lo).toShort().toFloat() / 32768f
            sumSq += s * s
        }
        return sqrt(sumSq / samples).toFloat()
    }

    private fun updateState(transform: (MeetingState) -> MeetingState) {
        _state.update(transform)
    }

    fun destroy() {
        stop()
        scope.cancel()
        transcodeExecutor.shutdownNow()
    }

    companion object {
        const val SAMPLE_RATE_HZ = 16_000
        private const val VAD_RMS_THRESHOLD = 0.018f
        private const val VAD_SILENCE_FLUSH_MS = 900L
        private const val VAD_MAX_CHUNK_MS = 12_000L
        private const val MIN_UTTERANCE_BYTES = SAMPLE_RATE_HZ * 2 / 2 // 0.5s
    }
}
