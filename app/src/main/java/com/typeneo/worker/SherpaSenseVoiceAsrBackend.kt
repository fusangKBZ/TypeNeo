package com.typeneo.worker

import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineSenseVoiceModelConfig
import com.typeneo.ime.meeting.StableText
import com.typeneo.ime.voice.PcmAudioPreProcessor
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executor
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Single-flight rolling preview coordinator for non-streaming offline ASR models (Plan B).
 *
 * Accumulates PCM16 LE chunks per `(voiceTxnId, captureId)` session, triggers a preview decode
 * at most every [intervalMs] once speech reaches [minSpeechMs], caps each preview snapshot to the
 * latest [maxPreviewWindowBytes] (default 12s) for low latency, stabilizes output via [StableText],
 * and cleans up cleanly on finalize/cancel/release.
 */
class RollingPreviewCoordinator(
    private val decodeFn: (ByteArray) -> String,
    private val previewExecutor: Executor,
    private val clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
    private val minSpeechMs: Long = DEFAULT_MIN_SPEECH_MS,
    private val intervalMs: Long = DEFAULT_INTERVAL_MS,
    private val maxPreviewWindowBytes: Int = DEFAULT_MAX_WINDOW_BYTES,
    private val sampleRateHz: Int = SherpaSenseVoiceAsrBackend.SAMPLE_RATE_HZ,
) {
    private class PreviewSession(maxWindowBytes: Int) {
        val lock = Any()
        val windowCapacity = maxWindowBytes.coerceAtLeast(2) and 1.inv()
        var windowBuffer = ByteArray(0)
        var totalBytesReceived: Long = 0L
        val stableText = StableText()
        val inFlight = AtomicBoolean(false)
        val cancelled = AtomicBoolean(false)
        var hasTriggered: Boolean = false
        var lastTriggerMs: Long = 0L
        @Volatile var latestStablePreview: String = ""
        @Volatile var lastEmittedPreview: String = ""

        fun append(chunk: ByteArray, length: Int) {
            totalBytesReceived += length
            if (length >= windowCapacity) {
                val start = (length - windowCapacity) and 1.inv()
                windowBuffer = chunk.copyOfRange(start, length)
                return
            }
            val keepFromOld = (windowCapacity - length).coerceAtMost(windowBuffer.size)
            val oldStart = windowBuffer.size - keepFromOld
            val next = ByteArray(keepFromOld + length)
            if (keepFromOld > 0) {
                System.arraycopy(windowBuffer, oldStart, next, 0, keepFromOld)
            }
            System.arraycopy(chunk, 0, next, keepFromOld, length)
            windowBuffer = next
        }

        fun snapshotAligned(): ByteArray {
            val oddSkip = windowBuffer.size and 1
            return if (oddSkip == 0) {
                windowBuffer.copyOf()
            } else {
                windowBuffer.copyOfRange(oddSkip, windowBuffer.size)
            }
        }

        fun clearBuffer() {
            windowBuffer = ByteArray(0)
            totalBytesReceived = 0L
        }
    }

    private val sessions = ConcurrentHashMap<String, PreviewSession>()

    fun onAudioChunk(
        voiceTxnId: Long,
        captureId: Long,
        chunk: ByteArray,
        length: Int,
    ): String? {
        if (length <= 0 || chunk.isEmpty()) return null
        val safeLen = length.coerceAtMost(chunk.size)
        val key = sessionKey(voiceTxnId, captureId)
        val session = sessions.computeIfAbsent(key) { PreviewSession(maxPreviewWindowBytes) }
        if (session.cancelled.get()) return null

        val snapshot: ByteArray? = synchronized(session.lock) {
            if (session.cancelled.get()) return@synchronized null
            session.append(chunk, safeLen)
            val bytesPerMs = (sampleRateHz * 2) / 1000
            val speechMs = if (bytesPerMs > 0) session.totalBytesReceived / bytesPerMs.toLong() else 0L
            val nowMs = clockMs()
            val intervalOk = !session.hasTriggered || (nowMs - session.lastTriggerMs) >= intervalMs
            if (speechMs >= minSpeechMs &&
                intervalOk &&
                session.inFlight.compareAndSet(false, true)
            ) {
                session.hasTriggered = true
                session.lastTriggerMs = nowMs
                session.snapshotAligned()
            } else {
                null
            }
        }

        if (snapshot != null) {
            try {
                previewExecutor.execute {
                    try {
                        if (session.cancelled.get()) return@execute
                        val rawText = runCatching { decodeFn(snapshot) }.getOrDefault("").trim()
                        if (rawText.isNotEmpty() && !session.cancelled.get()) {
                            synchronized(session.lock) {
                                if (!session.cancelled.get()) {
                                    val stable = session.stableText.update(rawText).ifEmpty { rawText }
                                    session.latestStablePreview = stable
                                }
                            }
                        }
                    } finally {
                        session.inFlight.set(false)
                    }
                }
            } catch (_: Throwable) {
                session.inFlight.set(false)
            }
        }

        val latest = session.latestStablePreview
        return if (latest.isNotEmpty() && latest != session.lastEmittedPreview && !session.cancelled.get()) {
            session.lastEmittedPreview = latest
            latest
        } else {
            null
        }
    }

    fun isSessionActive(voiceTxnId: Long, captureId: Long): Boolean {
        val session = sessions[sessionKey(voiceTxnId, captureId)] ?: return false
        return !session.cancelled.get()
    }

    fun clearSession(voiceTxnId: Long, captureId: Long) {
        val removed = sessions.remove(sessionKey(voiceTxnId, captureId)) ?: return
        removed.cancelled.set(true)
        synchronized(removed.lock) {
            removed.clearBuffer()
            removed.stableText.reset()
            removed.latestStablePreview = ""
            removed.lastEmittedPreview = ""
        }
    }

    fun clearAll() {
        val all = sessions.values.toList()
        sessions.clear()
        for (session in all) {
            session.cancelled.set(true)
            synchronized(session.lock) {
                session.clearBuffer()
                session.stableText.reset()
                session.latestStablePreview = ""
                session.lastEmittedPreview = ""
            }
        }
    }

    internal fun activeSessionCount(): Int = sessions.size

    private fun sessionKey(voiceTxnId: Long, captureId: Long): String = "$voiceTxnId:$captureId"

    companion object {
        const val DEFAULT_MIN_SPEECH_MS = 450L
        const val DEFAULT_INTERVAL_MS = 600L
        const val DEFAULT_MAX_WINDOW_BYTES = 12 * SherpaSenseVoiceAsrBackend.SAMPLE_RATE_HZ * 2
    }
}

/**
 * On-device offline ASR backend powered by `sherpa-onnx` v2.0.4 (static-linked ONNX Runtime)
 * running SenseVoice-Small INT8 entirely from local filesystem paths.
 *
 * Includes Plan B single-flight 600 ms rolling preview when no streaming Zipformer pack is installed.
 * Thread safety: recognizer initialization, decode, and release are guarded by [lock].
 */
class SherpaSenseVoiceAsrBackend(
    val modelsDir: File,
    val modelFile: File,
    val tokensFile: File,
    private val numThreads: Int = DEFAULT_NUM_THREADS,
) : WorkerAsrBackend {

    private val lock = Any()
    private val previewExecutor: ExecutorService = Executors.newSingleThreadExecutor { r ->
        Thread(r, "typeneo-sv-rolling-preview").apply { isDaemon = true }
    }
    private val rollingPreview = RollingPreviewCoordinator(
        decodeFn = { snapshot -> decodeBytes(snapshot) },
        previewExecutor = previewExecutor,
    )
    @Volatile private var recognizer: OfflineRecognizer? = null
    @Volatile private var nativeUnavailable: Boolean = false

    override val isReady: Boolean
        get() = modelFile.isFile && tokensFile.isFile && !nativeUnavailable

    override fun onAudioChunk(
        voiceTxnId: Long,
        captureId: Long,
        chunk: ByteArray,
        length: Int,
        hotwords: List<String>,
    ): String? {
        if (!isReady || length <= 0) return null
        return rollingPreview.onAudioChunk(voiceTxnId, captureId, chunk, length)
    }

    override fun finalizeSession(
        voiceTxnId: Long,
        captureId: Long,
        pcmBytes: ByteArray,
        hotwords: List<String>,
        droppedFramesAck: Long,
    ): String {
        rollingPreview.clearSession(voiceTxnId, captureId)
        return decodeBytes(pcmBytes)
    }

    override fun cancelSession(voiceTxnId: Long, captureId: Long) {
        rollingPreview.clearSession(voiceTxnId, captureId)
    }

    private fun decodeBytes(pcmBytes: ByteArray): String {
        if (pcmBytes.size < MIN_AUDIO_BYTES) return ""
        val effectivePcm = PcmAudioPreProcessor.normalizePcm16Le(pcmBytes, SAMPLE_RATE_HZ, whisperMode = false)
        val samples = pcm16LeToFloatArray(effectivePcm)
        if (samples.isEmpty()) return ""

        return synchronized(lock) {
            val rec = getOrCreateRecognizerLocked()
            val stream = rec.createStream()
            try {
                stream.acceptWaveform(samples, SAMPLE_RATE_HZ)
                rec.decode(stream)
                rec.getResult(stream).text.trim()
            } finally {
                stream.release()
            }
        }
    }

    override fun release() {
        rollingPreview.clearAll()
        val toRelease = synchronized(lock) {
            val current = recognizer
            recognizer = null
            current
        }
        toRelease?.release()
    }

    private fun getOrCreateRecognizerLocked(): OfflineRecognizer {
        if (nativeUnavailable) {
            throw IllegalStateException("SHERPA_NATIVE_UNAVAILABLE")
        }
        recognizer?.let { return it }
        if (!modelFile.isFile || !tokensFile.isFile) {
            throw IllegalStateException("MODEL_PACK_FILES_MISSING: ${modelFile.absolutePath}")
        }
        val config = OfflineRecognizerConfig(
            featConfig = FeatureConfig(
                sampleRate = SAMPLE_RATE_HZ,
                featureDim = FEATURE_DIM,
            ),
            modelConfig = OfflineModelConfig(
                senseVoice = OfflineSenseVoiceModelConfig(
                    model = modelFile.absolutePath,
                    language = "auto",
                    useInverseTextNormalization = true,
                ),
                tokens = tokensFile.absolutePath,
                numThreads = numThreads,
                debug = false,
                provider = "cpu",
            ),
        )
        return try {
            OfflineRecognizer(
                assetManager = null,
                config = config,
            ).also { recognizer = it }
        } catch (e: UnsatisfiedLinkError) {
            nativeUnavailable = true
            throw IllegalStateException("SHERPA_NATIVE_UNAVAILABLE", e)
        } catch (e: NoClassDefFoundError) {
            nativeUnavailable = true
            throw IllegalStateException("SHERPA_NATIVE_UNAVAILABLE", e)
        }
    }

    companion object {
        const val SAMPLE_RATE_HZ = 16000
        const val FEATURE_DIM = 80
        val DEFAULT_NUM_THREADS: Int = (Runtime.getRuntime().availableProcessors() / 2).coerceIn(2, 4)
        const val MIN_AUDIO_BYTES = 320 // < 10 ms at 16kHz 16-bit mono PCM

        /**
         * Converts signed 16-bit little-endian PCM bytes into normalized [-1.0f, 1.0f] float samples.
         * Any trailing odd byte is safely ignored.
         */
        fun pcm16LeToFloatArray(pcmBytes: ByteArray): FloatArray {
            val sampleCount = pcmBytes.size / 2
            val out = FloatArray(sampleCount)
            for (i in 0 until sampleCount) {
                val lo = pcmBytes[i * 2].toInt() and 0xFF
                val hi = pcmBytes[i * 2 + 1].toInt()
                val sample = ((hi shl 8) or lo).toShort().toInt()
                out[i] = sample / 32768.0f
            }
            return out
        }
    }
}
