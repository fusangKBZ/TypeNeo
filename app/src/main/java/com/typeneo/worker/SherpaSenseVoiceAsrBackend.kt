package com.typeneo.worker

import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineSenseVoiceModelConfig
import com.typeneo.ime.voice.PcmAudioPreProcessor
import java.io.File

/**
 * On-device offline ASR backend powered by `sherpa-onnx` v2.0.4 (static-linked ONNX Runtime)
 * running SenseVoice-Small INT8 entirely from local filesystem paths.
 *
 * Thread safety: recognizer initialization, decode, and release are guarded by [lock].
 */
class SherpaSenseVoiceAsrBackend(
    val modelsDir: File,
    val modelFile: File,
    val tokensFile: File,
    private val numThreads: Int = DEFAULT_NUM_THREADS,
) : WorkerAsrBackend {

    private val lock = Any()
    @Volatile private var recognizer: OfflineRecognizer? = null
    @Volatile private var nativeUnavailable: Boolean = false

    override val isReady: Boolean
        get() = modelFile.isFile && tokensFile.isFile && !nativeUnavailable

    override fun finalizeSession(
        voiceTxnId: Long,
        captureId: Long,
        pcmBytes: ByteArray,
        hotwords: List<String>,
        droppedFramesAck: Long,
    ): String {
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
