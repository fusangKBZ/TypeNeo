package com.typeneo.ime.meeting

import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractor
import com.k2fsa.sherpa.onnx.SpeakerEmbeddingExtractorConfig
import com.typeneo.worker.ModelPackRegistry
import com.typeneo.worker.OfflineModelCatalog
import com.typeneo.worker.SherpaSenseVoiceAsrBackend
import kotlin.math.sqrt

/**
 * Provider interface for extracting L2-normalized neural speaker embeddings from 16kHz mono PCM16.
 */
interface SpeakerEmbeddingProvider {
    val isAvailable: Boolean
    fun extractEmbedding(pcm16Bytes: ByteArray, sampleRateHz: Int = 16_000): FloatArray?
    fun release()
}

/**
 * On-device neural speaker embedding backend powered by `sherpa-onnx` v2.0.4
 * running the optional downloadable 3D-Speaker CAM++ (`3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx`)
 * model entirely from local filesystem paths.
 *
 * Thread safety: extractor initialization, inference, path-change invalidation, and release
 * are guarded by [lock].
 */
class SherpaSpeakerEmbeddingBackend(
    private val modelPackRegistry: ModelPackRegistry,
    private val numThreads: Int = 2,
) : SpeakerEmbeddingProvider {

    private val lock = Any()
    private val spec = OfflineModelCatalog.speakerEmbeddingSpec()

    @Volatile private var extractor: SpeakerEmbeddingExtractor? = null
    @Volatile private var loadedModelPath: String? = null
    @Volatile private var nativeUnavailable: Boolean = false

    override val isAvailable: Boolean
        get() = !nativeUnavailable && modelPackRegistry.getReadyPackFile(spec) != null

    override fun extractEmbedding(pcm16Bytes: ByteArray, sampleRateHz: Int): FloatArray? {
        if (nativeUnavailable || pcm16Bytes.size < MIN_AUDIO_BYTES) return null
        val samples = SherpaSenseVoiceAsrBackend.pcm16LeToFloatArray(pcm16Bytes)
        if (samples.isEmpty()) return null

        return synchronized(lock) {
            if (nativeUnavailable) return@synchronized null
            val readyFile = modelPackRegistry.getReadyPackFile(spec)
            if (readyFile == null || !readyFile.isFile) {
                releaseLocked()
                return@synchronized null
            }

            if (extractor != null && loadedModelPath != readyFile.absolutePath) {
                releaseLocked()
            }

            val ext = extractor ?: try {
                val config = SpeakerEmbeddingExtractorConfig(
                    model = readyFile.absolutePath,
                    numThreads = numThreads,
                    debug = false,
                    provider = "cpu",
                )
                SpeakerEmbeddingExtractor(
                    assetManager = null,
                    config = config,
                ).also {
                    extractor = it
                    loadedModelPath = readyFile.absolutePath
                }
            } catch (_: UnsatisfiedLinkError) {
                nativeUnavailable = true
                return@synchronized null
            } catch (_: NoClassDefFoundError) {
                nativeUnavailable = true
                return@synchronized null
            } catch (_: Throwable) {
                return@synchronized null
            }

            val stream = try {
                ext.createStream()
            } catch (_: Throwable) {
                return@synchronized null
            }
            try {
                stream.acceptWaveform(samples, sampleRateHz)
                stream.inputFinished()
                if (!ext.isReady(stream)) return@synchronized null
                val raw = ext.compute(stream)
                if (raw.isEmpty()) return@synchronized null
                l2Normalize(raw)
            } catch (_: UnsatisfiedLinkError) {
                nativeUnavailable = true
                releaseLocked()
                null
            } catch (_: NoClassDefFoundError) {
                nativeUnavailable = true
                releaseLocked()
                null
            } catch (_: Throwable) {
                null
            } finally {
                runCatching { stream.release() }
            }
        }
    }

    override fun release() {
        synchronized(lock) {
            releaseLocked()
        }
    }

    private fun releaseLocked() {
        val current = extractor
        extractor = null
        loadedModelPath = null
        runCatching { current?.release() }
    }

    companion object {
        const val MIN_AUDIO_BYTES = 12_800 // 0.4s at 16 kHz mono PCM16

        internal fun l2Normalize(vec: FloatArray): FloatArray? {
            var sumSq = 0.0
            for (v in vec) {
                val d = v.toDouble()
                sumSq += d * d
            }
            val norm = sqrt(sumSq)
            if (norm <= 1e-9 || norm.isNaN() || norm.isInfinite()) return null
            val out = FloatArray(vec.size)
            val inv = (1.0 / norm).toFloat()
            for (i in vec.indices) {
                out[i] = vec[i] * inv
            }
            return out
        }
    }
}
