package com.typeneo.worker

import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OnlineModelConfig
import com.k2fsa.sherpa.onnx.OnlineRecognizer
import com.k2fsa.sherpa.onnx.OnlineRecognizerConfig
import com.k2fsa.sherpa.onnx.OnlineTransducerModelConfig
import java.io.File
import java.util.Collections
import java.util.IdentityHashMap
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Stateful streaming ASR recognition session accepting 16 kHz mono PCM16 LE chunks.
 */
interface StreamingAsrSession : AutoCloseable {
    fun acceptPcm16Le(
        pcmBytes: ByteArray,
        offset: Int = 0,
        length: Int = pcmBytes.size - offset,
    ): String

    fun finish(): String

    fun reset()

    override fun close()
}

/**
 * Provider for creating low-latency streaming ASR sessions backed by an optional downloadable pack.
 */
interface StreamingAsrProvider {
    val isAvailable: Boolean
    fun createSession(): StreamingAsrSession?
    fun release()
}

/**
 * On-device streaming ASR engine powered by `sherpa-onnx` v2.0.4 (`OnlineRecognizer`)
 * running the optional 24 MB Zipformer-14M INT8 transducer pack from local filesystem paths.
 *
 * Thread safety: recognizer initialization, decode, session creation, and release are guarded
 * by [lock]. Calling [release] closes any still-open native [OnlineStream] handles before releasing
 * the underlying [OnlineRecognizer], preventing native use-after-free.
 */
class SherpaStreamingAsrEngine(
    private val modelPackRegistry: ModelPackRegistry,
    private val numThreads: Int = DEFAULT_NUM_THREADS,
) : StreamingAsrProvider {

    private data class PackFiles(
        val encoder: File,
        val decoder: File,
        val joiner: File,
        val tokens: File,
    )

    private val lock = Any()
    private val spec = OfflineModelCatalog.streamingZipformerZh14mSpec()
    private val openSessions: MutableSet<SherpaStreamingSession> =
        Collections.newSetFromMap(IdentityHashMap())

    @Volatile private var recognizer: OnlineRecognizer? = null
    @Volatile private var loadedEncoderPath: String? = null
    @Volatile private var nativeUnavailable: Boolean = false

    override val isAvailable: Boolean
        get() = !nativeUnavailable && resolveReadyPackFiles() != null

    override fun createSession(): StreamingAsrSession? {
        if (nativeUnavailable) return null
        return synchronized(lock) {
            if (nativeUnavailable) return@synchronized null
            val files = resolveReadyPackFiles() ?: run {
                releaseLocked()
                return@synchronized null
            }
            if (recognizer != null && loadedEncoderPath != files.encoder.absolutePath) {
                releaseLocked()
            }
            val rec = recognizer ?: try {
                val config = OnlineRecognizerConfig(
                    featConfig = FeatureConfig(
                        sampleRate = SAMPLE_RATE_HZ,
                        featureDim = FEATURE_DIM,
                    ),
                    modelConfig = OnlineModelConfig(
                        transducer = OnlineTransducerModelConfig(
                            encoder = files.encoder.absolutePath,
                            decoder = files.decoder.absolutePath,
                            joiner = files.joiner.absolutePath,
                        ),
                        tokens = files.tokens.absolutePath,
                        numThreads = numThreads,
                        debug = false,
                        provider = "cpu",
                    ),
                    enableEndpoint = false,
                    decodingMethod = "greedy_search",
                )
                OnlineRecognizer(
                    assetManager = null,
                    config = config,
                ).also {
                    recognizer = it
                    loadedEncoderPath = files.encoder.absolutePath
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
                rec.createStream("")
            } catch (_: UnsatisfiedLinkError) {
                nativeUnavailable = true
                releaseLocked()
                return@synchronized null
            } catch (_: NoClassDefFoundError) {
                nativeUnavailable = true
                releaseLocked()
                return@synchronized null
            } catch (_: Throwable) {
                return@synchronized null
            }

            SherpaStreamingSession(this, rec, stream).also { openSessions.add(it) }
        }
    }

    override fun release() {
        synchronized(lock) {
            releaseLocked()
        }
    }

    private fun releaseLocked() {
        val sessions = openSessions.toList()
        openSessions.clear()
        for (session in sessions) {
            session.releaseStreamLocked()
        }
        val current = recognizer
        recognizer = null
        loadedEncoderPath = null
        runCatching { current?.release() }
    }

    private fun resolveReadyPackFiles(): PackFiles? {
        val encoder = modelPackRegistry.getReadyPackFile(spec) ?: return null
        val modelsDir = modelPackRegistry.modelsDir
        val decoder = File(modelsDir, OfflineModelCatalog.STREAMING_DECODER_FILE)
        val joiner = File(modelsDir, OfflineModelCatalog.STREAMING_JOINER_FILE)
        val tokens = File(modelsDir, OfflineModelCatalog.STREAMING_TOKENS_FILE)
        if (!encoder.isFile || !decoder.isFile || !joiner.isFile || !tokens.isFile) {
            return null
        }
        return PackFiles(
            encoder = encoder,
            decoder = decoder,
            joiner = joiner,
            tokens = tokens,
        )
    }

    private class SherpaStreamingSession(
        private val engine: SherpaStreamingAsrEngine,
        private val ownerRecognizer: OnlineRecognizer,
        private val stream: com.k2fsa.sherpa.onnx.OnlineStream,
    ) : StreamingAsrSession {

        private val closed = AtomicBoolean(false)
        private val finished = AtomicBoolean(false)
        private val byteAligner = Pcm16LeByteAligner()
        @Volatile private var lastText: String = ""

        override fun acceptPcm16Le(pcmBytes: ByteArray, offset: Int, length: Int): String {
            if (closed.get() || finished.get() || length <= 0) return lastText

            return synchronized(engine.lock) {
                if (closed.get() || finished.get() || engine.recognizer !== ownerRecognizer) {
                    return@synchronized lastText
                }
                val samples = byteAligner.convert(pcmBytes, offset, length)
                if (samples.isEmpty()) return@synchronized lastText
                try {
                    stream.acceptWaveform(samples, SAMPLE_RATE_HZ)
                    while (ownerRecognizer.isReady(stream)) {
                        ownerRecognizer.decode(stream)
                    }
                    val text = ownerRecognizer.getResult(stream).text.trim()
                    lastText = text
                    text
                } catch (_: UnsatisfiedLinkError) {
                    engine.nativeUnavailable = true
                    engine.releaseLocked()
                    lastText
                } catch (_: NoClassDefFoundError) {
                    engine.nativeUnavailable = true
                    engine.releaseLocked()
                    lastText
                } catch (_: Throwable) {
                    lastText
                }
            }
        }

        override fun finish(): String {
            if (closed.get() || !finished.compareAndSet(false, true)) return lastText
            return synchronized(engine.lock) {
                if (closed.get() || engine.recognizer !== ownerRecognizer) {
                    return@synchronized lastText
                }
                byteAligner.reset()
                try {
                    stream.acceptWaveform(TRAILING_SILENCE_SAMPLES, SAMPLE_RATE_HZ)
                    stream.inputFinished()
                    while (ownerRecognizer.isReady(stream)) {
                        ownerRecognizer.decode(stream)
                    }
                    val text = ownerRecognizer.getResult(stream).text.trim()
                    lastText = text
                    text
                } catch (_: UnsatisfiedLinkError) {
                    engine.nativeUnavailable = true
                    engine.releaseLocked()
                    lastText
                } catch (_: NoClassDefFoundError) {
                    engine.nativeUnavailable = true
                    engine.releaseLocked()
                    lastText
                } catch (_: Throwable) {
                    lastText
                }
            }
        }

        override fun reset() {
            if (closed.get()) return
            synchronized(engine.lock) {
                if (closed.get() || engine.recognizer !== ownerRecognizer) return@synchronized
                try {
                    ownerRecognizer.reset(stream)
                    byteAligner.reset()
                    finished.set(false)
                    lastText = ""
                } catch (_: Throwable) {
                }
            }
        }

        override fun close() {
            synchronized(engine.lock) {
                engine.openSessions.remove(this)
                releaseStreamLocked()
            }
        }

        fun releaseStreamLocked() {
            if (!closed.compareAndSet(false, true)) return
            finished.set(true)
            byteAligner.reset()
            runCatching { stream.release() }
        }
    }

    /**
     * Stateful PCM16 LE chunk aligner that carries a trailing odd byte across consecutive
     * pipe reads so sample endianness never shifts out of alignment.
     */
    internal class Pcm16LeByteAligner {
        private var hasCarryByte: Boolean = false
        private var carryByte: Byte = 0

        fun convert(
            pcmBytes: ByteArray,
            offset: Int = 0,
            length: Int = pcmBytes.size - offset,
        ): FloatArray {
            if (pcmBytes.isEmpty() || offset < 0 || offset >= pcmBytes.size || length <= 0) {
                return FloatArray(0)
            }
            val safeLen = length.coerceAtMost(pcmBytes.size - offset)
            val totalBytes = (if (hasCarryByte) 1 else 0) + safeLen
            val sampleCount = totalBytes / 2
            val hasNextCarry = (totalBytes and 1) == 1
            val out = FloatArray(sampleCount)

            var srcIdx = offset
            var outIdx = 0
            if (hasCarryByte && safeLen >= 1) {
                val lo = carryByte.toInt() and 0xFF
                val hi = pcmBytes[srcIdx].toInt()
                out[outIdx++] = ((hi shl 8) or lo).toShort().toInt() / 32768.0f
                srcIdx += 1
                hasCarryByte = false
            }

            while (outIdx < sampleCount) {
                val lo = pcmBytes[srcIdx].toInt() and 0xFF
                val hi = pcmBytes[srcIdx + 1].toInt()
                out[outIdx++] = ((hi shl 8) or lo).toShort().toInt() / 32768.0f
                srcIdx += 2
            }

            if (hasNextCarry) {
                carryByte = pcmBytes[offset + safeLen - 1]
                hasCarryByte = true
            } else {
                hasCarryByte = false
            }
            return out
        }

        fun reset() {
            hasCarryByte = false
            carryByte = 0
        }
    }

    companion object {
        const val SAMPLE_RATE_HZ = 16_000
        const val FEATURE_DIM = 80
        const val DEFAULT_NUM_THREADS = 2
        private const val TAIL_SILENCE_MS = 300
        private val TRAILING_SILENCE_SAMPLES = FloatArray(SAMPLE_RATE_HZ * TAIL_SILENCE_MS / 1000)

        /**
         * Converts a slice of signed 16-bit little-endian PCM bytes into normalized [-1.0f, 1.0f]
         * float samples. Bounds are clamped and any trailing odd byte is safely ignored.
         */
        fun pcm16LeToFloatArray(
            pcmBytes: ByteArray,
            offset: Int = 0,
            length: Int = pcmBytes.size - offset,
        ): FloatArray {
            if (pcmBytes.isEmpty() || offset < 0 || offset >= pcmBytes.size || length < 2) {
                return FloatArray(0)
            }
            val safeLen = length.coerceAtMost(pcmBytes.size - offset)
            val sampleCount = safeLen / 2
            val out = FloatArray(sampleCount)
            for (i in 0 until sampleCount) {
                val base = offset + i * 2
                val lo = pcmBytes[base].toInt() and 0xFF
                val hi = pcmBytes[base + 1].toInt()
                val sample = ((hi shl 8) or lo).toShort().toInt()
                out[i] = sample / 32768.0f
            }
            return out
        }
    }
}
