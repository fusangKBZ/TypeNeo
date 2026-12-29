package com.typeneo.ai

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import java.io.File

/**
 * Optional compressor converting raw PCM 16-bit LE audio into a compact container for upload.
 */
interface AudioUploadCompressor {
    fun compressPcmToM4aOrNull(pcmBytes: ByteArray, sampleRateHz: Int = 16_000): ByteArray?
}

/**
 * Hardware-backed AAC-LC M4A compressor using Android `MediaCodec` + `MediaMuxer`.
 *
 * Always fails soft by returning `null` when clips are tiny (`< 24_000` bytes), when output is
 * empty or larger than WAV, or when platform codecs are unavailable (e.g. JVM unit tests).
 */
object AndroidAacAudioCompressor : AudioUploadCompressor {
    const val MIN_PCM_BYTES_TO_COMPRESS = 24_000 // ~0.75s @ 16kHz 16-bit mono
    private const val AAC_MIME = "audio/mp4a-latm"
    private const val BIT_RATE_BPS = 32_000
    private const val CHANNEL_COUNT = 1
    private const val DEQUEUE_TIMEOUT_US = 10_000L
    private const val MAX_EMPTY_EOS_LOOPS = 64
    private const val MAX_STALL_LOOPS = 128
    private const val WAV_HEADER_SIZE = 44

    @Volatile
    var tempDirProvider: () -> File = {
        File(System.getProperty("java.io.tmpdir") ?: ".")
    }

    override fun compressPcmToM4aOrNull(pcmBytes: ByteArray, sampleRateHz: Int): ByteArray? {
        if (pcmBytes.size < MIN_PCM_BYTES_TO_COMPRESS || sampleRateHz <= 0) return null

        val alignedSize = pcmBytes.size and 1.inv()
        if (alignedSize <= 0) return null

        var tempFile: File? = null
        var codec: MediaCodec? = null
        var muxer: MediaMuxer? = null
        var muxerStarted = false

        return try {
            val format = MediaFormat.createAudioFormat(AAC_MIME, sampleRateHz, CHANNEL_COUNT).apply {
                setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
                setInteger(MediaFormat.KEY_BIT_RATE, BIT_RATE_BPS)
                setInteger(MediaFormat.KEY_MAX_INPUT_SIZE, 16_384)
            }

            codec = MediaCodec.createEncoderByType(AAC_MIME)
            codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()

            val baseDir = tempDirProvider().apply { mkdirs() }
            tempFile = File.createTempFile("typeneo_asr_", ".m4a", baseDir)
            muxer = MediaMuxer(tempFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            val bufferInfo = MediaCodec.BufferInfo()
            var trackIndex = -1
            var inputOffset = 0
            var inputEosQueued = false
            var outputEosReached = false
            var wroteAnySample = false
            var lastPtsUs = 0L
            var emptyEosLoops = 0
            var stallLoops = 0
            val bytesPerSecond = sampleRateHz.toLong() * 2L

            while (!outputEosReached) {
                var madeProgress = false
                if (!inputEosQueued) {
                    val inputIndex = codec.dequeueInputBuffer(DEQUEUE_TIMEOUT_US)
                    if (inputIndex >= 0) {
                        madeProgress = true
                        val inputBuf = codec.getInputBuffer(inputIndex)
                        if (inputBuf == null) {
                            codec.queueInputBuffer(inputIndex, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputEosQueued = true
                        } else {
                            inputBuf.clear()
                            val remaining = alignedSize - inputOffset
                            if (remaining <= 0) {
                                val ptsUs = (inputOffset.toLong() * 1_000_000L) / bytesPerSecond
                                codec.queueInputBuffer(inputIndex, 0, 0, ptsUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                inputEosQueued = true
                            } else {
                                val toCopy = minOf(remaining, inputBuf.remaining()) and 1.inv()
                                val ptsUs = (inputOffset.toLong() * 1_000_000L) / bytesPerSecond
                                if (toCopy > 0) {
                                    inputBuf.put(pcmBytes, inputOffset, toCopy)
                                    inputOffset += toCopy
                                    codec.queueInputBuffer(inputIndex, 0, toCopy, ptsUs, 0)
                                } else {
                                    codec.queueInputBuffer(inputIndex, 0, 0, ptsUs, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                    inputEosQueued = true
                                }
                            }
                        }
                    }
                }

                val outIndex = codec.dequeueOutputBuffer(bufferInfo, DEQUEUE_TIMEOUT_US)
                when {
                    outIndex == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                        if (inputEosQueued) {
                            emptyEosLoops++
                            if (emptyEosLoops > MAX_EMPTY_EOS_LOOPS) break
                        } else if (!madeProgress) {
                            stallLoops++
                            if (stallLoops > MAX_STALL_LOOPS) break
                        }
                    }
                    outIndex == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                        madeProgress = true
                        stallLoops = 0
                        if (!muxerStarted) {
                            trackIndex = muxer.addTrack(codec.outputFormat)
                            muxer.start()
                            muxerStarted = true
                        }
                    }
                    outIndex >= 0 -> {
                        madeProgress = true
                        emptyEosLoops = 0
                        stallLoops = 0
                        val outBuf = codec.getOutputBuffer(outIndex)
                        val isCodecConfig = (bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0
                        if (outBuf != null && bufferInfo.size > 0 && !isCodecConfig) {
                            if (!muxerStarted) {
                                trackIndex = muxer.addTrack(codec.outputFormat)
                                muxer.start()
                                muxerStarted = true
                            }
                            if (bufferInfo.presentationTimeUs < lastPtsUs) {
                                bufferInfo.presentationTimeUs = lastPtsUs
                            } else {
                                lastPtsUs = bufferInfo.presentationTimeUs
                            }
                            outBuf.position(bufferInfo.offset)
                            outBuf.limit(bufferInfo.offset + bufferInfo.size)
                            muxer.writeSampleData(trackIndex, outBuf, bufferInfo)
                            wroteAnySample = true
                        }
                        if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                            outputEosReached = true
                        }
                        codec.releaseOutputBuffer(outIndex, false)
                    }
                }
                if (madeProgress) {
                    stallLoops = 0
                }
            }

            codec.stop()
            codec.release()
            codec = null

            if (!outputEosReached || !muxerStarted || !wroteAnySample) return null
            muxer.stop()
            muxer.release()
            muxer = null

            val bytes = tempFile.readBytes()
            val wavSize = WAV_HEADER_SIZE + alignedSize
            if (bytes.isEmpty() || bytes.size >= wavSize) return null
            bytes
        } catch (_: Throwable) {
            null
        } finally {
            runCatching { codec?.stop() }
            runCatching { codec?.release() }
            if (muxerStarted) {
                runCatching { muxer?.stop() }
            }
            runCatching { muxer?.release() }
            runCatching { tempFile?.delete() }
        }
    }
}
