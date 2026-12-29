package com.typeneo.ime.voice

import java.io.ByteArrayOutputStream
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Pure-Kotlin PCM 16-bit LE audio pre-processor for low-volume, far-field, and whisper speech.
 *
 * - Normalizes quiet recordings up toward [TARGET_PEAK] while leaving pure silence and
 *   already-loud speech untouched (zero-copy fast path).
 * - Trims leading/trailing 100ms when scanning peak on longer utterances so start/end tap clicks
 *   do not suppress gain.
 * - Uses soft-knee compression above [SOFT_KNEE_START] to prevent harsh digital clipping.
 */
object PcmAudioPreProcessor {
    const val DEFAULT_MIN_PEAK = 220
    const val WHISPER_MIN_PEAK = 80
    const val TARGET_PEAK = 18_500
    const val DEFAULT_MAX_GAIN = 6.0
    const val WHISPER_MAX_GAIN = 9.0
    const val LIVE_WHISPER_GAIN = 3.8
    const val SOFT_KNEE_START = 22_000.0
    const val SOFT_KNEE_SLOPE = 0.35

    private const val MIN_MEANINGFUL_GAIN = 1.05
    private const val MAX_PCM16_ABS = 32_767
    private const val EDGE_TRIM_MS = 100

    /**
     * Normalizes a signed 16-bit little-endian mono PCM buffer.
     *
     * Returns [pcmBytes] directly (zero-copy) when empty, pure silence (`refPeak < minPeak`),
     * already strong (`refPeak >= TARGET_PEAK`), or when computed gain is `<= 1.05`.
     */
    fun normalizePcm16Le(
        pcmBytes: ByteArray,
        sampleRateHz: Int = 16_000,
        whisperMode: Boolean = false,
    ): ByteArray {
        val sampleCount = pcmBytes.size / 2
        if (sampleCount <= 0) return pcmBytes

        val minPeak = if (whisperMode) WHISPER_MIN_PEAK else DEFAULT_MIN_PEAK
        val maxGain = if (whisperMode) WHISPER_MAX_GAIN else DEFAULT_MAX_GAIN

        val trimEdge = sampleRateHz > 0 && sampleCount > sampleRateHz / 2
        val edgeSamples = if (trimEdge) (sampleRateHz * EDGE_TRIM_MS) / 1000 else 0
        val interiorStart = edgeSamples.coerceAtMost(sampleCount)
        val interiorEnd = (sampleCount - edgeSamples).coerceAtLeast(interiorStart)

        var globalPeak = 0
        var interiorPeak = 0
        for (i in 0 until sampleCount) {
            val sample = readPcm16Sample(pcmBytes, i * 2)
            val magnitude = abs(sample)
            if (magnitude > globalPeak) globalPeak = magnitude
            if (i in interiorStart until interiorEnd && magnitude > interiorPeak) {
                interiorPeak = magnitude
            }
        }

        val refPeak = if (interiorPeak >= minPeak) interiorPeak else globalPeak
        if (refPeak < minPeak || refPeak >= TARGET_PEAK) return pcmBytes

        val gain = (TARGET_PEAK.toDouble() / refPeak.toDouble()).coerceIn(1.0, maxGain)
        if (gain <= MIN_MEANINGFUL_GAIN) return pcmBytes

        val out = ByteArray(pcmBytes.size)
        for (i in 0 until sampleCount) {
            val byteIdx = i * 2
            val sample = readPcm16Sample(pcmBytes, byteIdx)
            val scaled = applySoftKnee(sample * gain)
            writePcm16Sample(out, byteIdx, scaled)
        }
        if ((pcmBytes.size and 1) != 0) {
            out[pcmBytes.lastIndex] = pcmBytes[pcmBytes.lastIndex]
        }
        return out
    }

    /**
     * Real-time noise-gated soft-knee booster for live PCM16 LE frames.
     *
     * Frames whose peak is below [WHISPER_MIN_PEAK] are left untouched so idle mic hiss
     * is not amplified.
     */
    fun boostLivePcm16Le(
        pcmBytes: ByteArray,
        offset: Int = 0,
        length: Int = pcmBytes.size - offset,
    ): ByteArray {
        val safeOffset = offset.coerceIn(0, pcmBytes.size)
        val maxLen = (pcmBytes.size - safeOffset).coerceAtLeast(0)
        val alignedLen = (length.coerceIn(0, maxLen) and 1.inv())
        if (alignedLen <= 0) return ByteArray(0)

        val sampleCount = alignedLen / 2
        var peak = 0
        for (i in 0 until sampleCount) {
            val magnitude = abs(readPcm16Sample(pcmBytes, safeOffset + i * 2))
            if (magnitude > peak) peak = magnitude
        }

        if (peak < WHISPER_MIN_PEAK) {
            return if (safeOffset == 0 && alignedLen == pcmBytes.size) {
                pcmBytes
            } else {
                pcmBytes.copyOfRange(safeOffset, safeOffset + alignedLen)
            }
        }

        val out = ByteArray(alignedLen)
        for (i in 0 until sampleCount) {
            val srcIdx = safeOffset + i * 2
            val dstIdx = i * 2
            val sample = readPcm16Sample(pcmBytes, srcIdx)
            val boosted = applySoftKnee(sample * LIVE_WHISPER_GAIN)
            writePcm16Sample(out, dstIdx, boosted)
        }
        return out
    }

    /**
     * Computes RMS amplitude normalized to `[0f, 1f]` for signed 16-bit LE PCM bytes.
     */
    fun computeNormalizedRms(pcmBytes: ByteArray, length: Int = pcmBytes.size): Float {
        val safeLen = length.coerceIn(0, pcmBytes.size)
        val samples = safeLen / 2
        if (samples <= 0) return 0f
        var sumSq = 0.0
        for (i in 0 until samples) {
            val s = readPcm16Sample(pcmBytes, i * 2) / 32768.0
            sumSq += s * s
        }
        return sqrt(sumSq / samples).toFloat().coerceIn(0f, 1f)
    }

    private fun applySoftKnee(raw: Double): Int {
        val absRaw = abs(raw)
        val compressed = if (absRaw > SOFT_KNEE_START) {
            SOFT_KNEE_START + (absRaw - SOFT_KNEE_START) * SOFT_KNEE_SLOPE
        } else {
            absRaw
        }
        val signed = if (raw < 0.0) -compressed else compressed
        return signed.roundToInt().coerceIn(-MAX_PCM16_ABS, MAX_PCM16_ABS)
    }

    private fun readPcm16Sample(bytes: ByteArray, byteOffset: Int): Int {
        val lo = bytes[byteOffset].toInt() and 0xFF
        val hi = bytes[byteOffset + 1].toInt()
        return ((hi shl 8) or lo).toShort().toInt()
    }

    private fun writePcm16Sample(bytes: ByteArray, byteOffset: Int, value: Int) {
        val clamped = value.coerceIn(-MAX_PCM16_ABS, MAX_PCM16_ABS)
        bytes[byteOffset] = (clamped and 0xFF).toByte()
        bytes[byteOffset + 1] = ((clamped shr 8) and 0xFF).toByte()
    }
}

/**
 * Adaptive energy VAD with dynamic noise-floor tracking, onset hysteresis, and bounded pre-roll
 * ring buffer so the leading syllable of soft speech is preserved.
 */
class AdaptiveSpeechVad(
    private val sampleRateHz: Int = 16_000,
    private val preRollMs: Int = 160,
    private val whisperModeProvider: () -> Boolean = { false },
) {
    private val preRollMaxBytes: Int = (((sampleRateHz * 2L * preRollMs.coerceAtLeast(0)) / 1000L).toInt()) and 1.inv()
    private val preRoll = ByteArrayOutputStream(preRollMaxBytes.coerceAtLeast(0))

    private var noiseFloor: Float = INITIAL_NOISE_FLOOR
    private var onsetStreak: Int = 0
    private var inSpeech: Boolean = false

    val currentNoiseFloor: Float
        get() = noiseFloor

    val currentOnsetThreshold: Float
        get() {
            val floor = if (whisperModeProvider()) WHISPER_FLOOR_THRESHOLD else NORMAL_FLOOR_THRESHOLD
            return maxOf(floor, noiseFloor * NOISE_FLOOR_MULTIPLIER)
        }

    /**
     * Evaluates a single PCM16 LE frame and returns whether the frame represents active speech.
     *
     * When not yet in speech, frames below onset (and the first borderline frame of a 2-frame onset)
     * are buffered in the bounded pre-roll ring so [drainPreRoll] can restore them on onset.
     */
    fun processFrame(
        pcmBytes: ByteArray,
        offset: Int = 0,
        length: Int = pcmBytes.size - offset,
        rms: Float = if (offset == 0) {
            PcmAudioPreProcessor.computeNormalizedRms(pcmBytes, length)
        } else {
            computeSliceRms(pcmBytes, offset, length)
        },
    ): Boolean {
        val safeOffset = offset.coerceIn(0, pcmBytes.size)
        val maxLen = (pcmBytes.size - safeOffset).coerceAtLeast(0)
        val alignedLen = length.coerceIn(0, maxLen) and 1.inv()

        val onset = currentOnsetThreshold
        val continuation = onset * CONTINUATION_RATIO

        if (inSpeech) {
            if (rms >= continuation) {
                return true
            }
            updateNoiseFloor(rms)
            return false
        }

        // Not currently speaking: require either 1 strong frame or 2 consecutive frames >= onset.
        if (rms >= onset * STRONG_ONSET_MULTIPLIER) {
            inSpeech = true
            onsetStreak = 0
            return true
        }
        if (rms >= onset) {
            onsetStreak++
            if (onsetStreak >= ONSET_CONFIRM_FRAMES) {
                inSpeech = true
                onsetStreak = 0
                return true
            }
            // Buffer the first borderline frame so it is recovered via drainPreRoll().
            appendPreRoll(pcmBytes, safeOffset, alignedLen)
            return false
        }

        onsetStreak = 0
        updateNoiseFloor(rms)
        appendPreRoll(pcmBytes, safeOffset, alignedLen)
        return false
    }

    /**
     * Drains and returns the buffered pre-roll PCM bytes (~[preRollMs] ms) captured prior to onset.
     */
    fun drainPreRoll(): ByteArray {
        val bytes = preRoll.toByteArray()
        preRoll.reset()
        return bytes
    }

    /**
     * Clears pre-roll buffer, onset streak, and speaking state while keeping learned [noiseFloor].
     */
    fun reset() {
        preRoll.reset()
        onsetStreak = 0
        inSpeech = false
    }

    private fun updateNoiseFloor(rms: Float) {
        val clampedRms = rms.coerceIn(0f, 1f)
        noiseFloor = (noiseFloor * NOISE_SMOOTH_OLD + clampedRms * NOISE_SMOOTH_NEW)
            .coerceIn(MIN_NOISE_FLOOR, MAX_NOISE_FLOOR)
    }

    private fun appendPreRoll(src: ByteArray, offset: Int, alignedLen: Int) {
        if (preRollMaxBytes <= 0 || alignedLen <= 0) return
        if (alignedLen >= preRollMaxBytes) {
            preRoll.reset()
            preRoll.write(src, offset + (alignedLen - preRollMaxBytes), preRollMaxBytes)
            return
        }
        val combined = preRoll.size() + alignedLen
        if (combined <= preRollMaxBytes) {
            preRoll.write(src, offset, alignedLen)
            return
        }
        val existing = preRoll.toByteArray()
        val keepFromExisting = (preRollMaxBytes - alignedLen).coerceAtLeast(0) and 1.inv()
        val dropOffset = (existing.size - keepFromExisting).coerceAtLeast(0)
        preRoll.reset()
        if (keepFromExisting > 0) {
            preRoll.write(existing, dropOffset, keepFromExisting)
        }
        preRoll.write(src, offset, alignedLen)
    }

    private fun computeSliceRms(bytes: ByteArray, offset: Int, length: Int): Float {
        val safeOffset = offset.coerceIn(0, bytes.size)
        val maxLen = (bytes.size - safeOffset).coerceAtLeast(0)
        val samples = length.coerceIn(0, maxLen) / 2
        if (samples <= 0) return 0f
        var sumSq = 0.0
        for (i in 0 until samples) {
            val idx = safeOffset + i * 2
            val lo = bytes[idx].toInt() and 0xFF
            val hi = bytes[idx + 1].toInt()
            val s = ((hi shl 8) or lo).toShort().toInt() / 32768.0
            sumSq += s * s
        }
        return sqrt(sumSq / samples).toFloat().coerceIn(0f, 1f)
    }

    companion object {
        const val NORMAL_FLOOR_THRESHOLD = 0.0055f
        const val WHISPER_FLOOR_THRESHOLD = 0.0022f
        const val MIN_NOISE_FLOOR = 0.0005f
        const val MAX_NOISE_FLOOR = 0.030f
        const val NOISE_FLOOR_MULTIPLIER = 2.1f
        const val CONTINUATION_RATIO = 0.72f
        const val STRONG_ONSET_MULTIPLIER = 1.45f
        const val ONSET_CONFIRM_FRAMES = 2

        private const val INITIAL_NOISE_FLOOR = MIN_NOISE_FLOOR
        private const val NOISE_SMOOTH_OLD = 0.90f
        private const val NOISE_SMOOTH_NEW = 0.10f
    }
}

/**
 * Computes how strongly the loudest ~0.3 s (9 × 32 ms) window stands out above
 * the 10th-percentile background energy floor in dB, rescuing quiet/far-field
 * utterances that simple RMS thresholds can miss while rejecting single clicks.
 */
object SpeechLift {
    const val SPEECH_LIFT_DB: Float = 27f
    const val FRAME_SAMPLES: Int = 512
    const val WINDOW_FRAMES: Int = 9
    const val FLOOR_PERCENTILE: Float = 0.10f
    private const val MIN_RMS_FLOOR: Double = 1e-6

    fun measureLiftDb(
        pcmBytes: ByteArray,
        offset: Int = 0,
        length: Int = pcmBytes.size - offset,
    ): Float {
        val safeOffset = offset.coerceIn(0, pcmBytes.size)
        val maxLen = (pcmBytes.size - safeOffset).coerceAtLeast(0)
        val alignedLen = (length.coerceIn(0, maxLen) and 1.inv())
        val totalSamples = alignedLen / 2
        val frameCount = totalSamples / FRAME_SAMPLES
        if (frameCount <= 0) return 0f

        val frameDb = DoubleArray(frameCount)
        for (f in 0 until frameCount) {
            val baseByte = safeOffset + f * FRAME_SAMPLES * 2
            var sumSq = 0.0
            for (i in 0 until FRAME_SAMPLES) {
                val idx = baseByte + i * 2
                val lo = pcmBytes[idx].toInt() and 0xFF
                val hi = pcmBytes[idx + 1].toInt()
                val sample = ((hi shl 8) or lo).toShort().toInt() / 32768.0
                sumSq += sample * sample
            }
            val rms = sqrt(sumSq / FRAME_SAMPLES).coerceAtLeast(MIN_RMS_FLOOR)
            frameDb[f] = 20.0 * kotlin.math.log10(rms)
        }

        val sorted = frameDb.copyOf().also { it.sort() }
        val floorIdx = ((frameCount - 1) * FLOOR_PERCENTILE).toInt().coerceIn(0, frameCount - 1)
        val floorDb = sorted[floorIdx]

        val win = WINDOW_FRAMES.coerceAtMost(frameCount)
        var winSum = 0.0
        for (i in 0 until win) winSum += frameDb[i]
        var maxWinMean = winSum / win
        for (i in win until frameCount) {
            winSum += frameDb[i] - frameDb[i - win]
            val mean = winSum / win
            if (mean > maxWinMean) maxWinMean = mean
        }
        return (maxWinMean - floorDb).toFloat().coerceAtLeast(0f)
    }

    fun hasSpeechLift(
        pcmBytes: ByteArray,
        offset: Int = 0,
        length: Int = pcmBytes.size - offset,
        thresholdDb: Float = SPEECH_LIFT_DB,
    ): Boolean = measureLiftDb(pcmBytes, offset, length) >= thresholdDb
}
