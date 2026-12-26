package com.typeneo.ime.meeting

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Acoustic feature vector extracted from a 16kHz mono PCM16 utterance chunk.
 */
data class SpeakerAcousticProfile(
    val pitchHz: Float,
    val zcr: Float,
    val rmsEnergy: Float,
)

/**
 * Lightweight pure-Kotlin speaker clusterer used as a fallback when the active ASR provider
 * does not return native speaker diarization tags (e.g. SiliconFlow SenseVoice, DashScope
 * Qwen3-ASR, or Android SystemRecognizer).
 *
 * Uses autocorrelation pitch proxy (75–380 Hz) + zero-crossing rate timbre distance to group
 * utterances into stable speaker labels (`发言人 A`, `发言人 B`, `发言人 C`, ...).
 */
class MeetingSpeakerClusterer(
    private val sampleRateHz: Int = 16_000,
    private val switchDistanceThreshold: Float = 0.28f,
    private val maxSpeakers: Int = 8,
) {
    private data class Cluster(val label: String, var profile: SpeakerAcousticProfile, var count: Int)

    private val clusters = mutableListOf<Cluster>()

    fun reset() {
        clusters.clear()
    }

    /**
     * Assigns a speaker label for raw 16kHz 16-bit little-endian mono PCM bytes.
     * Falls back to last active speaker or `发言人 A` if chunk is too quiet/short.
     */
    fun assignSpeaker(pcm16Bytes: ByteArray): String {
        val profile = extractProfile(pcm16Bytes, sampleRateHz)
            ?: return clusters.lastOrNull()?.label ?: labelForIndex(0)

        if (clusters.isEmpty()) {
            val label = labelForIndex(0)
            clusters.add(Cluster(label, profile, 1))
            return label
        }

        var bestIdx = -1
        var bestDist = Float.MAX_VALUE
        for (i in clusters.indices) {
            val d = distance(clusters[i].profile, profile)
            if (d < bestDist) {
                bestDist = d
                bestIdx = i
            }
        }

        return if (bestDist <= switchDistanceThreshold || clusters.size >= maxSpeakers) {
            val c = clusters[bestIdx]
            val w = c.count.toFloat()
            val nw = w + 1f
            c.profile = SpeakerAcousticProfile(
                pitchHz = (c.profile.pitchHz * w + profile.pitchHz) / nw,
                zcr = (c.profile.zcr * w + profile.zcr) / nw,
                rmsEnergy = (c.profile.rmsEnergy * w + profile.rmsEnergy) / nw,
            )
            c.count++
            c.label
        } else {
            val label = labelForIndex(clusters.size)
            clusters.add(Cluster(label, profile, 1))
            label
        }
    }

    companion object {
        fun labelForIndex(idx: Int): String {
            val suffix = if (idx in 0..25) ('A' + idx).toString() else (idx + 1).toString()
            return "发言人 $suffix"
        }

        /**
         * Extracts pitch (autocorrelation in 75–380 Hz) & zero-crossing rate from PCM16LE.
         */
        fun extractProfile(pcm16Bytes: ByteArray, sampleRateHz: Int = 16_000): SpeakerAcousticProfile? {
            val totalSamples = pcm16Bytes.size / 2
            if (totalSamples < sampleRateHz / 10) return null // <100ms

            val samples = FloatArray(totalSamples)
            var sumSq = 0.0
            var zc = 0
            for (i in 0 until totalSamples) {
                val lo = pcm16Bytes[i * 2].toInt() and 0xFF
                val hi = pcm16Bytes[i * 2 + 1].toInt()
                val s = ((hi shl 8) or lo).toShort().toFloat() / 32768f
                samples[i] = s
                sumSq += (s * s)
                if (i > 0 && ((samples[i - 1] >= 0f && s < 0f) || (samples[i - 1] < 0f && s >= 0f))) {
                    zc++
                }
            }
            val rms = sqrt(sumSq / totalSamples).toFloat()
            if (rms < 0.008f) return null

            val zcr = zc.toFloat() / totalSamples.toFloat()

            // Autocorrelation pitch estimation on a representative centered window (up to 40ms)
            val winLen = (sampleRateHz * 0.04).toInt().coerceAtMost(totalSamples)
            val start = ((totalSamples - winLen) / 2).coerceAtLeast(0)
            val minLag = (sampleRateHz / 380).coerceAtLeast(2)
            val maxLag = (sampleRateHz / 75).coerceAtMost(winLen / 2)
            if (maxLag <= minLag) {
                return SpeakerAcousticProfile(pitchHz = 160f, zcr = zcr, rmsEnergy = rms)
            }

            var bestLag = minLag
            var bestCorr = -1.0
            for (lag in minLag..maxLag) {
                var corr = 0.0
                var normA = 0.0
                var normB = 0.0
                val limit = winLen - lag
                var i = 0
                while (i < limit) {
                    val a = samples[start + i].toDouble()
                    val b = samples[start + i + lag].toDouble()
                    corr += a * b
                    normA += a * a
                    normB += b * b
                    i++
                }
                val denom = sqrt(normA * normB)
                val normalized = if (denom > 1e-9) corr / denom else 0.0
                if (normalized > bestCorr) {
                    bestCorr = normalized
                    bestLag = lag
                }
            }
            val pitchHz = if (bestCorr > 0.25) sampleRateHz.toFloat() / bestLag.toFloat() else 0f
            return SpeakerAcousticProfile(pitchHz = pitchHz, zcr = zcr, rmsEnergy = rms)
        }

        fun distance(a: SpeakerAcousticProfile, b: SpeakerAcousticProfile): Float {
            val pitchTerm = if (a.pitchHz > 0f && b.pitchHz > 0f) {
                abs(a.pitchHz - b.pitchHz) / 140f
            } else {
                0.2f
            }
            val zcrTerm = abs(a.zcr - b.zcr) * 3.5f
            return pitchTerm * 0.72f + zcrTerm * 0.28f
        }
    }
}
