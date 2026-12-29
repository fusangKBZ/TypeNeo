package com.typeneo.ime.meeting

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.log10
import kotlin.math.sqrt

/**
 * Acoustic feature vector extracted from a 16kHz mono PCM16 utterance chunk.
 */
data class SpeakerAcousticProfile(
    val pitchHz: Float,
    val zcr: Float,
    val rmsEnergy: Float,
    val bandEnergies: FloatArray = FloatArray(0),
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is SpeakerAcousticProfile) return false
        return pitchHz == other.pitchHz &&
            zcr == other.zcr &&
            rmsEnergy == other.rmsEnergy &&
            bandEnergies.contentEquals(other.bandEnergies)
    }

    override fun hashCode(): Int {
        var result = pitchHz.hashCode()
        result = 31 * result + zcr.hashCode()
        result = 31 * result + rmsEnergy.hashCode()
        result = 31 * result + bandEnergies.contentHashCode()
        return result
    }
}

/**
 * Lightweight pure-Kotlin speaker clusterer used to keep speaker labels consistent across
 * chunks when the active ASR provider is stateless per chunk (e.g. local SenseVoice,
 * SiliconFlow SenseVoice, DashScope Qwen3-ASR, Doubao Flash per-chunk labels, or SystemRecognizer).
 *
 * Uses multi-frame median autocorrelation pitch (75–380 Hz) + loudness-invariant 8-band
 * zero-mean Goertzel log-energy spectral envelope (80–4000 Hz) + zero-crossing rate timbre
 * distance to group utterances into stable speaker labels (`发言人 A`, `发言人 B`, ...).
 */
class MeetingSpeakerClusterer(
    private val sampleRateHz: Int = 16_000,
    private val switchDistanceThreshold: Float = 0.28f,
    private val maxSpeakers: Int = 8,
    private val embeddingProvider: SpeakerEmbeddingProvider? = null,
    private val neuralSimilarityThreshold: Float = 0.55f,
    private val clearlyDifferentThreshold: Float = 0.25f,
    private val mergeSimilarityThreshold: Float = 0.62f,
) {
    private data class Cluster(
        val label: String,
        var embeddingCentroid: FloatArray? = null,
        var embeddingCount: Int = 0,
        var acousticProfile: SpeakerAcousticProfile? = null,
        var acousticCount: Int = 0,
        var pitchSum: Float = 0f,
        var pitchCount: Int = 0,
        var highLowRatioSum: Float = 0f,
        var ratioCount: Int = 0,
        var gender: SpeakerGender = SpeakerGender.UNKNOWN,
        var isLockedName: Boolean = false,
        var isKnownVoice: Boolean = false,
        val createdOrder: Int = 0,
    )

    private val clusters = mutableListOf<Cluster>()
    private var nextCreatedOrder: Int = 0
    private var autoSpeakerCounter: Int = 0
    private var pendingUnmatchedEmb: FloatArray? = null
    private var pendingUnmatchedAcoustic: SpeakerAcousticProfile? = null
    private val pendingMerges = LinkedHashMap<String, String>()

    fun reset() {
        clusters.clear()
        nextCreatedOrder = 0
        autoSpeakerCounter = 0
        pendingUnmatchedEmb = null
        pendingUnmatchedAcoustic = null
        pendingMerges.clear()
    }

    /**
     * Seeds locally remembered voiceprints so incoming speech matches known people
     * before creating new anonymous `发言人 A/B` clusters.
     */
    fun seedKnownVoices(known: List<Pair<String, FloatArray>>) {
        for ((rawName, rawEmb) in known) {
            val name = rawName.trim()
            if (name.isEmpty()) continue
            val norm = l2NormalizeOrNull(rawEmb) ?: continue
            val existing = clusters.firstOrNull { it.label == name }
            if (existing != null) {
                existing.embeddingCentroid = norm
                existing.embeddingCount = maxOf(existing.embeddingCount, 1)
                existing.isLockedName = true
                existing.isKnownVoice = true
            } else {
                clusters.add(
                    Cluster(
                        label = name,
                        embeddingCentroid = norm,
                        embeddingCount = 1,
                        isLockedName = true,
                        isKnownVoice = true,
                        createdOrder = nextCreatedOrder++,
                    ),
                )
            }
        }
    }

    fun getEmbeddingCentroid(label: String): FloatArray? =
        clusters.firstOrNull { it.label == label }?.embeddingCentroid?.copyOf()

    fun lockSpeakerName(label: String) {
        clusters.firstOrNull { it.label == label }?.isLockedName = true
    }

    /**
     * Drains retroactive label merge mappings (`oldLabel -> survivorLabel`) triggered by
     * centroid-drift auto-merging since the previous call.
     */
    fun drainPendingMerges(): Map<String, String> {
        if (pendingMerges.isEmpty()) return emptyMap()
        val copy = LinkedHashMap(pendingMerges)
        pendingMerges.clear()
        return copy
    }

    fun releaseResources() {
        embeddingProvider?.release()
    }

    fun genderForSpeaker(speakerId: String): SpeakerGender =
        clusters.firstOrNull { it.label == speakerId }?.gender ?: SpeakerGender.UNKNOWN

    fun allSpeakerGenders(): Map<String, SpeakerGender> =
        clusters.associate { it.label to it.gender }

    /**
     * Assigns a speaker label for raw 16kHz 16-bit little-endian mono PCM bytes.
     * Falls back to last active speaker or `发言人 A` if chunk is too quiet/short.
     */
    fun assignSpeaker(pcm16Bytes: ByteArray): String = assignSpeakerWithGender(pcm16Bytes).first

    /**
     * Assigns both speaker label and inferred gender using optional neural CAM++ embeddings
     * with seamless acoustic pitch/Goertzel/ZCR fallback and mid-session pack attachment.
     */
    fun assignSpeakerWithGender(pcm16Bytes: ByteArray): Pair<String, SpeakerGender> {
        val rms = computeGlobalRms(pcm16Bytes)
        if (rms < 0.008f) {
            val last = clusters.lastOrNull()
            return if (last != null) last.label to last.gender else labelForIndex(0) to SpeakerGender.UNKNOWN
        }

        val acousticProfile = extractProfile(pcm16Bytes, sampleRateHz)
        val rawEmb = if (embeddingProvider?.isAvailable == true) {
            embeddingProvider.extractEmbedding(pcm16Bytes, sampleRateHz)
        } else {
            null
        }
        val emb = rawEmb?.let { l2NormalizeOrNull(it) }

        val targetResult: Pair<Cluster, Boolean> = if (emb != null) {
            assignWithNeuralEmbedding(emb, acousticProfile)
        } else {
            if (acousticProfile == null) {
                val last = clusters.lastOrNull()
                return if (last != null) last.label to last.gender else labelForIndex(0) to SpeakerGender.UNKNOWN
            }
            assignWithAcousticProfile(acousticProfile) to false
        }
        val (targetCluster, isBorrowedPending) = targetResult

        if (acousticProfile != null && !isBorrowedPending) {
            updateGenderStats(targetCluster, acousticProfile)
        }
        return targetCluster.label to targetCluster.gender
    }

    private fun assignWithNeuralEmbedding(
        emb: FloatArray,
        acousticProfile: SpeakerAcousticProfile?,
    ): Pair<Cluster, Boolean> {
        if (clusters.isEmpty()) {
            pendingUnmatchedEmb = null
            pendingUnmatchedAcoustic = null
            return Cluster(
                label = labelForIndex(autoSpeakerCounter++),
                embeddingCentroid = emb.copyOf(),
                embeddingCount = 1,
                acousticProfile = acousticProfile,
                acousticCount = if (acousticProfile != null) 1 else 0,
                createdOrder = nextCreatedOrder++,
            ).also { clusters.add(it) } to false
        }

        var bestNeuralIdx = -1
        var bestSim = -Float.MAX_VALUE
        for (i in clusters.indices) {
            val centroid = clusters[i].embeddingCentroid ?: continue
            if (centroid.size != emb.size) continue
            val sim = cosineSim(centroid, emb)
            if (sim > bestSim) {
                bestSim = sim
                bestNeuralIdx = i
            }
        }

        if (bestNeuralIdx >= 0 && bestSim >= neuralSimilarityThreshold) {
            pendingUnmatchedEmb = null
            pendingUnmatchedAcoustic = null
            val c = clusters[bestNeuralIdx]
            mergeEmbedding(c, emb)
            if (acousticProfile != null) mergeAcoustic(c, acousticProfile)
            return maybeAutoMergeClusters(c) to false
        }

        // Hysteresis gray zone: [clearlyDifferentThreshold, neuralSimilarityThreshold).
        // Borrow bestCluster temporarily without polluting its centroid or gender stats;
        // open a new speaker only when 2 consecutive gray-zone chunks agree with each other.
        if (bestNeuralIdx >= 0 && bestSim >= clearlyDifferentThreshold) {
            val pending = pendingUnmatchedEmb
            val pendingAc = pendingUnmatchedAcoustic
            if (pending != null && pending.size == emb.size && cosineSim(pending, emb) >= neuralSimilarityThreshold) {
                pendingUnmatchedEmb = null
                pendingUnmatchedAcoustic = null
                val mergedSeed = l2NormalizeOrNull(
                    FloatArray(emb.size) { i -> (pending[i] + emb[i]) * 0.5f },
                ) ?: emb.copyOf()
                val nonKnownCount = clusters.count { !it.isKnownVoice }
                if (nonKnownCount >= maxSpeakers) {
                    val fallback = clusters[bestNeuralIdx]
                    mergeEmbedding(fallback, mergedSeed)
                    if (acousticProfile != null) mergeAcoustic(fallback, acousticProfile)
                    return maybeAutoMergeClusters(fallback) to false
                }
                val newCluster = Cluster(
                    label = labelForIndex(autoSpeakerCounter++),
                    embeddingCentroid = mergedSeed,
                    embeddingCount = 2,
                    acousticProfile = acousticProfile ?: pendingAc,
                    acousticCount = if (acousticProfile != null || pendingAc != null) 1 else 0,
                    createdOrder = nextCreatedOrder++,
                )
                clusters.add(newCluster)
                return maybeAutoMergeClusters(newCluster) to false
            }
            pendingUnmatchedEmb = emb.copyOf()
            pendingUnmatchedAcoustic = acousticProfile
            return clusters[bestNeuralIdx] to true
        }

        // Clearly different (< clearlyDifferentThreshold) or no embedded clusters yet.
        pendingUnmatchedEmb = null
        pendingUnmatchedAcoustic = null

        // Mid-session pack download: if any existing cluster still lacks a neural centroid
        // (whether zero or only some clusters have been embedded so far), attach to the closest
        // matching un-embedded acoustic cluster before creating a new speaker ID or merging at maxSpeakers.
        if (acousticProfile != null) {
            var bestAcIdx = -1
            var bestDist = Float.MAX_VALUE
            for (i in clusters.indices) {
                val cluster = clusters[i]
                if (cluster.embeddingCentroid != null) continue
                val prof = cluster.acousticProfile ?: continue
                val d = distance(prof, acousticProfile)
                if (d < bestDist) {
                    bestDist = d
                    bestAcIdx = i
                }
            }
            if (bestAcIdx >= 0 && (bestDist <= switchDistanceThreshold || (bestNeuralIdx < 0 && clusters.size >= maxSpeakers))) {
                val c = clusters[bestAcIdx]
                mergeEmbedding(c, emb)
                mergeAcoustic(c, acousticProfile)
                return maybeAutoMergeClusters(c) to false
            }
        }

        val nonKnownCount = clusters.count { !it.isKnownVoice }
        if (nonKnownCount >= maxSpeakers) {
            val fallback = if (bestNeuralIdx >= 0) clusters[bestNeuralIdx] else clusters[0]
            mergeEmbedding(fallback, emb)
            if (acousticProfile != null) mergeAcoustic(fallback, acousticProfile)
            return maybeAutoMergeClusters(fallback) to false
        }

        return Cluster(
            label = labelForIndex(autoSpeakerCounter++),
            embeddingCentroid = emb.copyOf(),
            embeddingCount = 1,
            acousticProfile = acousticProfile,
            acousticCount = if (acousticProfile != null) 1 else 0,
            createdOrder = nextCreatedOrder++,
        ).also { clusters.add(it) } to false
    }

    private fun maybeAutoMergeClusters(active: Cluster): Cluster {
        var currentActive = active
        var mergedAny = true
        while (mergedAny) {
            mergedAny = false
            outer@ for (i in 0 until clusters.size) {
                for (j in i + 1 until clusters.size) {
                    val a = clusters[i]
                    val b = clusters[j]
                    val ea = a.embeddingCentroid ?: continue
                    val eb = b.embeddingCentroid ?: continue
                    if (ea.size != eb.size) continue
                    // Never auto-merge two differently locked/known named speakers.
                    if ((a.isLockedName || a.isKnownVoice) &&
                        (b.isLockedName || b.isKnownVoice) &&
                        a.label != b.label
                    ) {
                        continue
                    }
                    if (cosineSim(ea, eb) < mergeSimilarityThreshold) continue

                    val (survivor, victim) = when {
                        (a.isLockedName || a.isKnownVoice) && !(b.isLockedName || b.isKnownVoice) -> a to b
                        (b.isLockedName || b.isKnownVoice) && !(a.isLockedName || a.isKnownVoice) -> b to a
                        a.createdOrder <= b.createdOrder -> a to b
                        else -> b to a
                    }
                    absorbCluster(survivor, victim)
                    clusters.remove(victim)
                    recordMergeMapping(victim.label, survivor.label)
                    if (currentActive === victim) {
                        currentActive = survivor
                    }
                    mergedAny = true
                    break@outer
                }
            }
        }
        return currentActive
    }

    private fun absorbCluster(survivor: Cluster, victim: Cluster) {
        val es = survivor.embeddingCentroid
        val ev = victim.embeddingCentroid
        if (es != null && ev != null && es.size == ev.size) {
            val ws = survivor.embeddingCount.coerceAtLeast(1).toFloat()
            val wv = victim.embeddingCount.coerceAtLeast(1).toFloat()
            val total = ws + wv
            val merged = FloatArray(es.size) { k -> (es[k] * ws + ev[k] * wv) / total }
            survivor.embeddingCentroid = l2NormalizeOrNull(merged) ?: es
            survivor.embeddingCount = (survivor.embeddingCount + victim.embeddingCount).coerceAtLeast(1)
        }
        val vp = victim.acousticProfile
        if (vp != null) {
            val sp = survivor.acousticProfile
            if (sp == null) {
                survivor.acousticProfile = vp
                survivor.acousticCount = victim.acousticCount.coerceAtLeast(1)
            } else {
                val ws = survivor.acousticCount.coerceAtLeast(1).toFloat()
                val wv = victim.acousticCount.coerceAtLeast(1).toFloat()
                val total = ws + wv
                survivor.acousticProfile = SpeakerAcousticProfile(
                    pitchHz = when {
                        sp.pitchHz > 0f && vp.pitchHz > 0f -> (sp.pitchHz * ws + vp.pitchHz * wv) / total
                        vp.pitchHz > 0f -> vp.pitchHz
                        else -> sp.pitchHz
                    },
                    zcr = (sp.zcr * ws + vp.zcr * wv) / total,
                    rmsEnergy = (sp.rmsEnergy * ws + vp.rmsEnergy * wv) / total,
                    bandEnergies = mergeBands(sp.bandEnergies, vp.bandEnergies, ws, total),
                )
                survivor.acousticCount = (survivor.acousticCount + victim.acousticCount).coerceAtLeast(1)
            }
        }
        survivor.pitchSum += victim.pitchSum
        survivor.pitchCount += victim.pitchCount
        survivor.highLowRatioSum += victim.highLowRatioSum
        survivor.ratioCount += victim.ratioCount
        if (survivor.gender == SpeakerGender.UNKNOWN && victim.gender != SpeakerGender.UNKNOWN) {
            survivor.gender = victim.gender
        }
        if (victim.isLockedName) survivor.isLockedName = true
        if (victim.isKnownVoice) survivor.isKnownVoice = true
    }

    private fun recordMergeMapping(oldLabel: String, survivorLabel: String) {
        if (oldLabel == survivorLabel) return
        for ((k, v) in pendingMerges.entries.toList()) {
            if (v == oldLabel) {
                pendingMerges[k] = survivorLabel
            }
        }
        pendingMerges[oldLabel] = survivorLabel
    }

    private fun assignWithAcousticProfile(profile: SpeakerAcousticProfile): Cluster {
        if (clusters.isEmpty()) {
            return Cluster(
                label = labelForIndex(autoSpeakerCounter++),
                acousticProfile = profile,
                acousticCount = 1,
                createdOrder = nextCreatedOrder++,
            ).also { clusters.add(it) }
        }

        var bestIdx = -1
        var bestDist = Float.MAX_VALUE
        for (i in clusters.indices) {
            val existing = clusters[i].acousticProfile ?: continue
            val d = distance(existing, profile)
            if (d < bestDist) {
                bestDist = d
                bestIdx = i
            }
        }

        val nonKnownCount = clusters.count { !it.isKnownVoice }
        if (bestIdx >= 0 && (bestDist <= switchDistanceThreshold || nonKnownCount >= maxSpeakers)) {
            val c = clusters[bestIdx]
            mergeAcoustic(c, profile)
            return c
        }

        if (bestIdx < 0 && nonKnownCount >= maxSpeakers) {
            val c = clusters[0]
            mergeAcoustic(c, profile)
            return c
        }

        if (nonKnownCount >= maxSpeakers) {
            val c = clusters[bestIdx]
            mergeAcoustic(c, profile)
            return c
        }

        return Cluster(
            label = labelForIndex(autoSpeakerCounter++),
            acousticProfile = profile,
            acousticCount = 1,
            createdOrder = nextCreatedOrder++,
        ).also { clusters.add(it) }
    }

    private fun mergeEmbedding(c: Cluster, emb: FloatArray) {
        val prev = c.embeddingCentroid
        if (prev == null || prev.size != emb.size) {
            c.embeddingCentroid = emb.copyOf()
            c.embeddingCount = 1
            return
        }
        val w = c.embeddingCount.toFloat()
        val nw = w + 1f
        val merged = FloatArray(emb.size) { i ->
            (prev[i] * w + emb[i]) / nw
        }
        c.embeddingCentroid = l2NormalizeOrNull(merged) ?: emb.copyOf()
        c.embeddingCount++
    }

    private fun mergeAcoustic(c: Cluster, profile: SpeakerAcousticProfile) {
        val prev = c.acousticProfile
        if (prev == null) {
            c.acousticProfile = profile
            c.acousticCount = 1
            return
        }
        val w = c.acousticCount.toFloat()
        val nw = w + 1f
        val mergedBands = mergeBands(prev.bandEnergies, profile.bandEnergies, w, nw)
        val mergedPitch = when {
            prev.pitchHz > 0f && profile.pitchHz > 0f ->
                (prev.pitchHz * w + profile.pitchHz) / nw
            profile.pitchHz > 0f -> profile.pitchHz
            else -> prev.pitchHz
        }
        c.acousticProfile = SpeakerAcousticProfile(
            pitchHz = mergedPitch,
            zcr = (prev.zcr * w + profile.zcr) / nw,
            rmsEnergy = (prev.rmsEnergy * w + profile.rmsEnergy) / nw,
            bandEnergies = mergedBands,
        )
        c.acousticCount++
    }

    private fun updateGenderStats(c: Cluster, profile: SpeakerAcousticProfile) {
        if (profile.pitchHz > 0f) {
            c.pitchSum += profile.pitchHz
            c.pitchCount++
        }
        val bands = profile.bandEnergies
        if (bands.size >= 8) {
            val highMean = (bands[4] + bands[5] + bands[6] + bands[7]) / 4f
            val lowMean = (bands[0] + bands[1] + bands[2]) / 3f
            val tilt = highMean - lowMean
            c.highLowRatioSum += tilt
            c.ratioCount++
        }
        val avgPitch = if (c.pitchCount > 0) c.pitchSum / c.pitchCount else 0f
        if (avgPitch <= 0f) return
        val avgTilt = if (c.ratioCount > 0) c.highLowRatioSum / c.ratioCount else 0f
        c.gender = when {
            avgPitch < 158f -> SpeakerGender.MALE
            avgPitch >= 182f -> SpeakerGender.FEMALE
            avgTilt >= 0.15f -> SpeakerGender.FEMALE
            avgTilt <= -0.15f -> SpeakerGender.MALE
            c.gender != SpeakerGender.UNKNOWN -> c.gender
            avgPitch < 168f -> SpeakerGender.MALE
            else -> SpeakerGender.FEMALE
        }
    }

    companion object {
        private fun computeGlobalRms(pcm16Bytes: ByteArray): Float {
            val totalSamples = pcm16Bytes.size / 2
            if (totalSamples <= 0) return 0f
            var sumSq = 0.0
            for (i in 0 until totalSamples) {
                val lo = pcm16Bytes[i * 2].toInt() and 0xFF
                val hi = pcm16Bytes[i * 2 + 1].toInt()
                val s = ((hi shl 8) or lo).toShort().toFloat() / 32768f
                sumSq += s * s
            }
            return sqrt(sumSq / totalSamples).toFloat()
        }

        private fun l2NormalizeOrNull(vec: FloatArray): FloatArray? {
            var sumSq = 0.0
            for (v in vec) {
                val d = v.toDouble()
                sumSq += d * d
            }
            val norm = sqrt(sumSq)
            if (norm <= 1e-9 || norm.isNaN() || norm.isInfinite()) return null
            val inv = (1.0 / norm).toFloat()
            return FloatArray(vec.size) { i -> vec[i] * inv }
        }

        private val MEL_BAND_CENTERS_HZ = floatArrayOf(
            125f, 250f, 400f, 630f, 1000f, 1600f, 2500f, 3600f,
        )
        private const val MAX_VOICED_FRAMES = 12

        fun labelForIndex(idx: Int): String {
            val suffix = if (idx in 0..25) ('A' + idx).toString() else (idx + 1).toString()
            return "发言人 $suffix"
        }

        /**
         * Slices a PCM16LE byte array by millisecond offsets, clamped and even-byte aligned.
         */
        fun slicePcm(
            pcm16Bytes: ByteArray,
            startMs: Long,
            endMs: Long,
            sampleRateHz: Int = 16_000,
        ): ByteArray {
            if (pcm16Bytes.isEmpty() || sampleRateHz <= 0 || endMs <= startMs) return ByteArray(0)
            val totalEven = (pcm16Bytes.size / 2) * 2
            val rawStart = (startMs.coerceAtLeast(0L) * sampleRateHz.toLong() * 2L) / 1000L
            val rawEnd = (endMs.coerceAtLeast(0L) * sampleRateHz.toLong() * 2L) / 1000L
            val startByte = ((rawStart.coerceIn(0L, totalEven.toLong()).toInt()) / 2) * 2
            val endByte = ((rawEnd.coerceIn(0L, totalEven.toLong()).toInt()) / 2) * 2
            if (endByte <= startByte) return ByteArray(0)
            return pcm16Bytes.copyOfRange(startByte, endByte)
        }

        /**
         * Extracts multi-frame median pitch (75–380 Hz), loudness-invariant 8-band zero-mean
         * Goertzel log-energy spectral envelope, and zero-crossing rate from PCM16LE.
         */
        fun extractProfile(pcm16Bytes: ByteArray, sampleRateHz: Int = 16_000): SpeakerAcousticProfile? {
            val totalSamples = pcm16Bytes.size / 2
            if (totalSamples < sampleRateHz / 10) return null // <100ms

            val samples = FloatArray(totalSamples)
            var sumSq = 0.0
            for (i in 0 until totalSamples) {
                val lo = pcm16Bytes[i * 2].toInt() and 0xFF
                val hi = pcm16Bytes[i * 2 + 1].toInt()
                val s = ((hi shl 8) or lo).toShort().toFloat() / 32768f
                samples[i] = s
                sumSq += (s * s)
            }
            val globalRms = sqrt(sumSq / totalSamples).toFloat()
            if (globalRms < 0.008f) return null

            val winLen = (sampleRateHz * 0.04).toInt().coerceAtMost(totalSamples)
            val minLag = (sampleRateHz / 380).coerceAtLeast(2)
            val maxLag = (sampleRateHz / 75).coerceAtMost(winLen / 2)
            val frameThreshold = maxOf(0.008f, globalRms * 0.35f)
            val maxStart = (totalSamples - winLen).coerceAtLeast(0)
            val candidateCount = if (maxStart == 0) 1 else minOf(MAX_VOICED_FRAMES, (totalSamples / (winLen / 2)).coerceAtLeast(1))

            val hann = FloatArray(winLen) { i ->
                if (winLen <= 1) 1f else (0.5 * (1.0 - cos(2.0 * PI * i / (winLen - 1)))).toFloat()
            }
            val bandCount = MEL_BAND_CENTERS_HZ.size
            val bandAccum = DoubleArray(bandCount)
            val pitchList = ArrayList<Float>(candidateCount)
            var zcrAccum = 0.0
            var voicedFrames = 0

            for (c in 0 until candidateCount) {
                val start = if (candidateCount == 1) 0 else (c.toLong() * maxStart / (candidateCount - 1)).toInt()
                var fSumSq = 0.0
                var fZc = 0
                for (i in 0 until winLen) {
                    val s = samples[start + i]
                    fSumSq += s * s
                    if (i > 0) {
                        val prev = samples[start + i - 1]
                        if ((prev >= 0f && s < 0f) || (prev < 0f && s >= 0f)) {
                            fZc++
                        }
                    }
                }
                val fRms = sqrt(fSumSq / winLen).toFloat()
                if (fRms < frameThreshold) continue

                voicedFrames++
                zcrAccum += fZc.toDouble() / winLen.toDouble()

                // 8-band Goertzel log-energy on Hann-windowed frame
                for (b in 0 until bandCount) {
                    val freq = MEL_BAND_CENTERS_HZ[b]
                    val energy = goertzelPower(samples, start, winLen, hann, freq, sampleRateHz)
                    bandAccum[b] += log10(energy + 1e-8)
                }

                // Autocorrelation pitch estimation with first-strong-peak octave-error guard
                if (maxLag > minLag) {
                    val corrs = DoubleArray(maxLag - minLag + 1)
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
                        corrs[lag - minLag] = normalized
                        if (normalized > bestCorr) {
                            bestCorr = normalized
                            bestLag = lag
                        }
                    }
                    if (bestCorr > 0.25) {
                        val peakThreshold = bestCorr * 0.90
                        var chosenLag = bestLag
                        for (idx in 1 until corrs.lastIndex) {
                            val c = corrs[idx]
                            if (c >= peakThreshold && c >= corrs[idx - 1] && c >= corrs[idx + 1]) {
                                chosenLag = minLag + idx
                                break
                            }
                        }
                        pitchList.add(sampleRateHz.toFloat() / chosenLag.toFloat())
                    }
                }
            }

            if (voicedFrames == 0) return null

            val avgBands = FloatArray(bandCount) { i -> (bandAccum[i] / voicedFrames).toFloat() }
            // Zero-mean normalize for strict loudness invariance
            var mean = 0f
            for (v in avgBands) mean += v
            mean /= bandCount.toFloat()
            for (i in avgBands.indices) {
                avgBands[i] -= mean
            }

            val pitchHz = if (pitchList.isNotEmpty()) {
                pitchList.sort()
                val mid = pitchList.size / 2
                if (pitchList.size % 2 == 1) pitchList[mid]
                else (pitchList[mid - 1] + pitchList[mid]) * 0.5f
            } else {
                0f
            }
            val zcr = (zcrAccum / voicedFrames).toFloat()
            return SpeakerAcousticProfile(
                pitchHz = pitchHz,
                zcr = zcr,
                rmsEnergy = globalRms,
                bandEnergies = avgBands,
            )
        }

        private fun goertzelPower(
            samples: FloatArray,
            start: Int,
            len: Int,
            window: FloatArray,
            targetFreqHz: Float,
            sampleRateHz: Int,
        ): Double {
            val omega = 2.0 * PI * targetFreqHz / sampleRateHz.toDouble()
            val coeff = 2.0 * cos(omega)
            var q1 = 0.0
            var q2 = 0.0
            for (i in 0 until len) {
                val x = samples[start + i].toDouble() * window[i].toDouble()
                val q0 = coeff * q1 - q2 + x
                q2 = q1
                q1 = q0
            }
            val power = q1 * q1 + q2 * q2 - q1 * q2 * coeff
            val norm = (len.toDouble() * len.toDouble()).coerceAtLeast(1.0)
            return (power / norm).coerceAtLeast(0.0)
        }

        private fun cosineSim(a: FloatArray, b: FloatArray): Float {
            var dot = 0.0
            var na = 0.0
            var nb = 0.0
            for (i in a.indices) {
                val av = a[i].toDouble()
                val bv = b[i].toDouble()
                dot += av * bv
                na += av * av
                nb += bv * bv
            }
            val denom = sqrt(na * nb)
            return if (denom > 1e-9) (dot / denom).toFloat() else 0f
        }

        private fun mergeBands(
            prev: FloatArray,
            next: FloatArray,
            prevWeight: Float,
            totalWeight: Float,
        ): FloatArray {
            if (next.isEmpty()) return prev
            if (prev.size != next.size) return next.copyOf()
            return FloatArray(prev.size) { i ->
                (prev[i] * prevWeight + next[i]) / totalWeight
            }
        }

        fun distance(a: SpeakerAcousticProfile, b: SpeakerAcousticProfile): Float {
            val pitchTerm = if (a.pitchHz > 0f && b.pitchHz > 0f) {
                abs(a.pitchHz - b.pitchHz) / 140f
            } else {
                0.2f
            }
            val zcrTerm = abs(a.zcr - b.zcr) * 3.5f
            if (a.bandEnergies.isNotEmpty() && a.bandEnergies.size == b.bandEnergies.size) {
                val spectralDist = ((1f - cosineSim(a.bandEnergies, b.bandEnergies)) * 0.5f).coerceIn(0f, 1f)
                return pitchTerm * 0.52f + spectralDist * 0.38f + zcrTerm * 0.10f
            }
            return pitchTerm * 0.72f + zcrTerm * 0.28f
        }
    }
}
