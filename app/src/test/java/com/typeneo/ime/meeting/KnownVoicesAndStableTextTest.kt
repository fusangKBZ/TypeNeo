package com.typeneo.ime.meeting

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import kotlin.math.PI
import kotlin.math.sin

class KnownVoicesAndStableTextTest {

    @Test
    fun knownVoicesStorePersistsUpdatesRemovesAndClearsAtomically() {
        val dir = Files.createTempDirectory("typeneo_known_voices").toFile()
        try {
            val store = KnownVoicesStore(dir)
            assertTrue(store.list().isEmpty())

            val embA = floatArrayOf(1f, 0f, 0f, 0f)
            val embA2 = floatArrayOf(0.9f, 0.1f, 0f, 0f)
            val embB = floatArrayOf(0f, 1f, 0f, 0f)

            val idA = store.save("张三", embA)
            val idB = store.save("李四\t部门", embB)
            assertTrue(idA > 0 && idB > 0 && idA != idB)

            // Updating existing name keeps same ID and replaces embedding
            val idAUpdated = store.save("张三", embA2)
            assertEquals(idA, idAUpdated)

            // Reload from a fresh store instance pointing at same directory
            val reloaded = KnownVoicesStore(dir)
            val entries = reloaded.loadAllWithPrints()
            assertEquals(2, entries.size)
            assertEquals("张三", entries[0].name)
            assertArrayEquals(embA2, entries[0].embedding, 1e-6f)
            assertEquals("李四 部门", entries[1].name)
            assertArrayEquals(embB, entries[1].embedding, 1e-6f)

            // Reject invalid inputs
            assertEquals(-1, reloaded.save("   ", embA))
            assertEquals(-1, reloaded.save("王五", floatArrayOf()))
            assertEquals(-1, reloaded.save("王五", floatArrayOf(Float.NaN, 0f)))

            reloaded.remove(idA)
            assertEquals(listOf("李四 部门"), reloaded.list().map { it.name })

            // Removing an orphan .f32 file returns true
            val orphan = java.io.File(dir, "99.f32").apply { writeBytes(ByteArray(16)) }
            assertTrue(reloaded.remove(99))
            assertTrue(!orphan.exists())

            reloaded.clearAll()
            assertTrue(reloaded.list().isEmpty())
            assertTrue(reloaded.loadAllWithPrints().isEmpty())
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun stableTextRequiresTwoReadingsIgnoresPunctuationGrowsMonotonicallyAndHandlesStartCorrection() {
        val st = StableText()
        // First reading held (FIRST_HOLD = 2)
        assertEquals("", st.update("今天天气"))
        // Second reading with shifted punctuation commits common alnum prefix
        assertEquals("今天，天气", st.update("今天，天气真好"))
        // Transient drop does not shrink stable prefix
        assertEquals("今天，天气", st.update("今天"))
        // Re-stabilizing grows monotonically
        assertEquals("今天，天气", st.update("今天天气真好"))
        assertEquals("今天天气真好", st.update("今天天气真好呀"))
        // Single start mismatch does NOT rewrite committed prefix
        assertEquals("今天天气真好", st.update("明天天气真好"))
        // Second consecutive agreeing mismatch performs rare start correction
        assertEquals("明天天气真好", st.update("明天天气真好呀"))
        // final() emits text and resets state
        assertEquals("最终结果。", st.final("  最终结果。 "))
        assertEquals("", st.currentStable)
        assertEquals("", st.update("新的一句"))
        st.reset()
        assertEquals("", st.currentStable)
    }

    @Test
    fun softPauseTrackerSplitsAtLongestPauseMidpoint() {
        val tracker = SoftPauseTracker(sampleRateHz = 16_000, minPauseMs = 256L)
        // Frame 0..9: speech (1000ms = 32000 bytes)
        var byteOffset = 0
        repeat(10) {
            tracker.onFrame(isQuiet = false, byteOffset, 3200, 100L)
            byteOffset += 3200
        }
        // Short pause 200ms (< 256ms) -> ignored
        repeat(2) {
            tracker.onFrame(isQuiet = true, byteOffset, 3200, 100L)
            byteOffset += 3200
        }
        assertEquals(-1, tracker.bestSplitByte(totalBytes = byteOffset, minLeftBytes = 16_000))

        // Speech 500ms
        repeat(5) {
            tracker.onFrame(isQuiet = false, byteOffset, 3200, 100L)
            byteOffset += 3200
        }
        // Longer pause 400ms (starts at 54400, ends at 67200 -> midpoint 60800)
        val pauseStart = byteOffset
        repeat(4) {
            tracker.onFrame(isQuiet = true, byteOffset, 3200, 100L)
            byteOffset += 3200
        }
        val pauseEnd = byteOffset
        val expectedMid = ((pauseStart + pauseEnd) / 2) and 1.inv()

        // Trailing speech 500ms
        repeat(5) {
            tracker.onFrame(isQuiet = false, byteOffset, 3200, 100L)
            byteOffset += 3200
        }
        assertEquals(expectedMid, tracker.bestSplitByte(totalBytes = byteOffset, minLeftBytes = 16_000))
        // Even if an earlier pause is longer, selecting inside a later tail window chooses the tail pause.
        val earlyPauseMid = expectedMid
        repeat(10) {
            tracker.onFrame(isQuiet = false, byteOffset, 3200, 100L)
            byteOffset += 3200
        }
        val tailPauseStart = byteOffset
        repeat(3) {
            tracker.onFrame(isQuiet = true, byteOffset, 3200, 100L)
            byteOffset += 3200
        }
        val tailPauseMid = ((tailPauseStart + byteOffset) / 2) and 1.inv()
        repeat(2) {
            tracker.onFrame(isQuiet = false, byteOffset, 3200, 100L)
            byteOffset += 3200
        }
        assertEquals(earlyPauseMid, tracker.bestSplitByte(totalBytes = byteOffset, minLeftBytes = 16_000))
        assertEquals(tailPauseMid, tracker.bestSplitByte(totalBytes = byteOffset, minLeftBytes = byteOffset / 2))
        tracker.reset()
        assertEquals(-1, tracker.bestSplitByte(totalBytes = byteOffset, minLeftBytes = 16_000))
    }

    @Test
    fun speakerClustererSupportsHysteresisAutoMergeAndKnownVoices() {
        var nextEmb: FloatArray = floatArrayOf(1f, 0f, 0f, 0f)
        val fakeEmb = object : SpeakerEmbeddingProvider {
            override val isAvailable: Boolean = true
            override fun extractEmbedding(pcm16Bytes: ByteArray, sampleRateHz: Int): FloatArray = nextEmb
            override fun release() = Unit
        }
        val pcm = synthSinePcm(140.0, 400)
        val clusterer = MeetingSpeakerClusterer(
            embeddingProvider = fakeEmb,
            neuralSimilarityThreshold = 0.55f,
            clearlyDifferentThreshold = 0.25f,
            mergeSimilarityThreshold = 0.62f,
        )

        // Seed known voice "张三" -> incoming matching audio resolves to "张三",
        // while unknown speaker starts at "发言人 A".
        clusterer.seedKnownVoices(listOf("张三" to floatArrayOf(1f, 0f, 0f, 0f)))
        nextEmb = floatArrayOf(0.98f, 0.02f, 0f, 0f)
        assertEquals("张三", clusterer.assignSpeaker(pcm))

        // Clearly different (< 0.25 cosine) creates 发言人 A immediately (fast turn detection).
        nextEmb = floatArrayOf(0f, 1f, 0f, 0f)
        assertEquals("发言人 A", clusterer.assignSpeaker(pcm))

        // Gray-zone chunk [0.25, 0.55) against 发言人 A (sim = 0.40): borrowed temporarily, NO new speaker yet!
        nextEmb = floatArrayOf(0f, 0.40f, 0.9165f, 0f)
        assertEquals("发言人 A", clusterer.assignSpeaker(pcm))

        // Second consecutive matching gray-zone chunk opens 发言人 B!
        nextEmb = floatArrayOf(0f, 0.42f, 0.9075f, 0f)
        assertEquals("发言人 B", clusterer.assignSpeaker(pcm))

        // Centroid drift auto-merge: push 发言人 B closer to 发言人 A until cosine >= 0.62
        clusterer.drainPendingMerges()
        nextEmb = floatArrayOf(0f, 0.95f, 0.312f, 0f)
        val mergedLabel = clusterer.assignSpeaker(pcm)
        // Either merged immediately or after one more nudge toward 发言人 A
        assertEquals("发言人 A", mergedLabel)
        val c2 = MeetingSpeakerClusterer(
            embeddingProvider = fakeEmb,
            neuralSimilarityThreshold = 0.55f,
            clearlyDifferentThreshold = 0.25f,
            mergeSimilarityThreshold = 0.62f,
        )
        nextEmb = floatArrayOf(1f, 0f, 0f, 0f)
        assertEquals("发言人 A", c2.assignSpeaker(pcm))
        nextEmb = floatArrayOf(0f, 1f, 0f, 0f)
        assertEquals("发言人 B", c2.assignSpeaker(pcm))
        // Drift A slightly toward B and B slightly toward A (each chunk matches only its own cluster
        // with sim > 0.55, while the two centroids converge past mergeSimilarityThreshold = 0.62).
        var merges = emptyMap<String, String>()
        nextEmb = floatArrayOf(0.86f, 0.51f, 0f, 0f) // sim(A)=0.86, sim(B)=0.51
        repeat(2) {
            c2.assignSpeaker(pcm)
            val m = c2.drainPendingMerges()
            if (m.isNotEmpty()) merges = m
        }
        nextEmb = floatArrayOf(0.45f, 0.893f, 0f, 0f) // sim(B)>0.89, sim(A)<0.60
        repeat(3) {
            c2.assignSpeaker(pcm)
            val m = c2.drainPendingMerges()
            if (m.isNotEmpty()) merges = m
        }
        assertEquals("发言人 A", merges["发言人 B"])
        assertNull(c2.getEmbeddingCentroid("发言人 B"))
        assertTrue(c2.getEmbeddingCentroid("发言人 A") != null)
    }

    @Test
    fun speakerClustererRespectsMaxSpeakersWithKnownVoicesAndProtectsGenderOnGrayZoneBorrow() {
        var nextEmb = floatArrayOf(1f, 0f, 0f, 0f)
        val fakeEmb = object : SpeakerEmbeddingProvider {
            override val isAvailable: Boolean = true
            override fun extractEmbedding(pcm16Bytes: ByteArray, sampleRateHz: Int): FloatArray = nextEmb
            override fun release() = Unit
        }
        val malePcm = synthSinePcm(120.0, 400)
        val femalePcm = synthSinePcm(260.0, 400)
        val clusterer = MeetingSpeakerClusterer(
            maxSpeakers = 2,
            embeddingProvider = fakeEmb,
            neuralSimilarityThreshold = 0.55f,
            clearlyDifferentThreshold = 0.25f,
        )
        clusterer.seedKnownVoices(listOf("已知甲" to floatArrayOf(0f, 0f, 0f, 1f)))

        // Establish 2 non-known speakers (reaches maxSpeakers = 2)
        nextEmb = floatArrayOf(1f, 0f, 0f, 0f)
        assertEquals("发言人 A", clusterer.assignSpeaker(malePcm))
        val genderBeforeBorrow = clusterer.genderForSpeaker("发言人 A")

        // Gray-zone chunk with female pitch borrows 发言人 A without polluting its gender stats
        nextEmb = floatArrayOf(0.40f, 0.9165f, 0f, 0f)
        assertEquals("发言人 A", clusterer.assignSpeaker(femalePcm))
        assertEquals(genderBeforeBorrow, clusterer.genderForSpeaker("发言人 A"))

        // Second matching gray-zone chunk creates 发言人 B (2nd non-known speaker)
        nextEmb = floatArrayOf(0.41f, 0.912f, 0f, 0f)
        assertEquals("发言人 B", clusterer.assignSpeaker(femalePcm))

        // Third gray-zone pair MUST NOT exceed maxSpeakers = 2 even though known voice is present
        nextEmb = floatArrayOf(0.40f, 0f, 0.9165f, 0f)
        clusterer.assignSpeaker(malePcm)
        nextEmb = floatArrayOf(0.41f, 0f, 0.912f, 0f)
        val assigned = clusterer.assignSpeaker(malePcm)
        assertTrue(assigned == "发言人 A" || assigned == "发言人 B")
    }

    private fun synthSinePcm(freqHz: Double, durationMs: Int, sampleRateHz: Int = 16_000): ByteArray {
        val samples = sampleRateHz * durationMs / 1000
        val buf = ByteBuffer.allocate(samples * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until samples) {
            val s = (sin(2.0 * PI * freqHz * i / sampleRateHz) * 12_000.0).toInt().toShort()
            buf.putShort(s)
        }
        return buf.array()
    }
}
