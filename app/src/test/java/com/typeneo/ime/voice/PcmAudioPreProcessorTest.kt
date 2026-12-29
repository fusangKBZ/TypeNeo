package com.typeneo.ime.voice

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class PcmAudioPreProcessorTest {

    @Test
    fun normalizePcm16Le_emptyAndSilenceAndLoudAudioAreZeroCopy() {
        val empty = ByteArray(0)
        assertSame(empty, PcmAudioPreProcessor.normalizePcm16Le(empty))

        val silence = pcmFromSamples(ShortArray(1600) { 0 })
        assertSame(silence, PcmAudioPreProcessor.normalizePcm16Le(silence, whisperMode = false))

        val tinyHiss = pcmFromSamples(ShortArray(1600) { if (it % 2 == 0) 150 else -150 })
        assertSame(tinyHiss, PcmAudioPreProcessor.normalizePcm16Le(tinyHiss, whisperMode = false))

        val alreadyLoud = pcmFromSamples(ShortArray(1600) { if (it % 2 == 0) 20_000 else -20_000 })
        assertSame(alreadyLoud, PcmAudioPreProcessor.normalizePcm16Le(alreadyLoud, whisperMode = false))
    }

    @Test
    fun normalizePcm16Le_boostsNormalQuietAndWhisperSpeechWithinGainCaps() {
        // Normal mode quiet speech (peak 1500 -> capped by 6.0x -> ~9000)
        val quietNormal = pcmFromSamples(ShortArray(2000) { if (it % 2 == 0) 1_500 else -1_500 })
        val boostedNormal = PcmAudioPreProcessor.normalizePcm16Le(quietNormal, whisperMode = false)
        assertEquals(9_000, peakOf(boostedNormal))

        // Normal mode moderate quiet speech (peak 4000 -> gain 4.625 -> ~18500)
        val modNormal = pcmFromSamples(ShortArray(2000) { if (it % 2 == 0) 4_000 else -4_000 })
        val boostedMod = PcmAudioPreProcessor.normalizePcm16Le(modNormal, whisperMode = false)
        val modPeak = peakOf(boostedMod)
        assertTrue("Expected peak near 18500, got $modPeak", modPeak in 18_450..18_550)

        // Whisper mode boosts sub-220 speech up to 9.0x
        val whisper = pcmFromSamples(ShortArray(2000) { if (it % 2 == 0) 120 else -120 })
        assertSame("Normal mode ignores peak < 220", whisper, PcmAudioPreProcessor.normalizePcm16Le(whisper, whisperMode = false))
        val boostedWhisper = PcmAudioPreProcessor.normalizePcm16Le(whisper, whisperMode = true)
        assertEquals(1_080, peakOf(boostedWhisper))

        // Whisper mode gain capped at 9.0x
        val whisperMid = pcmFromSamples(ShortArray(2000) { if (it % 2 == 0) 1_000 else -1_000 })
        val boostedWhisperMid = PcmAudioPreProcessor.normalizePcm16Le(whisperMid, whisperMode = true)
        assertEquals(9_000, peakOf(boostedWhisperMid))
    }

    @Test
    fun normalizePcm16Le_ignoresEdgeTapClicksViaInteriorPeakAndSoftClipsSpikes() {
        // 1 second @ 16kHz (> 0.5s so first/last 100ms = 1600 samples are trimmed)
        val samples = ShortArray(16_000) { 1_000 }
        // Tap clicks at start (sample 10) and end (sample 15990)
        samples[10] = 30_000
        samples[15_990] = -30_000

        val out = PcmAudioPreProcessor.normalizePcm16Le(pcmFromSamples(samples), sampleRateHz = 16_000, whisperMode = false)
        // Interior sample (peak 1000) boosted by 6.0x -> 6000
        assertEquals(6_000, abs(sampleAt(out, 8_000)))
        // Start tap spike soft-limited instead of overflowing or hard-clipping
        val expectedKnee = (22_000.0 + (30_000.0 * 6.0 - 22_000.0) * 0.35).coerceAtMost(32_767.0).toInt()
        assertEquals(expectedKnee, abs(sampleAt(out, 10)))
    }

    @Test
    fun normalizePcm16Le_handlesOddTrailingByteSafely() {
        val raw = pcmFromSamples(ShortArray(200) { 1_000 })
        val odd = raw + byteArrayOf(0x5A)
        val out = PcmAudioPreProcessor.normalizePcm16Le(odd, whisperMode = false)
        assertEquals(odd.size, out.size)
        assertEquals(0x5A.toByte(), out.last())
        assertEquals(6_000, abs(sampleAt(out, 0)))
    }

    @Test
    fun boostLivePcm16Le_gatesHissBoostsQuietAndSoftLimitsLoudBursts() {
        // Noise floor (peak 60 < 80) -> untouched
        val hiss = pcmFromSamples(ShortArray(320) { if (it % 2 == 0) 60 else -60 })
        assertSame(hiss, PcmAudioPreProcessor.boostLivePcm16Le(hiss))

        // Quiet speech (peak 1000 -> 3.8x -> 3800)
        val quiet = pcmFromSamples(ShortArray(320) { if (it % 2 == 0) 1_000 else -1_000 })
        val boostedQuiet = PcmAudioPreProcessor.boostLivePcm16Le(quiet)
        assertEquals(3_800, peakOf(boostedQuiet))

        // Loud burst (peak 10000 -> 38000 -> soft-knee 22000 + (38000-22000)*0.35 = 27600)
        val loud = pcmFromSamples(ShortArray(320) { if (it % 2 == 0) 10_000 else -10_000 })
        val boostedLoud = PcmAudioPreProcessor.boostLivePcm16Le(loud)
        assertEquals(27_600, peakOf(boostedLoud))
    }

    @Test
    fun adaptiveSpeechVad_detectsSoftSpeechAdaptsToNoiseAndDrainsPreRoll() {
        // 1) Whisper mode detects rms ~0.003 on 2 consecutive frames
        val whisperVad = AdaptiveSpeechVad(sampleRateHz = 16_000, preRollMs = 160, whisperModeProvider = { true })
        val silentFrame = constantRmsFrame(samples = 1600, amplitude = 10) // 100ms
        val softWhisperFrame = constantRmsFrame(samples = 1600, amplitude = 100) // rms ~0.00305
        assertFalse(whisperVad.processFrame(silentFrame))
        assertFalse("First borderline frame waits for confirmation", whisperVad.processFrame(softWhisperFrame))
        assertTrue("Second consecutive soft whisper frame triggers onset", whisperVad.processFrame(softWhisperFrame))
        val whisperPreRoll = whisperVad.drainPreRoll()
        assertEquals("Pre-roll must be capped to 160ms (5120 bytes)", 5_120, whisperPreRoll.size)
        // Tail of pre-roll contains the first borderline frame (amplitude 100)
        assertEquals(100, abs(sampleAt(whisperPreRoll, whisperPreRoll.size / 2 - 1)))

        // 2) Normal mode detects rms ~0.007 on 2 consecutive frames
        val normalVad = AdaptiveSpeechVad(sampleRateHz = 16_000, preRollMs = 160, whisperModeProvider = { false })
        val softNormalFrame = constantRmsFrame(samples = 1600, amplitude = 230) // rms ~0.00702
        assertFalse(normalVad.processFrame(silentFrame))
        assertFalse(normalVad.processFrame(softNormalFrame))
        assertTrue(normalVad.processFrame(softNormalFrame))
        normalVad.reset()
        assertEquals(0, normalVad.drainPreRoll().size)

        // 3) Adapts to higher ambient noise floor without false triggering
        val noisyVad = AdaptiveSpeechVad(sampleRateHz = 16_000, preRollMs = 160, whisperModeProvider = { false })
        val ambientFrame = constantRmsFrame(samples = 1600, amplitude = 160) // rms ~0.00488 < 0.0055
        repeat(25) {
            assertFalse(noisyVad.processFrame(ambientFrame))
        }
        assertTrue("Noise floor must adapt upward", noisyVad.currentNoiseFloor > 0.004f)
        assertTrue("Onset threshold must rise above 0.008f", noisyVad.currentOnsetThreshold > 0.008f)
        assertFalse("Moderate bump ~0.007 must not false-trigger in noisy room", noisyVad.processFrame(softNormalFrame))
    }

    private fun pcmFromSamples(samples: ShortArray): ByteArray {
        val out = ByteArray(samples.size * 2)
        for (i in samples.indices) {
            val v = samples[i].toInt()
            out[i * 2] = (v and 0xFF).toByte()
            out[i * 2 + 1] = ((v shr 8) and 0xFF).toByte()
        }
        return out
    }

    private fun constantRmsFrame(samples: Int, amplitude: Int): ByteArray =
        pcmFromSamples(ShortArray(samples) { if (it % 2 == 0) amplitude.toShort() else (-amplitude).toShort() })

    private fun sampleAt(bytes: ByteArray, index: Int): Int {
        val lo = bytes[index * 2].toInt() and 0xFF
        val hi = bytes[index * 2 + 1].toInt()
        return ((hi shl 8) or lo).toShort().toInt()
    }

    private fun peakOf(bytes: ByteArray): Int {
        var peak = 0
        for (i in 0 until bytes.size / 2) {
            val v = abs(sampleAt(bytes, i))
            if (v > peak) peak = v
        }
        return peak
    }

    @Test
    fun speechLiftDetectsBurstAboveFloorAndIgnoresFlatNoiseOrSingleClick() {
        // 1) Constant low noise floor -> lift ~ 0 dB
        val flatNoise = constantRmsFrame(samples = 512 * 20, amplitude = 200)
        assertTrue("flat noise should have ~0 dB lift", SpeechLift.measureLiftDb(flatNoise) < 3f)
        assertFalse(SpeechLift.hasSpeechLift(flatNoise))

        // 2) Single 32ms click spike in 20 frames -> smoothed over 9-frame window stays below threshold
        val click = ShortArray(512 * 20) { 100 }
        for (i in 0 until 512) click[512 * 10 + i] = 2000
        assertFalse(SpeechLift.hasSpeechLift(pcmFromSamples(click)))

        // 3) 9-frame (~0.3s) speech burst 35+ dB above floor -> detected cleanly!
        val burst = ShortArray(512 * 24) { if (it % 2 == 0) 60 else -60 }
        for (i in (512 * 10) until (512 * 19)) {
            burst[i] = if (i % 2 == 0) 6000 else -6000
        }
        val liftDb = SpeechLift.measureLiftDb(pcmFromSamples(burst))
        assertTrue("expected speech burst lift >= 27 dB, got $liftDb", liftDb >= SpeechLift.SPEECH_LIFT_DB)
        assertTrue(SpeechLift.hasSpeechLift(pcmFromSamples(burst)))

        // 4) Too-short buffer returns 0 dB safely
        assertEquals(0f, SpeechLift.measureLiftDb(ByteArray(100)), 1e-4f)
    }
}
