package com.typeneo.ime.voice

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MicSessionArbiterTest {
    @Test
    fun pausesAndResumesMeetingOnlyWhenMeetingWasActivelyListening() {
        var meetingListening = true
        var pauseCalls = 0
        var resumeCalls = 0
        val arbiter = MicSessionArbiter(
            isMeetingActivelyListening = { meetingListening },
            pauseMeetingForDictation = {
                pauseCalls++
                meetingListening = false
            },
            resumeMeetingAfterDictation = {
                resumeCalls++
                meetingListening = true
            },
        )

        assertTrue(arbiter.onDictationStart())
        assertTrue(arbiter.isHeldForDictation())
        assertEquals(1, pauseCalls)
        assertFalse(meetingListening)

        // Duplicate start is ignored
        assertFalse(arbiter.onDictationStart())
        assertEquals(1, pauseCalls)

        // Ending dictation auto-resumes meeting
        assertTrue(arbiter.onDictationEnd())
        assertFalse(arbiter.isHeldForDictation())
        assertEquals(1, resumeCalls)
        assertTrue(meetingListening)

        // Duplicate end is a no-op
        assertFalse(arbiter.onDictationEnd())
        assertEquals(1, resumeCalls)
    }

    @Test
    fun doesNotResumeWhenMeetingWasPausedOrUserCancelledDuringDictation() {
        var meetingListening = false
        var pauseCalls = 0
        var resumeCalls = 0
        val arbiter = MicSessionArbiter(
            isMeetingActivelyListening = { meetingListening },
            pauseMeetingForDictation = { pauseCalls++ },
            resumeMeetingAfterDictation = { resumeCalls++ },
        )

        assertFalse(arbiter.onDictationStart())
        assertFalse(arbiter.onDictationEnd())
        assertEquals(0, pauseCalls)
        assertEquals(0, resumeCalls)

        // User manually pauses/stops meeting while held for dictation -> clears held flag
        meetingListening = true
        assertTrue(arbiter.onDictationStart())
        assertEquals(1, pauseCalls)
        arbiter.clearHeldForDictation()
        assertFalse(arbiter.isHeldForDictation())
        assertFalse(arbiter.onDictationEnd())
        assertEquals(0, resumeCalls)
    }

    @Test
    fun concurrentStartEndNeverLeavesMeetingStuckPaused() {
        val paused = java.util.concurrent.atomic.AtomicBoolean(false)
        val arbiter = MicSessionArbiter(
            isMeetingActivelyListening = { !paused.get() },
            pauseMeetingForDictation = { paused.set(true) },
            resumeMeetingAfterDictation = { paused.set(false) },
        )
        repeat(200) {
            val t1 = Thread {
                arbiter.onDictationStart()
                Thread.yield()
                arbiter.onDictationEnd()
            }
            val t2 = Thread {
                arbiter.onDictationStart()
                Thread.yield()
                arbiter.onDictationEnd()
            }
            t1.start(); t2.start()
            t1.join(); t2.join()
            // After both threads complete start+end pairs, meeting MUST be listening again.
            assertFalse(paused.get())
            assertFalse(arbiter.isHeldForDictation())
        }
    }
}
