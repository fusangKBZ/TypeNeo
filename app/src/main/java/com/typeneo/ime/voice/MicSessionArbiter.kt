package com.typeneo.ime.voice

/**
 * Coordinates exclusive microphone ownership between keyboard voice dictation and the
 * meeting recorder.
 *
 * When keyboard dictation starts while the meeting recorder is actively listening, the meeting
 * session is paused (`heldForDictation = true`) and automatically resumed once dictation ends.
 */
class MicSessionArbiter(
    private val isMeetingActivelyListening: () -> Boolean,
    private val pauseMeetingForDictation: () -> Unit,
    private val resumeMeetingAfterDictation: () -> Unit,
) {
    private val stateLock = Any()
    private val transitionLock = Any()
    private var dictationActive: Boolean = false
    private var heldForDictation: Boolean = false

    fun onDictationStart(): Boolean = synchronized(transitionLock) {
        val shouldPause = synchronized(stateLock) {
            if (dictationActive) return@synchronized false
            dictationActive = true
            val listening = isMeetingActivelyListening()
            if (listening) {
                heldForDictation = true
            }
            listening
        }
        if (shouldPause) {
            pauseMeetingForDictation()
        }
        shouldPause
    }

    fun onDictationEnd(): Boolean = synchronized(transitionLock) {
        val shouldResume = synchronized(stateLock) {
            dictationActive = false
            val resume = heldForDictation
            heldForDictation = false
            resume
        }
        if (shouldResume) {
            resumeMeetingAfterDictation()
        }
        shouldResume
    }

    fun isHeldForDictation(): Boolean = synchronized(stateLock) { heldForDictation }

    fun clearHeldForDictation() {
        synchronized(stateLock) {
            heldForDictation = false
        }
    }
}
