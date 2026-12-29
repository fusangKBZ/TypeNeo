package com.typeneo.ime.meeting

/**
 * Two-reading alphanumeric prefix consensus tracker for flicker-free live ASR partial text.
 *
 * - Ignores shifting punctuation and whitespace while comparing consecutive readings.
 * - Requires [FIRST_HOLD] consecutive readings to agree before committing a new prefix
 *   or accepting a rare start correction.
 * - Grows monotonically until [final] or [reset].
 */
class StableText {
    private var stable: String = ""
    private var stableNorm: String = ""
    private var lastNorm: String = ""
    private var mismatchStreak: Int = 0

    val currentStable: String
        get() = stable

    fun update(reading: String): String {
        val clean = reading.trim()
        if (clean.isEmpty()) return stable

        val norm = alnumOf(clean)
        if (norm.isEmpty()) return stable

        if (lastNorm.isEmpty()) {
            lastNorm = norm
            return stable
        }

        val commonWithPrev = commonPrefixLen(lastNorm, norm)
        lastNorm = norm

        if (stableNorm.isNotEmpty()) {
            val commonWithStable = commonPrefixLen(stableNorm, norm)
            if (commonWithStable < stableNorm.length) {
                mismatchStreak++
                if (mismatchStreak >= FIRST_HOLD && commonWithPrev > 0) {
                    val corrected = prefixUpToAlnumCount(clean, commonWithPrev)
                    stable = corrected
                    stableNorm = norm.substring(0, commonWithPrev)
                    mismatchStreak = 0
                }
                return stable
            }
            mismatchStreak = 0
        }

        if (commonWithPrev > stableNorm.length) {
            stable = prefixUpToAlnumCount(clean, commonWithPrev)
            stableNorm = norm.substring(0, commonWithPrev)
        }
        return stable
    }

    fun final(text: String): String {
        val clean = text.trim()
        reset()
        return clean
    }

    fun reset() {
        stable = ""
        stableNorm = ""
        lastNorm = ""
        mismatchStreak = 0
    }

    private fun alnumOf(text: String): String = buildString(text.length) {
        for (ch in text) {
            if (ch.isLetterOrDigit()) append(ch.lowercaseChar())
        }
    }

    private fun commonPrefixLen(a: String, b: String): Int {
        val lim = minOf(a.length, b.length)
        var i = 0
        while (i < lim && a[i] == b[i]) i++
        return i
    }

    private fun prefixUpToAlnumCount(text: String, count: Int): String {
        if (count <= 0) return ""
        var seen = 0
        for (i in text.indices) {
            if (text[i].isLetterOrDigit()) {
                seen++
                if (seen == count) {
                    return text.substring(0, i + 1).trim()
                }
            }
        }
        return text.trim()
    }

    companion object {
        const val FIRST_HOLD: Int = 2
    }
}
