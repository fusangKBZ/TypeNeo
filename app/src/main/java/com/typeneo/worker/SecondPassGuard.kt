package com.typeneo.worker

/**
 * Pure JVM-testable guard for Two-Pass ASR refinement.
 *
 * Ensures the second-pass offline/refined transcript does not silently truncate speech already
 * shown by the streaming first pass, nor drift unexpectedly into unrelated foreign scripts.
 */
object SecondPassGuard {

    private const val MIN_UNITS_FOR_TRUNCATION_CHECK = 6
    private const val MIN_RETENTION_NUMERATOR = 65
    private const val MIN_RETENTION_DENOMINATOR = 100

    fun chooseFinal(
        streamingPreview: String,
        refinedText: String,
        lockChineseScript: Boolean = true,
    ): String {
        val shown = streamingPreview.trim()
        val refined = refinedText.trim()
        if (refined.isEmpty()) return shown
        if (shown.isEmpty()) return refined

        if (lockChineseScript && containsCjk(shown) && hasUnexpectedForeignScript(refined, shown)) {
            return shown
        }
        if (secondPassLostText(shown, refined)) {
            return shown
        }
        return refined
    }

    fun secondPassLostText(shown: String, second: String): Boolean {
        val shownUnits = countEffectiveSpokenUnits(shown, collapseStutterAndItn = true)
        if (shownUnits < MIN_UNITS_FOR_TRUNCATION_CHECK) return false
        val secondUnits = countEffectiveSpokenUnits(second, collapseStutterAndItn = false)
        return secondUnits * MIN_RETENTION_DENOMINATOR < shownUnits * MIN_RETENTION_NUMERATOR
    }

    fun hasUnexpectedForeignScript(text: String): Boolean =
        hasUnexpectedForeignScript(text = text, allowedReference = "")

    fun hasUnexpectedForeignScript(text: String, allowedReference: String): Boolean {
        if (text.isEmpty()) return false
        val allowedMask = scriptMask(allowedReference)
        val candidateMask = scriptMask(text)
        return (candidateMask and allowedMask.inv()) != 0
    }

    private fun containsCjk(text: String): Boolean = text.any { ch ->
        val code = ch.code
        code in 0x4E00..0x9FFF || code in 0x3400..0x4DBF
    }

    private fun scriptMask(text: String): Int {
        var mask = 0
        for (ch in text) {
            val code = ch.code
            when {
                code in 0x3040..0x309F || code in 0x30A0..0x30FF || code in 0x31F0..0x31FF || code in 0xFF66..0xFF9F ->
                    mask = mask or SCRIPT_KANA
                code in 0xAC00..0xD7AF || code in 0x1100..0x11FF || code in 0x3130..0x318F ->
                    mask = mask or SCRIPT_HANGUL
                code in 0x0400..0x04FF ->
                    mask = mask or SCRIPT_CYRILLIC
                code in 0x0600..0x06FF || code in 0x0750..0x077F || code in 0x08A0..0x08FF ->
                    mask = mask or SCRIPT_ARABIC
                code in 0x0590..0x05FF ->
                    mask = mask or SCRIPT_HEBREW
                code in 0x0E00..0x0E7F ->
                    mask = mask or SCRIPT_THAI
                code in 0x0900..0x097F ->
                    mask = mask or SCRIPT_DEVANAGARI
            }
        }
        return mask
    }

    private fun countEffectiveSpokenUnits(text: String, collapseStutterAndItn: Boolean): Int {
        if (text.isEmpty()) return 0
        val normalized = if (collapseStutterAndItn) {
            collapseStutter(compactChineseNumerals(text))
        } else {
            text
        }
        var count = 0
        for (ch in normalized) {
            if (ch.isLetterOrDigit()) count++
        }
        return count
    }

    private fun collapseStutter(text: String): String {
        val out = StringBuilder(text.length)
        var prev: Char? = null
        for (ch in text) {
            if (ch.isLetterOrDigit()) {
                val lower = ch.lowercaseChar()
                if (lower == prev && !ch.isDigit()) {
                    continue
                }
                prev = lower
            } else {
                prev = null
            }
            out.append(ch)
        }
        return out.toString()
    }

    /**
     * Compacts Chinese numeral expressions into an estimated digit-width equivalent so ITN
     * conversions like "两千零二十六" (6 chars) -> "2026" (4 digits) or "百分之五十" -> "50%"
     * do not trigger false truncation rejections.
     */
    private fun compactChineseNumerals(text: String): String {
        val stripped = text
            .replace("百分之", "")
            .replace("千分之", "")
        val out = StringBuilder(stripped.length)
        var i = 0
        while (i < stripped.length) {
            if (isChineseNumeralChar(stripped[i])) {
                val start = i
                while (i < stripped.length && isChineseNumeralChar(stripped[i])) {
                    i++
                }
                val run = stripped.substring(start, i)
                val compactLen = estimateCompactChineseNumeralUnits(run)
                repeat(compactLen) { out.append('0') }
            } else {
                out.append(stripped[i])
                i++
            }
        }
        return out.toString()
    }

    private fun isChineseNumeralChar(ch: Char): Boolean = when (ch) {
        '零', '〇', '一', '二', '两', '三', '四', '五', '六', '七', '八', '九',
        '十', '百', '千', '万', '亿', '点',
        -> true
        else -> false
    }

    private fun estimateCompactChineseNumeralUnits(run: String): Int {
        val dotIdx = run.indexOf('点')
        if (dotIdx in 1 until run.lastIndex) {
            val intPart = run.substring(0, dotIdx)
            val fracPart = run.substring(dotIdx + 1)
            return estimateIntegerChineseNumeralUnits(intPart) + estimateIntegerChineseNumeralUnits(fracPart)
        }
        return estimateIntegerChineseNumeralUnits(run)
    }

    private fun estimateIntegerChineseNumeralUnits(run: String): Int {
        if (run.isEmpty()) return 0
        val hasMultiplier = run.any { it == '十' || it == '百' || it == '千' || it == '万' || it == '亿' }
        if (!hasMultiplier) {
            return run.length
        }
        var total = 0L
        var section = 0L
        var currentDigit = -1L
        var valid = true
        for (ch in run) {
            when (ch) {
                '零', '〇' -> currentDigit = 0L
                '一' -> currentDigit = 1L
                '二', '两' -> currentDigit = 2L
                '三' -> currentDigit = 3L
                '四' -> currentDigit = 4L
                '五' -> currentDigit = 5L
                '六' -> currentDigit = 6L
                '七' -> currentDigit = 7L
                '八' -> currentDigit = 8L
                '九' -> currentDigit = 9L
                '十' -> {
                    val v = if (currentDigit <= 0L) 1L else currentDigit
                    section += v * 10L
                    currentDigit = -1L
                }
                '百' -> {
                    val v = if (currentDigit <= 0L) 1L else currentDigit
                    section += v * 100L
                    currentDigit = -1L
                }
                '千' -> {
                    val v = if (currentDigit <= 0L) 1L else currentDigit
                    section += v * 1_000L
                    currentDigit = -1L
                }
                '万' -> {
                    if (currentDigit > 0L) section += currentDigit
                    total += (if (section == 0L) 1L else section) * 10_000L
                    section = 0L
                    currentDigit = -1L
                }
                '亿' -> {
                    if (currentDigit > 0L) section += currentDigit
                    total += (if (section == 0L) 1L else section) * 100_000_000L
                    section = 0L
                    currentDigit = -1L
                }
                else -> valid = false
            }
        }
        if (currentDigit > 0L) section += currentDigit
        total += section
        if (!valid || total <= 0L) return run.length
        val digits = total.toString().length
        return minOf(run.length, digits)
    }

    private const val SCRIPT_KANA = 1 shl 0
    private const val SCRIPT_HANGUL = 1 shl 1
    private const val SCRIPT_CYRILLIC = 1 shl 2
    private const val SCRIPT_ARABIC = 1 shl 3
    private const val SCRIPT_HEBREW = 1 shl 4
    private const val SCRIPT_THAI = 1 shl 5
    private const val SCRIPT_DEVANAGARI = 1 shl 6
}
