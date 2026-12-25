package com.typeneo.ai

import com.typeneo.contracts.PrivacySanitizerPort
import com.typeneo.contracts.RedactionEntry
import com.typeneo.contracts.RedactionRuleKind
import com.typeneo.contracts.SanitizedPayload

/**
 * Deterministic, linear-time (zero catastrophic regex backtracking) privacy sanitizer.
 *
 * Mandatory rules (always applied regardless of [enabledOptionalRules]):
 * - [RedactionRuleKind.API_KEY]
 * - [RedactionRuleKind.ID_CARD] (18-digit GB 11643 Mod 11-2 check with province & date validation)
 * - [RedactionRuleKind.BANK_CARD] (13-19 digits, optional 4-digit/space/hyphen grouping, Luhn check)
 * - [RedactionRuleKind.PHONE] (Mainland China mobile with optional +86/86 & separators, landline 0xxx-xxxxxxx)
 *
 * Optional rules:
 * - [RedactionRuleKind.EMAIL]
 */
class PrivacySanitizer : PrivacySanitizerPort {

    private data class CandidateSpan(
        val start: Int,
        val end: Int,
        val kind: RedactionRuleKind,
        val priority: Int,
    )

    override fun sanitize(
        rawText: String,
        enabledOptionalRules: Set<RedactionRuleKind>,
    ): SanitizedPayload {
        if (rawText.isEmpty()) {
            return SanitizedPayload(
                sanitizedText = "",
                redactions = emptyList(),
                disclaimer = DISCLAIMER,
            )
        }

        val candidates = mutableListOf<CandidateSpan>()
        scanApiKeys(rawText, candidates)
        if (RedactionRuleKind.EMAIL in enabledOptionalRules) {
            scanEmails(rawText, candidates)
        }
        scanIdCards(rawText, candidates)
        scanBankCards(rawText, candidates)
        scanPhones(rawText, candidates)

        if (candidates.isEmpty()) {
            return SanitizedPayload(
                sanitizedText = rawText,
                redactions = emptyList(),
                disclaimer = DISCLAIMER,
            )
        }

        // Resolve overlaps deterministically: higher priority wins, then longer span, then earlier start.
        candidates.sortWith(
            compareByDescending<CandidateSpan> { it.priority }
                .thenByDescending { it.end - it.start }
                .thenBy { it.start },
        )

        val accepted = mutableListOf<CandidateSpan>()
        for (c in candidates) {
            if (accepted.none { spansOverlap(it.start, it.end, c.start, c.end) }) {
                accepted.add(c)
            }
        }
        accepted.sortBy { it.start }

        // Assign deterministic 1-based placeholders, reusing the same placeholder for identical values.
        val counters = IntArray(RedactionRuleKind.entries.size)
        val valueToPlaceholder = HashMap<Pair<RedactionRuleKind, String>, String>()
        val entries = mutableListOf<RedactionEntry>()
        val sb = StringBuilder(rawText.length + accepted.size * 12)
        var cursor = 0

        for (span in accepted) {
            if (span.start > cursor) {
                sb.append(rawText, cursor, span.start)
            }
            val original = rawText.substring(span.start, span.end)
            val key = span.kind to original
            val placeholder = valueToPlaceholder.getOrPut(key) {
                val ordinal = ++counters[span.kind.ordinal]
                val ph = "[${span.kind.name}_$ordinal]"
                entries.add(RedactionEntry(placeholder = ph, original = original, kind = span.kind))
                ph
            }
            sb.append(placeholder)
            cursor = span.end
        }
        if (cursor < rawText.length) {
            sb.append(rawText, cursor, rawText.length)
        }

        return SanitizedPayload(
            sanitizedText = sb.toString(),
            redactions = entries,
            disclaimer = DISCLAIMER,
        )
    }

    override fun restore(text: String, redactions: List<RedactionEntry>): String {
        if (text.isEmpty() || redactions.isEmpty()) return text
        val map = HashMap<String, String>(redactions.size * 2)
        for (entry in redactions) {
            map[entry.placeholder] = entry.original
        }
        val sb = StringBuilder(text.length)
        var i = 0
        val n = text.length
        while (i < n) {
            val ch = text[i]
            if (ch == '[') {
                val close = text.indexOf(']', i + 1)
                if (close > i + 1 && close - i <= MAX_PLACEHOLDER_LEN) {
                    val token = text.substring(i, close + 1)
                    val restored = map[token]
                    if (restored != null) {
                        sb.append(restored)
                        i = close + 1
                        continue
                    }
                }
            }
            sb.append(ch)
            i++
        }
        return sb.toString()
    }

    // ==================== Linear-time Scanners ====================

    private fun scanApiKeys(text: String, out: MutableList<CandidateSpan>) {
        val n = text.length
        var i = 0
        while (i < n) {
            val ch = text[i]
            if (i > 0 && isAsciiAlnumOrUnderscore(text[i - 1]) && text[i - 1] != ' ') {
                i++
                continue
            }
            val matchedEnd = when (ch) {
                's' -> matchPrefixedToken(text, i, "sk-", 16, ::isKeyBodyChar)
                    .maxOrNullZero(matchPrefixedToken(text, i, "sk_live_", 16, ::isAsciiAlnumOrUnderscore))
                    .maxOrNullZero(matchPrefixedToken(text, i, "sk_test_", 16, ::isAsciiAlnumOrUnderscore))
                'p' -> matchPrefixedToken(text, i, "pk_live_", 16, ::isAsciiAlnumOrUnderscore)
                'r' -> matchPrefixedToken(text, i, "rk_live_", 16, ::isAsciiAlnumOrUnderscore)
                'g' -> matchPrefixedToken(text, i, "ghp_", 20, ::isAsciiAlnum)
                    .maxOrNullZero(matchPrefixedToken(text, i, "gho_", 20, ::isAsciiAlnum))
                    .maxOrNullZero(matchPrefixedToken(text, i, "ghu_", 20, ::isAsciiAlnum))
                    .maxOrNullZero(matchPrefixedToken(text, i, "ghs_", 20, ::isAsciiAlnum))
                    .maxOrNullZero(matchPrefixedToken(text, i, "ghr_", 20, ::isAsciiAlnum))
                    .maxOrNullZero(matchPrefixedToken(text, i, "github_pat_", 20, ::isAsciiAlnumOrUnderscore))
                    .maxOrNullZero(matchPrefixedToken(text, i, "glpat-", 20, ::isKeyBodyChar))
                'A' -> matchExactPrefixedToken(text, i, "AKIA", 16, ::isAsciiUpperOrDigit)
                    .maxOrNullZero(matchExactPrefixedToken(text, i, "AIza", 35, ::isKeyBodyChar))
                'x' -> matchSlackToken(text, i)
                'h' -> matchPrefixedToken(text, i, "hf_", 20, ::isAsciiAlnum)
                'e' -> matchJwt(text, i)
                else -> -1
            }
            if (matchedEnd > i) {
                out.add(CandidateSpan(i, matchedEnd, RedactionRuleKind.API_KEY, PRIORITY_API_KEY))
                i = matchedEnd
            } else {
                i++
            }
        }
    }

    private fun matchPrefixedToken(
        text: String,
        start: Int,
        prefix: String,
        minBodyLen: Int,
        bodyPredicate: (Char) -> Boolean,
    ): Int {
        if (!text.regionMatches(start, prefix, 0, prefix.length, ignoreCase = false)) return -1
        var p = start + prefix.length
        val n = text.length
        while (p < n && bodyPredicate(text[p])) {
            p++
        }
        val bodyLen = p - (start + prefix.length)
        if (bodyLen < minBodyLen) return -1
        return p
    }

    private fun matchExactPrefixedToken(
        text: String,
        start: Int,
        prefix: String,
        exactBodyLen: Int,
        bodyPredicate: (Char) -> Boolean,
    ): Int {
        if (!text.regionMatches(start, prefix, 0, prefix.length, ignoreCase = false)) return -1
        val bodyStart = start + prefix.length
        val bodyEnd = bodyStart + exactBodyLen
        if (bodyEnd > text.length) return -1
        for (p in bodyStart until bodyEnd) {
            if (!bodyPredicate(text[p])) return -1
        }
        if (bodyEnd < text.length && isAsciiAlnumOrUnderscore(text[bodyEnd])) return -1
        return bodyEnd
    }

    private fun matchSlackToken(text: String, start: Int): Int {
        val prefixes = arrayOf("xoxb-", "xoxp-", "xoxa-", "xoxr-", "xoxs-")
        for (prefix in prefixes) {
            val end = matchPrefixedToken(text, start, prefix, 10, ::isAsciiAlnumOrHyphen)
            if (end > start) return end
        }
        return -1
    }

    private fun matchJwt(text: String, start: Int): Int {
        if (!text.regionMatches(start, "eyJ", 0, 3, ignoreCase = false)) return -1
        val n = text.length
        var p = start
        var dot1 = -1
        var dot2 = -1
        while (p < n) {
            val c = text[p]
            if (c == '.') {
                if (dot1 == -1) {
                    dot1 = p
                } else if (dot2 == -1) {
                    dot2 = p
                } else {
                    break
                }
            } else if (!isKeyBodyChar(c)) {
                break
            }
            p++
        }
        if (dot1 <= start + 5 || dot2 <= dot1 + 5 || p - dot2 <= 5) return -1
        if (p - start < 36) return -1
        if (!text.regionMatches(dot1 + 1, "eyJ", 0, 3, ignoreCase = false)) return -1
        return p
    }

    private fun scanEmails(text: String, out: MutableList<CandidateSpan>) {
        val n = text.length
        var at = text.indexOf('@', 0)
        while (at != -1) {
            // Scan left up to MAX_EMAIL_LOCAL_LEN chars
            var left = at
            val minLeft = (at - MAX_EMAIL_LOCAL_LEN).coerceAtLeast(0)
            while (left > minLeft && isEmailLocalChar(text[left - 1])) {
                left--
            }
            // Trim leading dots from local part
            while (left < at && text[left] == '.') {
                left++
            }
            val localLen = at - left
            val localValid = localLen in 1..MAX_EMAIL_LOCAL_LEN &&
                text[at - 1] != '.' &&
                !hasConsecutiveDots(text, left, at) &&
                (left == 0 || !isEmailLocalChar(text[left - 1]))

            if (localValid) {
                var right = at + 1
                val maxRight = (right + MAX_EMAIL_DOMAIN_LEN).coerceAtMost(n)
                while (right < maxRight && isEmailDomainChar(text[right])) {
                    right++
                }
                while (right > at + 1 && text[right - 1] == '.') {
                    right--
                }
                val domain = if (right > at + 1) text.substring(at + 1, right) else ""
                if (isValidEmailDomain(domain)) {
                    out.add(CandidateSpan(left, right, RedactionRuleKind.EMAIL, PRIORITY_EMAIL))
                    at = text.indexOf('@', right)
                    continue
                }
            }
            at = text.indexOf('@', at + 1)
        }
    }

    private fun isValidEmailDomain(domain: String): Boolean {
        if (domain.length < 4 || domain.length > MAX_EMAIL_DOMAIN_LEN) return false
        if (domain.startsWith('.') || domain.endsWith('.')) return false
        val labels = domain.split('.')
        if (labels.size < 2) return false
        for (i in labels.indices) {
            val label = labels[i]
            if (label.isEmpty() || label.length > 63) return false
            if (label.startsWith('-') || label.endsWith('-')) return false
            if (i == labels.lastIndex) {
                if (label.length < 2) return false
                for (c in label) {
                    if (!isAsciiLetter(c)) return false
                }
            }
        }
        return true
    }

    private fun scanIdCards(text: String, out: MutableList<CandidateSpan>) {
        val n = text.length
        var i = 0
        while (i < n) {
            if (!isAsciiAlnum(text[i])) {
                i++
                continue
            }
            val runStart = i
            while (i < n && isAsciiAlnum(text[i])) {
                i++
            }
            val runEnd = i
            if (runEnd - runStart != 18) continue

            var digitsOk = true
            for (k in 0 until 17) {
                if (!isAsciiDigit(text[runStart + k])) {
                    digitsOk = false
                    break
                }
            }
            val last = text[runStart + 17]
            if (digitsOk && (isAsciiDigit(last) || last == 'X' || last == 'x')) {
                val id = text.substring(runStart, runEnd)
                if (isValidChineseIdCard18(id)) {
                    out.add(CandidateSpan(runStart, runEnd, RedactionRuleKind.ID_CARD, PRIORITY_ID_CARD))
                }
            }
        }
    }

    private fun scanBankCards(text: String, out: MutableList<CandidateSpan>) {
        val n = text.length
        var i = 0
        while (i < n) {
            if (!isAsciiDigit(text[i])) {
                i++
                continue
            }
            if (i > 0 && isAsciiAlnum(text[i - 1])) {
                i++
                continue
            }
            // Collect a contiguous digit sequence allowing single space or hyphen separators between digit groups.
            var p = i
            val digits = StringBuilder(24)
            var sawSeparator = false
            var lastSep = '\u0000'
            var lastValidEnd = -1
            while (p < n) {
                val c = text[p]
                if (isAsciiDigit(c)) {
                    digits.append(c)
                    p++
                    lastValidEnd = p
                    if (digits.length > 20) break
                } else if ((c == ' ' || c == '-') && p + 1 < n && isAsciiDigit(text[p + 1])) {
                    // Enforce consistent separator when grouped, and reject groups shorter than 3 digits
                    // to avoid matching phone numbers like "+86 138 0013 8000" or dates.
                    if (lastSep != '\u0000' && lastSep != c) break
                    lastSep = c
                    sawSeparator = true
                    p++
                } else {
                    break
                }
            }

            val digitLen = digits.length
            val end = lastValidEnd
            val nextBlocked = end in 1 until n && isAsciiAlnum(text[end])
            if (!nextBlocked && digitLen in 13..19) {
                val digitStr = digits.toString()
                val rawSpan = text.substring(i, end)
                val looksLikeGroupedCard = !sawSeparator || hasValidBankCardGrouping(rawSpan)
                if (looksLikeGroupedCard && passesLuhn(digitStr) && !isLikelyCountryPrefixedMobile(rawSpan, digitStr)) {
                    out.add(CandidateSpan(i, end, RedactionRuleKind.BANK_CARD, PRIORITY_BANK_CARD))
                    i = end
                    continue
                }
            }
            // Advance past the entire non-card contiguous digit run if it was unseparated and > 19 digits.
            if (!sawSeparator && digitLen > 19) {
                while (p < n && isAsciiDigit(text[p])) p++
                i = p
            } else {
                i = if (end > i) end else i + 1
            }
        }
    }

    private fun hasValidBankCardGrouping(span: String): Boolean {
        val groups = span.split(' ', '-')
        if (groups.size < 2) return true
        // Standard card groupings: 4-4-4-4, 4-4-4-4-3, 4-6-5 (Amex), 6-10..13 (UnionPay)
        if (groups.all { it.length in 3..6 }) {
            // Disallow 2-digit prefix like "86-138-0013-8000"
            return groups[0].length >= 4
        }
        return groups.size == 2 && groups[0].length in 4..8 && groups[1].length >= 6
    }

    private fun isLikelyCountryPrefixedMobile(rawSpan: String, digits: String): Boolean {
        return digits.length == 13 &&
            digits.startsWith("861") &&
            digits[3] in '3'..'9' &&
            (rawSpan.contains(' ') || rawSpan.contains('-'))
    }

    private fun scanPhones(text: String, out: MutableList<CandidateSpan>) {
        val n = text.length
        var i = 0
        while (i < n) {
            val c = text[i]
            if (c != '+' && !isAsciiDigit(c)) {
                i++
                continue
            }
            if (i > 0 && isAsciiAlnum(text[i - 1])) {
                i++
                continue
            }

            val mobileEnd = tryMatchChinaMobile(text, i)
            if (mobileEnd > i) {
                out.add(CandidateSpan(i, mobileEnd, RedactionRuleKind.PHONE, PRIORITY_PHONE))
                i = mobileEnd
                continue
            }

            val landlineEnd = tryMatchChinaLandline(text, i)
            if (landlineEnd > i) {
                out.add(CandidateSpan(i, landlineEnd, RedactionRuleKind.PHONE, PRIORITY_PHONE))
                i = landlineEnd
                continue
            }

            i++
        }
    }

    private fun tryMatchChinaMobile(text: String, start: Int): Int {
        val n = text.length
        var p = start
        // Optional +86 or 86 prefix
        var hasCountryCode = false
        if (p < n && text[p] == '+') {
            if (p + 3 <= n && text[p + 1] == '8' && text[p + 2] == '6') {
                p += 3
                hasCountryCode = true
                if (p < n && (text[p] == ' ' || text[p] == '-')) p++
            } else {
                return -1
            }
        } else if (p + 2 < n && text[p] == '8' && text[p + 1] == '6') {
            val after86 = text[p + 2]
            if (after86 == ' ' || after86 == '-') {
                p += 3
                hasCountryCode = true
            } else if (after86 == '1' && p + 13 <= n && text[p + 3] in '3'..'9') {
                // Only treat unseparated 861xxxxxxxxxx as country code if exact 13-digit token boundary.
                val endCandidate = p + 13
                if (endCandidate == n || !isAsciiAlnum(text[endCandidate])) {
                    var allDigits = true
                    for (k in p + 2 until endCandidate) {
                        if (!isAsciiDigit(text[k])) {
                            allDigits = false
                            break
                        }
                    }
                    if (allDigits) return endCandidate
                }
            }
        }

        if (p + 11 > n || text[p] != '1' || text[p + 1] !in '3'..'9') return -1

        // Case 1: contiguous 11 digits
        var contiguousOk = true
        for (k in 0 until 11) {
            if (!isAsciiDigit(text[p + k])) {
                contiguousOk = false
                break
            }
        }
        if (contiguousOk) {
            val end = p + 11
            if (end == n || !isAsciiAlnum(text[end])) {
                return end
            }
            return -1
        }

        // Case 2: formatted 3-4-4 with consistent space or hyphen separator (e.g. 138-0013-8000 / 138 0013 8000)
        if (p + 13 <= n) {
            val sep1 = text[p + 3]
            val sep2 = text[p + 8]
            if ((sep1 == '-' || sep1 == ' ') && sep1 == sep2) {
                var ok = true
                for (k in 0 until 3) if (!isAsciiDigit(text[p + k])) ok = false
                for (k in 4 until 8) if (!isAsciiDigit(text[p + k])) ok = false
                for (k in 9 until 13) if (!isAsciiDigit(text[p + k])) ok = false
                val end = p + 13
                if (ok && (end == n || !isAsciiAlnum(text[end]))) {
                    return end
                }
            }
        }

        // Unused warning guard if future country-code rules expand
        if (hasCountryCode) return -1
        return -1
    }

    private fun tryMatchChinaLandline(text: String, start: Int): Int {
        val n = text.length
        if (text[start] != '0') return -1
        // Area code: 3 or 4 digits starting with 0, followed by '-' and 7 or 8 digits
        var p = start + 1
        while (p < n && p - start < 4 && isAsciiDigit(text[p])) {
            p++
        }
        val areaLen = p - start
        if (areaLen !in 3..4 || p >= n || text[p] != '-') return -1
        val subStart = p + 1
        p = subStart
        while (p < n && p - subStart < 9 && isAsciiDigit(text[p])) {
            p++
        }
        val subLen = p - subStart
        if (subLen !in 7..8) return -1
        if (p < n && isAsciiAlnum(text[p])) return -1
        return p
    }

    // ==================== Validation Helpers ====================

    private fun spansOverlap(aStart: Int, aEnd: Int, bStart: Int, bEnd: Int): Boolean {
        return aStart < bEnd && bStart < aEnd
    }

    private fun Int.maxOrNullZero(other: Int): Int = if (this >= other) this else other

    private fun hasConsecutiveDots(text: String, start: Int, end: Int): Boolean {
        for (i in start until end - 1) {
            if (text[i] == '.' && text[i + 1] == '.') return true
        }
        return false
    }

    private fun isAsciiDigit(c: Char): Boolean = c in '0'..'9'
    private fun isAsciiLetter(c: Char): Boolean = c in 'a'..'z' || c in 'A'..'Z'
    private fun isAsciiUpperOrDigit(c: Char): Boolean = c in 'A'..'Z' || c in '0'..'9'
    private fun isAsciiAlnum(c: Char): Boolean = isAsciiLetter(c) || isAsciiDigit(c)
    private fun isAsciiAlnumOrUnderscore(c: Char): Boolean = isAsciiAlnum(c) || c == '_'
    private fun isAsciiAlnumOrHyphen(c: Char): Boolean = isAsciiAlnum(c) || c == '-'
    private fun isKeyBodyChar(c: Char): Boolean = isAsciiAlnum(c) || c == '_' || c == '-'
    private fun isEmailLocalChar(c: Char): Boolean =
        isAsciiAlnum(c) || c == '.' || c == '_' || c == '%' || c == '+' || c == '-'
    private fun isEmailDomainChar(c: Char): Boolean =
        isAsciiAlnum(c) || c == '.' || c == '-'

    companion object {
        const val DISCLAIMER: String = "仅覆盖已识别文本字段，无法保护已发出的原始音频"

        private const val PRIORITY_API_KEY = 50
        private const val PRIORITY_EMAIL = 40
        private const val PRIORITY_ID_CARD = 30
        private const val PRIORITY_BANK_CARD = 20
        private const val PRIORITY_PHONE = 10

        private const val MAX_EMAIL_LOCAL_LEN = 64
        private const val MAX_EMAIL_DOMAIN_LEN = 253
        private const val MAX_PLACEHOLDER_LEN = 32

        private val ID_WEIGHTS = intArrayOf(7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
        private val ID_CHECK_CHARS = charArrayOf('1', '0', 'X', '9', '8', '7', '6', '5', '4', '3', '2')
        private val VALID_PROVINCE_CODES = setOf(
            11, 12, 13, 14, 15,
            21, 22, 23,
            31, 32, 33, 34, 35, 36, 37,
            41, 42, 43, 44, 45, 46,
            50, 51, 52, 53, 54,
            61, 62, 63, 64, 65,
            71, 81, 82, 91,
        )

        fun isValidChineseIdCard18(id: String): Boolean {
            if (id.length != 18) return false
            val province = (id[0] - '0') * 10 + (id[1] - '0')
            if (province !in VALID_PROVINCE_CODES) return false

            val year = id.substring(6, 10).toIntOrNull() ?: return false
            val month = id.substring(10, 12).toIntOrNull() ?: return false
            val day = id.substring(12, 14).toIntOrNull() ?: return false
            if (year !in 1900..2099 || month !in 1..12 || day !in 1..31) return false
            val maxDay = when (month) {
                2 -> if ((year % 4 == 0 && year % 100 != 0) || year % 400 == 0) 29 else 28
                4, 6, 9, 11 -> 30
                else -> 31
            }
            if (day > maxDay) return false

            var sum = 0
            for (i in 0 until 17) {
                val d = id[i] - '0'
                if (d !in 0..9) return false
                sum += d * ID_WEIGHTS[i]
            }
            val expected = ID_CHECK_CHARS[sum % 11]
            return id[17].uppercaseChar() == expected
        }

        fun passesLuhn(digits: String): Boolean {
            if (digits.length < 13 || digits.length > 19) return false
            var sum = 0
            var doubleDigit = false
            for (i in digits.length - 1 downTo 0) {
                val c = digits[i]
                if (c !in '0'..'9') return false
                var d = c - '0'
                if (doubleDigit) {
                    d *= 2
                    if (d > 9) d -= 9
                }
                sum += d
                doubleDigit = !doubleDigit
            }
            return sum % 10 == 0
        }
    }
}
