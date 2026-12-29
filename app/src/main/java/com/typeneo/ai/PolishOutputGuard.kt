package com.typeneo.ai

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Deterministic host-side anti-hallucination and fidelity gate for [com.typeneo.contracts.VoicePostAction.POLISH].
 *
 * Rejects wrapper/explanation chatter, Markdown injection, newly introduced newlines/quotes,
 * dropped privacy placeholders, mutated numbers/amounts/negations/URLs/emails/code tokens,
 * language switches, dropped English terms, and excessive length drift.
 */
object PolishOutputGuard {
    const val MAX_OUTPUT_CHARS: Int = 2048

    private val PLACEHOLDER_REGEX = Regex("\\[[A-Z_]+_\\d+]")
    private val URL_REGEX = Regex("https?://[^\\s\\u3000\"'<>()（）【】\\u4E00-\\u9FFF，。！？；：、‘’“”「」『』《》]+")
    private val EMAIL_REGEX = Regex("[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}")
    private val CODE_TOKEN_REGEX = Regex(
        "\\b[a-z]+[A-Z][A-Za-z0-9_]*\\b|\\b[A-Za-z]+_[A-Za-z0-9_]+\\b|\\b[A-Z]{2,}_[A-Z0-9_]+\\b",
    )
    private val ARABIC_NUMBER_REGEX = Regex("\\d+(?:[.,:/-]\\d+)*")
    private val EN_WORD_REGEX = Regex("[A-Za-z][A-Za-z'’-]*")
    // Exempt common non-numeric conversational phrases containing '一' while keeping real
    // counts/times/currencies (e.g. "十一下", "一下午", "一点钟", "十一点") strictly guarded.
    private val CONVERSATIONAL_YI_REGEX = Regex(
        "(?<![零〇一二两三四五六七八九十百千万萬亿億第\\d])(" +
            "一下子" +
            "|一下(?![午秒分天年周月次\\d])" +
            "|一会儿" +
            "|一会(?!议)" +
            "|一起" +
            "|一定" +
            "|一般" +
            "|一直" +
            "|一点(?![\\d零〇一二两三四五六七八九十百千万萬亿億钟半分刻])" +
            "|一样" +
            "|一些" +
            "|一边" +
            ")",
    )

    private const val CJK_NUMERALS = "零〇一二两三四五六七八九十百千万萬亿億壹贰叁肆伍陆柒捌玖拾佰仟"
    private const val CURRENCY_SYMBOLS = "\$¥￥€£₩"
    private const val CJK_NEGATIONS = "不没别勿未非无莫毋甭"

    private val EN_NEGATIONS = setOf(
        "no", "not", "never", "none", "neither", "nor", "without", "cannot",
    )

    private val FORBIDDEN_PREFIXES = listOf(
        "润色后：", "润色后:",
        "润色结果：", "润色结果:",
        "润色后的文本：", "润色后的文本:",
        "润色后的内容：", "润色后的内容:",
        "修正：", "修正:",
        "校正：", "校正:",
        "修改后：", "修改后:",
        "结果：", "结果:",
        "以下是",
        "抱歉",
        "对不起",
        "作为ai",
        "作为 ai",
        "作为人工智能",
        "corrected:",
        "here is",
        "sure,",
        "sorry,",
        "as an ai",
    )

    private val QUOTE_PAIRS = listOf(
        '"' to '"',
        '\'' to '\'',
        '“' to '”',
        '‘' to '’',
        '「' to '」',
        '『' to '』',
        '《' to '》',
        '【' to '】',
    )

    private val LINE_MARKDOWN_PREFIXES = listOf("# ", "- ", "* ", "> ")
    private val INLINE_MARKDOWN_MARKERS = listOf("```", "**", "__", "`")

    fun accept(original: String, candidate: String): Boolean {
        if (candidate.isBlank() || candidate.length > MAX_OUTPUT_CHARS) return false
        if (hasForbiddenControlChars(candidate)) return false

        val orig = original.trim()
        val cand = candidate.trim()
        if (orig.isEmpty()) return false
        if (cand.isEmpty()) return false

        // 1. Length / edit budget for Chinese spoken polish.
        val minLen = if (orig.length >= 6) (orig.length * 0.50).toInt().coerceAtLeast(1) else 1
        val maxLen = orig.length + max(10, (orig.length * 0.35).toInt())
        if (cand.length < minLen || cand.length > maxLen) return false

        // 2. Reject newly introduced newlines.
        if (cand.count { it == '\n' } > orig.count { it == '\n' }) return false

        // 3. Reject newly introduced Markdown markers.
        for (marker in INLINE_MARKDOWN_MARKERS) {
            if (cand.contains(marker) && !orig.contains(marker)) return false
        }
        val origLines = orig.split('\n').map { it.trimStart() }
        val candLines = cand.split('\n').map { it.trimStart() }
        for (prefix in LINE_MARKDOWN_PREFIXES) {
            val origCount = origLines.count { it.startsWith(prefix) }
            val candCount = candLines.count { it.startsWith(prefix) }
            if (candCount > origCount) return false
        }

        // 4. Reject wrapper / explanation / refusal prefixes.
        val origLower = orig.lowercase()
        val candLower = cand.lowercase()
        for (prefix in FORBIDDEN_PREFIXES) {
            if (candLower.startsWith(prefix) && !origLower.startsWith(prefix)) return false
        }

        // 5. Reject newly added outer quote pairs.
        if (cand.length >= 2) {
            for ((open, close) in QUOTE_PAIRS) {
                val candWrapped = cand.first() == open && cand.last() == close
                val origWrapped = orig.length >= 2 && orig.first() == open && orig.last() == close
                if (candWrapped && !origWrapped) return false
            }
        }

        // 6. Exact preservation of privacy redaction placeholders.
        if (multiset(PLACEHOLDER_REGEX, orig) != multiset(PLACEHOLDER_REGEX, cand)) return false

        // Strip placeholders so subsequent numeric/code checks never double-count placeholder internals.
        val origClean = PLACEHOLDER_REGEX.replace(orig, " ")
        val candClean = PLACEHOLDER_REGEX.replace(cand, " ")

        // 7. Preserve URLs, emails, and camelCase/snake_case code tokens.
        if (!allPresent(URL_REGEX, origClean, candClean)) return false
        if (!allPresent(EMAIL_REGEX, origClean, candClean)) return false
        val origNoUrlsEmails = EMAIL_REGEX.replace(URL_REGEX.replace(origClean, " "), " ")
        val candNoUrlsEmails = EMAIL_REGEX.replace(URL_REGEX.replace(candClean, " "), " ")
        if (!allPresent(CODE_TOKEN_REGEX, origNoUrlsEmails, candNoUrlsEmails)) return false

        // 8. Preserve Arabic numbers, CJK numerals, and currency symbols.
        if (multiset(ARABIC_NUMBER_REGEX, origNoUrlsEmails) != multiset(ARABIC_NUMBER_REGEX, candNoUrlsEmails)) {
            return false
        }
        if (charCounts(CONVERSATIONAL_YI_REGEX.replace(origNoUrlsEmails, ""), CJK_NUMERALS) !=
            charCounts(CONVERSATIONAL_YI_REGEX.replace(candNoUrlsEmails, ""), CJK_NUMERALS)
        ) {
            return false
        }
        if (charCounts(origNoUrlsEmails, CURRENCY_SYMBOLS) != charCounts(candNoUrlsEmails, CURRENCY_SYMBOLS)) {
            return false
        }

        // 9. Preserve Chinese negation chars and English negation words.
        if (charCounts(origNoUrlsEmails, CJK_NEGATIONS) != charCounts(candNoUrlsEmails, CJK_NEGATIONS)) {
            return false
        }
        if (englishNegationMultiset(origNoUrlsEmails) != englishNegationMultiset(candNoUrlsEmails)) {
            return false
        }

        // 10. Preserve script profile (block spontaneous translation).
        if (!scriptProfileCompatible(origNoUrlsEmails, candNoUrlsEmails)) return false

        // 11. Preserve English words >= 4 letters with minor 1-2 char typo tolerance & no merging/dropping.
        if (!englishWordsPreserved(origNoUrlsEmails, candNoUrlsEmails)) return false

        return true
    }

    fun sanitizeOrFallback(original: String, candidate: String): String =
        if (accept(original, candidate)) candidate else original

    private fun hasForbiddenControlChars(text: String): Boolean {
        for (ch in text) {
            if (ch == '\n' || ch == '\t') continue
            if (ch < ' ' || ch == '\u007F' || ch in '\u0080'..'\u009F') return true
            if (ch in '\u202A'..'\u202E' || ch in '\u2066'..'\u2069') return true
        }
        return false
    }

    private fun multiset(regex: Regex, text: String): Map<String, Int> {
        val counts = HashMap<String, Int>()
        for (m in regex.findAll(text)) {
            val v = m.value
            counts[v] = (counts[v] ?: 0) + 1
        }
        return counts
    }

    private fun allPresent(regex: Regex, orig: String, cand: String): Boolean {
        val origCounts = multiset(regex, orig)
        if (origCounts.isEmpty()) return true
        val candCounts = multiset(regex, cand)
        return origCounts.all { (token, need) -> (candCounts[token] ?: 0) >= need }
    }

    private fun charCounts(text: String, alphabet: String): Map<Char, Int> {
        val counts = HashMap<Char, Int>()
        for (ch in text) {
            if (alphabet.indexOf(ch) >= 0) {
                counts[ch] = (counts[ch] ?: 0) + 1
            }
        }
        return counts
    }

    private fun englishNegationMultiset(text: String): Map<String, Int> {
        val counts = HashMap<String, Int>()
        for (m in EN_WORD_REGEX.findAll(text)) {
            val w = m.value.lowercase().replace('’', '\'')
            if (w in EN_NEGATIONS || (w.length > 3 && w.endsWith("n't"))) {
                counts[w] = (counts[w] ?: 0) + 1
            }
        }
        return counts
    }

    private fun scriptProfileCompatible(orig: String, cand: String): Boolean {
        var origCjk = 0
        var candCjk = 0
        var origKana = 0
        var candKana = 0
        var origHangul = 0
        var candHangul = 0
        var origLatin = 0
        var candLatin = 0

        for (ch in orig) {
            when (ch) {
                in '\u4E00'..'\u9FFF' -> origCjk++
                in '\u3040'..'\u30FF' -> origKana++
                in '\uAC00'..'\uD7AF' -> origHangul++
                in 'A'..'Z', in 'a'..'z' -> origLatin++
            }
        }
        for (ch in cand) {
            when (ch) {
                in '\u4E00'..'\u9FFF' -> candCjk++
                in '\u3040'..'\u30FF' -> candKana++
                in '\uAC00'..'\uD7AF' -> candHangul++
                in 'A'..'Z', in 'a'..'z' -> candLatin++
            }
        }

        if (origKana == 0 && candKana > 0) return false
        if (origHangul == 0 && candHangul > 0) return false
        if (origCjk == 0 && candCjk >= 2) return false
        if (origCjk >= 2 && candCjk < (origCjk * 0.30).toInt().coerceAtLeast(1)) return false
        if (origCjk >= 2 && origLatin == 0 && candLatin >= 4) return false
        if (origCjk >= 2 && candLatin > origLatin + 12 && candLatin > orig.length) return false
        return true
    }

    private fun englishWordsPreserved(orig: String, cand: String): Boolean {
        val origWords = EN_WORD_REGEX.findAll(orig)
            .map { it.value.lowercase().replace('’', '\'') }
            .filter { it.count { ch -> ch in 'a'..'z' } >= 4 }
            .toList()
        if (origWords.isEmpty()) return true

        val candWords = EN_WORD_REGEX.findAll(cand)
            .map { it.value.lowercase().replace('’', '\'') }
            .filter { it.count { ch -> ch in 'a'..'z' } >= 3 }
            .toMutableList()
        val used = BooleanArray(candWords.size)

        // Exact matches first so identical words never steal fuzzy matches from typos.
        val unmatched = mutableListOf<String>()
        for (w in origWords) {
            val exactIdx = candWords.indices.firstOrNull { !used[it] && candWords[it] == w }
            if (exactIdx != null) {
                used[exactIdx] = true
            } else {
                unmatched.add(w)
            }
        }

        for (w in unmatched) {
            val maxDist = min(2, max(1, w.length / 3))
            var bestIdx = -1
            var bestDist = Int.MAX_VALUE
            for (i in candWords.indices) {
                if (used[i]) continue
                val cw = candWords[i]
                if (abs(cw.length - w.length) > maxDist) continue
                val d = levenshtein(w, cw)
                if (d <= maxDist && d < bestDist) {
                    bestDist = d
                    bestIdx = i
                }
            }
            if (bestIdx < 0) return false
            used[bestIdx] = true
        }
        return true
    }

    private fun levenshtein(a: String, b: String): Int {
        val m = a.length
        val n = b.length
        if (m == 0) return n
        if (n == 0) return m
        val prev = IntArray(n + 1) { it }
        val curr = IntArray(n + 1)
        for (i in 1..m) {
            curr[0] = i
            val ca = a[i - 1]
            for (j in 1..n) {
                val cost = if (ca == b[j - 1]) 0 else 1
                curr[j] = min(min(curr[j - 1] + 1, prev[j] + 1), prev[j - 1] + cost)
            }
            System.arraycopy(curr, 0, prev, 0, n + 1)
        }
        return prev[n]
    }
}
