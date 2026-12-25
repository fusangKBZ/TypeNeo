package com.typeneo.ime.topbar

import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.ReadResult

enum class SuffixKind {
    EMAIL,
    DOMAIN,
}

data class SuffixSuggestion(
    val kind: SuffixKind,
    val prefix: String,
    val replaceLength: Int,
    val items: List<String>,
)

/**
 * Strict anti-false-positive `@` / `.` suffix suggester (Table 2.3).
 *
 * Throttle invariant: when no suggestion is currently visible AND the current input
 * contains no `@` / `.` trigger character, ZERO `getTextBeforeCursor` calls are issued.
 */
class SuffixSuggester {

    var currentSuggestion: SuffixSuggestion? = null
        private set

    private var suppressed: Boolean = false
    private var cachedToken: String? = null

    fun evaluateOnInput(
        policy: InputCapabilityPolicy,
        isEmailBox: Boolean,
        isUriBox: Boolean,
        isComposing: Boolean,
        isVoiceActive: Boolean,
        justTyped: String?,
        readBeforeCursor: (maxChars: Int) -> ReadResult,
    ): SuffixSuggestion? {
        if (!policy.allowSuffixSuggest || isComposing || isVoiceActive) {
            clear(resetSuppress = false)
            return null
        }
        if (suppressed) {
            return null
        }

        val active = currentSuggestion
        val hasTriggerInInput = justTyped != null && (justTyped.contains('@') || justTyped.contains('.'))

        // THROTTLE INVARIANT: hidden + no trigger char => ZERO getTextBeforeCursor calls!
        if (active == null && !hasTriggerInInput) {
            return null
        }

        // Incremental local update while suggestion bar is visible and user types simple suffix chars.
        if (active != null && justTyped != null && justTyped.isNotEmpty() && isSimpleSuffixExtension(justTyped)) {
            val base = cachedToken
            if (base != null) {
                val updated = base + justTyped
                cachedToken = updated
                val next = evaluateToken(updated, isEmailBox, isUriBox)
                currentSuggestion = next
                if (next == null) cachedToken = null
                return next
            }
        }

        // Fetch at most MAX_CONTEXT_CHARS from host.
        val read = readBeforeCursor(MAX_CONTEXT_CHARS)
        if (read !is ReadResult.Ok) {
            clear(resetSuppress = false)
            return null
        }
        return updateFromContext(read.text, isEmailBox, isUriBox)
    }

    fun onBackspace(
        policy: InputCapabilityPolicy,
        isEmailBox: Boolean,
        isUriBox: Boolean,
        readBeforeCursor: (maxChars: Int) -> ReadResult,
    ): SuffixSuggestion? {
        suppressed = false
        if (!policy.allowSuffixSuggest) {
            clear(resetSuppress = false)
            return null
        }
        // Only read before cursor if suggestion bar was actively shown.
        if (currentSuggestion == null) {
            return null
        }
        val read = readBeforeCursor(MAX_CONTEXT_CHARS)
        if (read !is ReadResult.Ok) {
            clear(resetSuppress = false)
            return null
        }
        return updateFromContext(read.text, isEmailBox, isUriBox)
    }

    fun onCommitBoundary() {
        clear(resetSuppress = true)
    }

    fun onSuggestionAccepted() {
        currentSuggestion = null
        cachedToken = null
        suppressed = true
    }

    fun dismiss(suppressUntilBoundary: Boolean = true) {
        currentSuggestion = null
        cachedToken = null
        if (suppressUntilBoundary) {
            suppressed = true
        }
    }

    fun clear(resetSuppress: Boolean = true) {
        currentSuggestion = null
        cachedToken = null
        if (resetSuppress) {
            suppressed = false
        }
    }

    private fun updateFromContext(
        beforeText: String,
        isEmailBox: Boolean,
        isUriBox: Boolean,
    ): SuffixSuggestion? {
        val token = extractTrailingToken(beforeText)
        if (token.isEmpty()) {
            currentSuggestion = null
            cachedToken = null
            return null
        }
        val suggestion = evaluateToken(token, isEmailBox, isUriBox)
        currentSuggestion = suggestion
        cachedToken = if (suggestion != null) token else null
        return suggestion
    }

    companion object {
        const val MAX_CONTEXT_CHARS: Int = 48

        val EMAIL_DOMAINS: List<String> = listOf(
            "outlook.com", "qq.com", "gmail.com", "163.com", "126.com",
            "icloud.com", "foxmail.com", "hotmail.com", "sina.com",
            "aliyun.com", "yahoo.com", "139.com", "live.com",
        )

        val DOMAIN_SUFFIXES: List<String> = listOf(
            "com", "net", "org", "cn", "io", "ai", "dev", "app",
            "edu", "gov", "co", "me", "cc", "com.cn", "vip",
        )

        private val TRAILING_TOKEN_REGEX = Regex("([^\\s]+)$")
        private val EMAIL_REGEX = Regex("^([\\w.+-]*)@([a-zA-Z0-9-]*)$")
        private val DOT_REGEX = Regex("^(.+)\\.([a-zA-Z]{0,6})$")
        private val SINGLE_LETTER_ABBREV_REGEX = Regex("(?:^|\\.)[a-zA-Z]$")
        private val VERSION_NUMBER_REGEX = Regex("^v\\d+$", RegexOption.IGNORE_CASE)
        private val URL_PREFIX_REGEX = Regex("^(?:https?://|www\\.)", RegexOption.IGNORE_CASE)
        private val DOMAIN_CHARS_REGEX = Regex("^[a-zA-Z0-9][a-zA-Z0-9.-]*$")
        private val HAS_ASCII_LETTER_REGEX = Regex("[a-zA-Z]")
        private val HAS_DIGIT_REGEX = Regex("\\d")

        /**
         * Pure evaluation function against trailing text before cursor.
         */
        fun evaluateText(
            beforeText: String,
            isEmailBox: Boolean = false,
            isUriBox: Boolean = false,
        ): SuffixSuggestion? {
            val token = extractTrailingToken(beforeText)
            if (token.isEmpty()) return null
            return evaluateToken(token, isEmailBox, isUriBox)
        }

        private fun extractTrailingToken(beforeText: String): String {
            return TRAILING_TOKEN_REGEX.find(beforeText)?.groupValues?.get(1) ?: ""
        }

        private fun evaluateToken(
            token: String,
            isEmailBox: Boolean,
            isUriBox: Boolean,
        ): SuffixSuggestion? {
            // Rule 1: `@` email suffix
            val emailMatch = EMAIL_REGEX.matchEntire(token)
            if (emailMatch != null) {
                val user = emailMatch.groupValues[1]
                val prefix = emailMatch.groupValues[2].lowercase()
                if (isEmailBox || user.isNotEmpty()) {
                    val items = if (prefix.isEmpty()) {
                        EMAIL_DOMAINS
                    } else {
                        EMAIL_DOMAINS.filter { it.startsWith(prefix) }
                    }
                    if (items.isNotEmpty()) {
                        return SuffixSuggestion(
                            kind = SuffixKind.EMAIL,
                            prefix = prefix,
                            replaceLength = prefix.length,
                            items = items,
                        )
                    }
                }
            }

            // Rule 2: `.` domain suffix (strict anti-false-positive rules)
            val dotMatch = DOT_REGEX.matchEntire(token)
            if (dotMatch != null) {
                val head = dotMatch.groupValues[1]
                val prefix = dotMatch.groupValues[2].lowercase()

                // Hard exclusion 1: ellipsis (`wait..`)
                if (head.endsWith('.')) return null

                // Hard exclusion 2: single-letter abbreviations in non-URI boxes (`e.g.`, `i.e.`, `x.`)
                if (!isUriBox && SINGLE_LETTER_ABBREV_REGEX.containsMatchIn(head)) return null

                // Hard exclusion 3: version tags (`v2.`, `v10.`)
                if (VERSION_NUMBER_REGEX.matches(head)) return null

                val hasAt = head.contains('@')
                val hasUrlSignal = URL_PREFIX_REGEX.containsMatchIn(head) || head.contains("://")
                val hasStrongDomainShape = DOMAIN_CHARS_REGEX.matches(head) &&
                    HAS_ASCII_LETTER_REGEX.containsMatchIn(head) &&
                    (HAS_DIGIT_REGEX.containsMatchIn(head) || head.contains('.'))

                // NO loose >= 4-letter English word pass-through! (`meeting.`, `ok.`, `thanks.`, `Hello.` blocked)
                val allowed = isUriBox || isEmailBox || hasAt || hasUrlSignal || hasStrongDomainShape
                if (allowed) {
                    val items = if (prefix.isEmpty()) {
                        DOMAIN_SUFFIXES
                    } else {
                        DOMAIN_SUFFIXES.filter { it.startsWith(prefix) }
                    }
                    if (items.isNotEmpty()) {
                        return SuffixSuggestion(
                            kind = SuffixKind.DOMAIN,
                            prefix = prefix,
                            replaceLength = prefix.length,
                            items = items,
                        )
                    }
                }
            }

            return null
        }

        private fun isSimpleSuffixExtension(text: String): Boolean {
            for (ch in text) {
                val ok = ch in 'a'..'z' || ch in 'A'..'Z' || ch in '0'..'9' || ch == '-'
                if (!ok) return false
            }
            return true
        }
    }
}
