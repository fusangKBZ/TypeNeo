package com.typeneo.ime.clipboard

/**
 * Pure-local, zero-upload clipboard semantic classifier.
 *
 * Classifies newly copied clipboard text into compact single-row TopBar action chips.
 * AI-assisted actions (`TRANSLATE_AND_PASTE`, `CONCISE_AND_PASTE`) NEVER run automatically —
 * they strictly require an explicit user tap plus `allowAskAi && !isPasswordOrPin && !isIncognito`.
 */
enum class ClipboardSemanticKind {
    OTP,
    ENGLISH_PARAGRAPH,
    LONG_TEXT,
    URL,
    PHONE,
    EMAIL,
    PLAIN_TEXT,
}

enum class ClipboardHintActionKind {
    PASTE_VALUE,
    TRANSLATE_AND_PASTE,
    PASTE_PLAIN_NORMALIZED,
    CONCISE_AND_PASTE,
}

data class ClipboardHintAction(
    val kind: ClipboardHintActionKind,
    val label: String,
    val requiresAi: Boolean,
)

data class ClipboardSemanticHint(
    val kind: ClipboardSemanticKind,
    val chipLabel: String,
    val primaryValue: String,
    val originalText: String,
    val actions: List<ClipboardHintAction>,
    val createdAtMs: Long,
    val expiresAtMs: Long,
)

object ClipboardSemanticAnalyzer {
    const val DEFAULT_TTL_MS: Long = 25_000L
    const val OTP_TTL_MS: Long = 90_000L
    private const val PLAIN_PREVIEW_MAX_CHARS: Int = 12

    private val OTP_CONTEXT_REGEX = Regex(
        pattern = "(?:验证码|校验码|动态码|动态密码|动态口令|口令码|登录码|注册码|交易码|安全码|取件码|verification\\s+code|\\botp\\b|passcode|\\bcode\\s*[:：])",
        option = RegexOption.IGNORE_CASE,
    )
    private val OTP_CODE_NEAR_REGEX = Regex(
        pattern = "(?:验证码|校验码|动态码|动态密码|动态口令|口令码|登录码|注册码|交易码|安全码|取件码|verification\\s+code|\\botp\\b|passcode|\\bcode)(?:\\s*(?:is|was|:|：|为|是))?[^A-Za-z0-9]{0,14}([A-Za-z0-9]{4,8})(?![A-Za-z0-9])",
        option = RegexOption.IGNORE_CASE,
    )
    private val OTP_CODE_BEFORE_REGEX = Regex(
        pattern = "(?<![A-Za-z0-9])([0-9]{4,8})(?![A-Za-z0-9])[^\\n]{0,14}(?:验证码|校验码|动态码|动态密码|动态口令|口令码|登录码|注册码|交易码|安全码|取件码|verification\\s+code|\\botp\\b|passcode)",
        option = RegexOption.IGNORE_CASE,
    )
    private val OTP_TOKEN_REGEX = Regex("(?<![A-Za-z0-9])([0-9]{4,8})(?![A-Za-z0-9])")
    private val OTP_EXCLUDE_PREFIX_REGEX = Regex("(?:尾号|后四位|后4位|卡号|账户|账号|金额|[¥￥])\\s*$")
    private val OTP_EXCLUDE_SUFFIX_REGEX = Regex("^\\s*(?:元|小时|分钟|秒|天|年|月|日|%|折)")
    private val URL_REGEX = Regex(
        pattern = "^https?://[^\\s]+$",
        option = RegexOption.IGNORE_CASE,
    )
    private val EMAIL_REGEX = Regex(
        pattern = "^[A-Za-z0-9._%+\\-]+@[A-Za-z0-9.\\-]+\\.[A-Za-z]{2,}$",
    )
    private val PHONE_REGEX = Regex(
        pattern = "^\\+?[0-9(][0-9\\-\\s()]{5,19}[0-9]$",
    )
    private val ENGLISH_WORD_REGEX = Regex("[A-Za-z]{2,}")

    fun buildSensitivePasteHint(
        rawText: String,
        nowMs: Long = System.currentTimeMillis(),
        ttlMs: Long = DEFAULT_TTL_MS,
    ): ClipboardSemanticHint? {
        val text = rawText.trim()
        if (text.isEmpty()) return null
        val label = "粘贴敏感内容"
        return ClipboardSemanticHint(
            kind = ClipboardSemanticKind.PLAIN_TEXT,
            chipLabel = label,
            primaryValue = text,
            originalText = text,
            actions = listOf(
                ClipboardHintAction(
                    kind = ClipboardHintActionKind.PASTE_VALUE,
                    label = label,
                    requiresAi = false,
                ),
            ),
            createdAtMs = nowMs,
            expiresAtMs = nowMs + ttlMs.coerceAtLeast(1_000L),
        )
    }

    fun analyze(
        rawText: String,
        nowMs: Long = System.currentTimeMillis(),
        ttlMs: Long? = null,
    ): ClipboardSemanticHint? {
        val text = rawText.trim()
        if (text.isEmpty()) return null
        val expiresAt = nowMs + (ttlMs ?: DEFAULT_TTL_MS).coerceAtLeast(1_000L)

        // 1. OTP / verification code (highest utility & pure local)
        extractOtpCode(text)?.let { code ->
            val otpExpiresAt = nowMs + (ttlMs ?: OTP_TTL_MS).coerceAtLeast(1_000L)
            return ClipboardSemanticHint(
                kind = ClipboardSemanticKind.OTP,
                chipLabel = "验证码 $code",
                primaryValue = code,
                originalText = text,
                actions = listOf(
                    ClipboardHintAction(
                        kind = ClipboardHintActionKind.PASTE_VALUE,
                        label = "验证码 $code",
                        requiresAi = false,
                    ),
                ),
                createdAtMs = nowMs,
                expiresAtMs = otpExpiresAt,
            )
        }

        // 2. Single-token URL / EMAIL / PHONE
        if (!text.contains('\n')) {
            if (URL_REGEX.matches(text)) {
                return ClipboardSemanticHint(
                    kind = ClipboardSemanticKind.URL,
                    chipLabel = "粘贴链接",
                    primaryValue = text,
                    originalText = text,
                    actions = listOf(
                        ClipboardHintAction(
                            kind = ClipboardHintActionKind.PASTE_VALUE,
                            label = "粘贴链接",
                            requiresAi = false,
                        ),
                    ),
                    createdAtMs = nowMs,
                    expiresAtMs = expiresAt,
                )
            }
            if (EMAIL_REGEX.matches(text)) {
                return ClipboardSemanticHint(
                    kind = ClipboardSemanticKind.EMAIL,
                    chipLabel = "粘贴邮箱",
                    primaryValue = text,
                    originalText = text,
                    actions = listOf(
                        ClipboardHintAction(
                            kind = ClipboardHintActionKind.PASTE_VALUE,
                            label = "粘贴邮箱",
                            requiresAi = false,
                        ),
                    ),
                    createdAtMs = nowMs,
                    expiresAtMs = expiresAt,
                )
            }
            val digits = text.count { it.isDigit() }
            if (PHONE_REGEX.matches(text) && digits in 7..15) {
                return ClipboardSemanticHint(
                    kind = ClipboardSemanticKind.PHONE,
                    chipLabel = "粘贴号码",
                    primaryValue = text,
                    originalText = text,
                    actions = listOf(
                        ClipboardHintAction(
                            kind = ClipboardHintActionKind.PASTE_VALUE,
                            label = "粘贴号码",
                            requiresAi = false,
                        ),
                    ),
                    createdAtMs = nowMs,
                    expiresAtMs = expiresAt,
                )
            }
        }

        // 3. English paragraph: >=12 chars, >=2 English words, >=70% ASCII letters/spaces/punct
        if (isEnglishParagraph(text)) {
            return ClipboardSemanticHint(
                kind = ClipboardSemanticKind.ENGLISH_PARAGRAPH,
                chipLabel = "英文片段",
                primaryValue = text,
                originalText = text,
                actions = listOf(
                    ClipboardHintAction(
                        kind = ClipboardHintActionKind.PASTE_VALUE,
                        label = "粘贴",
                        requiresAi = false,
                    ),
                    ClipboardHintAction(
                        kind = ClipboardHintActionKind.TRANSLATE_AND_PASTE,
                        label = "译并粘贴",
                        requiresAi = true,
                    ),
                ),
                createdAtMs = nowMs,
                expiresAtMs = expiresAt,
            )
        }

        // 4. Long text (>=80 chars, non-English-only)
        if (text.length >= 80) {
            return ClipboardSemanticHint(
                kind = ClipboardSemanticKind.LONG_TEXT,
                chipLabel = "长文本(${text.length}字)",
                primaryValue = normalizePlainText(text),
                originalText = text,
                actions = listOf(
                    ClipboardHintAction(
                        kind = ClipboardHintActionKind.PASTE_PLAIN_NORMALIZED,
                        label = "纯文本粘贴",
                        requiresAi = false,
                    ),
                    ClipboardHintAction(
                        kind = ClipboardHintActionKind.CONCISE_AND_PASTE,
                        label = "精简粘贴",
                        requiresAi = true,
                    ),
                ),
                createdAtMs = nowMs,
                expiresAtMs = expiresAt,
            )
        }

        // 5. Fallback plain text (1..79 chars) — single-pill quick paste preview
        val collapsed = text.replace(Regex("\\s+"), " ").trim()
        val preview = if (collapsed.length > PLAIN_PREVIEW_MAX_CHARS) {
            collapsed.take(PLAIN_PREVIEW_MAX_CHARS) + "…"
        } else {
            collapsed
        }
        val label = "粘贴：$preview"
        return ClipboardSemanticHint(
            kind = ClipboardSemanticKind.PLAIN_TEXT,
            chipLabel = label,
            primaryValue = text,
            originalText = text,
            actions = listOf(
                ClipboardHintAction(
                    kind = ClipboardHintActionKind.PASTE_VALUE,
                    label = label,
                    requiresAi = false,
                ),
            ),
            createdAtMs = nowMs,
            expiresAtMs = expiresAt,
        )
    }

    fun normalizePlainText(raw: String): String =
        raw.replace("\r\n", "\n")
            .replace('\r', '\n')
            .lines()
            .map { line -> line.trim().replace(Regex("[ \\t\\u00A0]{2,}"), " ") }
            .filter { it.isNotEmpty() }
            .joinToString(" ")

    fun extractOtpCode(text: String): String? {
        if (!OTP_CONTEXT_REGEX.containsMatchIn(text)) return null
        fun isRejected(start: Int, end: Int): Boolean {
            val prefixWindow = text.substring((start - 6).coerceAtLeast(0), start)
            val suffixWindow = text.substring(end, (end + 4).coerceAtMost(text.length))
            return OTP_EXCLUDE_PREFIX_REGEX.containsMatchIn(prefixWindow) ||
                OTP_EXCLUDE_SUFFIX_REGEX.containsMatchIn(suffixWindow)
        }
        val afterGroup = OTP_CODE_NEAR_REGEX.find(text)?.groups?.get(1)
        if (afterGroup != null) {
            val valStr = afterGroup.value
            if (valStr.any { it.isDigit() } && !isRejected(afterGroup.range.first, afterGroup.range.last + 1)) {
                return valStr
            }
        }
        val beforeGroup = OTP_CODE_BEFORE_REGEX.find(text)?.groups?.get(1)
        if (beforeGroup != null && !isRejected(beforeGroup.range.first, beforeGroup.range.last + 1)) {
            return beforeGroup.value
        }
        val candidates = OTP_TOKEN_REGEX.findAll(text).mapNotNull { m ->
            val g = m.groups[1] ?: return@mapNotNull null
            if (isRejected(g.range.first, g.range.last + 1)) return@mapNotNull null
            g.value
        }.toList()
        if (candidates.isEmpty()) return null
        return candidates.sortedBy {
            when (it.length) {
                6 -> 0
                4 -> 1
                5 -> 2
                else -> 3
            }
        }.first()
    }

    private fun isEnglishParagraph(text: String): Boolean {
        if (text.length < 12) return false
        val words = ENGLISH_WORD_REGEX.findAll(text).take(2).count()
        if (words < 2) return false
        var asciiOk = 0
        for (ch in text) {
            if (ch in 'A'..'Z' || ch in 'a'..'z' || ch.isWhitespace() ||
                ch in ".,!?;:'\"()-/&@#%+=$[]{}<>_"
            ) {
                asciiOk++
            }
        }
        return asciiOk.toDouble() / text.length.toDouble() >= 0.70
    }
}
