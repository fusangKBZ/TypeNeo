package com.typeneo.ai

import com.typeneo.contracts.RedactionRuleKind
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PrivacySanitizerTest {

    private val sanitizer = PrivacySanitizer()

    // Helper to construct mathematically valid 18-digit GB 11643 ID cards for tests
    private fun makeIdCard(body17: String): String {
        val weights = intArrayOf(7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
        val checks = charArrayOf('1', '0', 'X', '9', '8', '7', '6', '5', '4', '3', '2')
        var sum = 0
        for (i in 0 until 17) sum += (body17[i] - '0') * weights[i]
        return body17 + checks[sum % 11]
    }

    // Helper to append a valid Luhn check digit
    private fun makeLuhnCard(prefixWithoutCheck: String): String {
        var sum = 0
        var doubleDigit = true
        for (i in prefixWithoutCheck.length - 1 downTo 0) {
            var d = prefixWithoutCheck[i] - '0'
            if (doubleDigit) {
                d *= 2
                if (d > 9) d -= 9
            }
            sum += d
            doubleDigit = !doubleDigit
        }
        val check = (10 - (sum % 10)) % 10
        return prefixWithoutCheck + check
    }

    // ==================== PHONE (Mandatory) — 14 cases ====================

    @Test
    fun phone_01_plainMobile() = assertSingleRedacted("13800138000", RedactionRuleKind.PHONE, "[PHONE_1]")

    @Test
    fun phone_02_embeddedInChinese() {
        val res = sanitizer.sanitize("请打13912345678联系我", emptySet())
        assertEquals("请打[PHONE_1]联系我", res.sanitizedText)
        assertEquals(RedactionRuleKind.PHONE, res.redactions.single().kind)
        assertEquals("请打13912345678联系我", sanitizer.restore(res.sanitizedText, res.redactions))
    }

    @Test
    fun phone_03_hyphenFormatted() = assertSingleRedacted("138-0013-8000", RedactionRuleKind.PHONE, "[PHONE_1]")

    @Test
    fun phone_04_spaceFormatted() = assertSingleRedacted("158 1234 5678", RedactionRuleKind.PHONE, "[PHONE_1]")

    @Test
    fun phone_05_plus86NoSep() = assertSingleRedacted("+8613800138000", RedactionRuleKind.PHONE, "[PHONE_1]")

    @Test
    fun phone_06_plus86Space() = assertSingleRedacted("+86 13800138000", RedactionRuleKind.PHONE, "[PHONE_1]")

    @Test
    fun phone_07_plus86HyphenFormatted() = assertSingleRedacted("+86-138-0013-8000", RedactionRuleKind.PHONE, "[PHONE_1]")

    @Test
    fun phone_08_86PrefixNoPlus() = assertSingleRedacted("8613800138000", RedactionRuleKind.PHONE, "[PHONE_1]")

    @Test
    fun phone_09_86HyphenPrefix() = assertSingleRedacted("86-138-0013-8000", RedactionRuleKind.PHONE, "[PHONE_1]")

    @Test
    fun phone_10_landline3DigitArea() = assertSingleRedacted("010-12345678", RedactionRuleKind.PHONE, "[PHONE_1]")

    @Test
    fun phone_11_landline4DigitArea() = assertSingleRedacted("0755-88886666", RedactionRuleKind.PHONE, "[PHONE_1]")

    @Test
    fun phone_12_invalidPrefix128NotRedacted() = assertUnchanged("12800138000")

    @Test
    fun phone_13_tooShortNotRedacted() = assertUnchanged("1380013800")

    @Test
    fun phone_14_tooLongNotRedacted() = assertUnchanged("138001380001")

    @Test
    fun phone_15_dateNotMistakenForPhone() = assertUnchanged("2026-12-25")

    @Test
    fun phone_16_duplicatePhoneReusesSamePlaceholder() {
        val res = sanitizer.sanitize("A: 13800138000, B: 13800138000, C: 13900139000", emptySet())
        assertEquals("A: [PHONE_1], B: [PHONE_1], C: [PHONE_2]", res.sanitizedText)
        assertEquals(2, res.redactions.size)
        assertEquals("A: 13800138000, B: 13800138000, C: 13900139000", sanitizer.restore(res.sanitizedText, res.redactions))
    }

    // ==================== ID_CARD (Mandatory) — 10 cases ====================

    @Test
    fun idCard_01_validDigitChecksum() {
        val id = makeIdCard("11010119900307002")
        assertTrue(PrivacySanitizer.isValidChineseIdCard18(id))
        assertSingleRedacted(id, RedactionRuleKind.ID_CARD, "[ID_CARD_1]")
    }

    @Test
    fun idCard_02_validUppercaseX() {
        val id = (0..99).map { makeIdCard("110101199003070${it.toString().padStart(2, '0')}") }
            .first { it.endsWith('X') }
        assertSingleRedacted(id, RedactionRuleKind.ID_CARD, "[ID_CARD_1]")
    }

    @Test
    fun idCard_03_validLowercaseX() {
        val id = (0..99).map { makeIdCard("110101199003070${it.toString().padStart(2, '0')}") }
            .first { it.endsWith('X') }
            .lowercase()
        assertSingleRedacted(id, RedactionRuleKind.ID_CARD, "[ID_CARD_1]")
    }

    @Test
    fun idCard_04_embeddedInChinese() {
        val id = makeIdCard("44030419880520123")
        val res = sanitizer.sanitize("身份证号${id}请保密", emptySet())
        assertEquals("身份证号[ID_CARD_1]请保密", res.sanitizedText)
        assertEquals("身份证号${id}请保密", sanitizer.restore(res.sanitizedText, res.redactions))
    }

    @Test
    fun idCard_05_leapYearFeb29Valid() {
        val id = makeIdCard("31010120000229001")
        assertSingleRedacted(id, RedactionRuleKind.ID_CARD, "[ID_CARD_1]")
    }

    @Test
    fun idCard_06_nonLeapYearFeb29Rejected() {
        val id = makeIdCard("31010119990229002")
        assertFalse(PrivacySanitizer.isValidChineseIdCard18(id))
        val res = sanitizer.sanitize(id, emptySet())
        assertTrue("Invalid ID card must never be tagged ID_CARD", res.redactions.none { it.kind == RedactionRuleKind.ID_CARD })
    }

    @Test
    fun idCard_07_invalidChecksumRejected() {
        val valid = makeIdCard("11010119900307002")
        val badLast = if (valid.last() == '0') '1' else '0'
        val bad = valid.dropLast(1) + badLast
        assertFalse(PrivacySanitizer.isValidChineseIdCard18(bad))
        assertUnchanged(bad)
    }

    @Test
    fun idCard_08_invalidProvinceRejected() {
        val bad = makeIdCard("99010119900307002")
        assertFalse(PrivacySanitizer.isValidChineseIdCard18(bad))
        assertUnchanged(bad)
    }

    @Test
    fun idCard_09_invalidMonthRejected() {
        val bad = makeIdCard("11010119901307002")
        assertFalse(PrivacySanitizer.isValidChineseIdCard18(bad))
        assertUnchanged(bad)
    }

    @Test
    fun idCard_10_adjacentLetterNotMatched() {
        val id = makeIdCard("11010119900307002")
        assertUnchanged("A${id}B")
    }

    // ==================== BANK_CARD (Mandatory, Luhn) — 11 cases ====================

    @Test
    fun bankCard_01_valid16DigitVisa() {
        val card = makeLuhnCard("453201511283036")
        assertTrue(PrivacySanitizer.passesLuhn(card))
        assertSingleRedacted(card, RedactionRuleKind.BANK_CARD, "[BANK_CARD_1]")
    }

    @Test
    fun bankCard_02_valid16DigitUnionPay() {
        val card = makeLuhnCard("622202100112345")
        assertSingleRedacted(card, RedactionRuleKind.BANK_CARD, "[BANK_CARD_1]")
    }

    @Test
    fun bankCard_03_valid19DigitUnionPay() {
        val card = makeLuhnCard("622202100112345678")
        assertEquals(19, card.length)
        assertSingleRedacted(card, RedactionRuleKind.BANK_CARD, "[BANK_CARD_1]")
    }

    @Test
    fun bankCard_04_valid15DigitAmex() {
        val card = makeLuhnCard("37828224631000")
        assertEquals(15, card.length)
        assertSingleRedacted(card, RedactionRuleKind.BANK_CARD, "[BANK_CARD_1]")
    }

    @Test
    fun bankCard_05_valid13Digit() {
        val card = makeLuhnCard("422222222222")
        assertEquals(13, card.length)
        assertSingleRedacted(card, RedactionRuleKind.BANK_CARD, "[BANK_CARD_1]")
    }

    @Test
    fun bankCard_06_spaceGrouped16Digit() {
        val raw = makeLuhnCard("453201511283036")
        val grouped = "${raw.substring(0, 4)} ${raw.substring(4, 8)} ${raw.substring(8, 12)} ${raw.substring(12, 16)}"
        assertSingleRedacted(grouped, RedactionRuleKind.BANK_CARD, "[BANK_CARD_1]")
    }

    @Test
    fun bankCard_07_hyphenGrouped16Digit() {
        val raw = makeLuhnCard("622202100112345")
        val grouped = "${raw.substring(0, 4)}-${raw.substring(4, 8)}-${raw.substring(8, 12)}-${raw.substring(12, 16)}"
        assertSingleRedacted(grouped, RedactionRuleKind.BANK_CARD, "[BANK_CARD_1]")
    }

    @Test
    fun bankCard_08_spaceGrouped19Digit() {
        val raw = makeLuhnCard("622202100112345678")
        val grouped = "${raw.substring(0, 4)} ${raw.substring(4, 8)} ${raw.substring(8, 12)} ${raw.substring(12, 16)} ${raw.substring(16, 19)}"
        assertSingleRedacted(grouped, RedactionRuleKind.BANK_CARD, "[BANK_CARD_1]")
    }

    @Test
    fun bankCard_09_invalidLuhnRejected() {
        val valid = makeLuhnCard("622202100112345")
        val badCheck = ((valid.last() - '0' + 1) % 10).toString()
        val invalid = valid.dropLast(1) + badCheck
        assertFalse(PrivacySanitizer.passesLuhn(invalid))
        assertUnchanged(invalid)
    }

    @Test
    fun bankCard_10_tooShort12DigitsRejected() {
        assertUnchanged("123456789012")
    }

    @Test
    fun bankCard_11_tooLong20DigitsRejected() {
        assertUnchanged("12345678901234567890")
    }

    // ==================== API_KEY (Mandatory) — 11 cases ====================

    @Test
    fun apiKey_01_openaiSk() = assertSingleRedacted("sk-1234567890abcdefghijklmnop", RedactionRuleKind.API_KEY, "[API_KEY_1]")

    @Test
    fun apiKey_02_openaiSkProj() = assertSingleRedacted("sk-proj-AbCdEfGhIjKlMnOpQrStUv1234", RedactionRuleKind.API_KEY, "[API_KEY_1]")

    @Test
    fun apiKey_03_anthropicSkAnt() = assertSingleRedacted("sk-ant-api03-abcdef1234567890ABCDEF", RedactionRuleKind.API_KEY, "[API_KEY_1]")

    @Test
    fun apiKey_04_githubGhp() = assertSingleRedacted("ghp_1234567890abcdefghij1234567890", RedactionRuleKind.API_KEY, "[API_KEY_1]")

    @Test
    fun apiKey_05_githubGho() = assertSingleRedacted("gho_1234567890abcdefghij", RedactionRuleKind.API_KEY, "[API_KEY_1]")

    @Test
    fun apiKey_06_githubPat() = assertSingleRedacted("github_pat_11ABCDEFG0123456789_abcd", RedactionRuleKind.API_KEY, "[API_KEY_1]")

    @Test
    fun apiKey_07_awsAkia() = assertSingleRedacted("AKIAIOSFODNN7EXAMPLE", RedactionRuleKind.API_KEY, "[API_KEY_1]")

    @Test
    fun apiKey_08_googleAiza() = assertSingleRedacted("AIzaSyD-1234567890abcdefghijklmnopqrstu", RedactionRuleKind.API_KEY, "[API_KEY_1]")

    @Test
    fun apiKey_09_slackXoxb() = assertSingleRedacted("xoxb-123456789012-abcdef", RedactionRuleKind.API_KEY, "[API_KEY_1]")

    @Test
    fun apiKey_10_jwt() {
        val jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
        assertSingleRedacted(jwt, RedactionRuleKind.API_KEY, "[API_KEY_1]")
    }

    @Test
    fun apiKey_11_shortSkNotRedacted() = assertUnchanged("sk-12345")

    @Test
    fun apiKey_12_huggingFaceToken() = assertSingleRedacted("hf_1234567890abcdefghij", RedactionRuleKind.API_KEY, "[API_KEY_1]")

    @Test
    fun apiKey_13_gitlabToken() = assertSingleRedacted("glpat-1234567890abcdefghij", RedactionRuleKind.API_KEY, "[API_KEY_1]")

    // ==================== EMAIL (Optional) — 5 cases ====================

    @Test
    fun email_01_notRedactedWhenDisabled() {
        val res = sanitizer.sanitize("联系 test@example.com 获取详情", emptySet())
        assertEquals("联系 test@example.com 获取详情", res.sanitizedText)
        assertTrue(res.redactions.isEmpty())
    }

    @Test
    fun email_02_redactedWhenEnabled() {
        val res = sanitizer.sanitize("联系 test.user+tag@sub.example.com 获取详情", setOf(RedactionRuleKind.EMAIL))
        assertEquals("联系 [EMAIL_1] 获取详情", res.sanitizedText)
        assertEquals(RedactionRuleKind.EMAIL, res.redactions.single().kind)
        assertEquals("联系 test.user+tag@sub.example.com 获取详情", sanitizer.restore(res.sanitizedText, res.redactions))
    }

    @Test
    fun email_03_mandatoryStillRunWhenEmailDisabled() {
        val res = sanitizer.sanitize("email=a@b.com phone=13800138000", emptySet())
        assertEquals("email=a@b.com phone=[PHONE_1]", res.sanitizedText)
    }

    @Test
    fun email_04_invalidEmailNoDotRejected() {
        val res = sanitizer.sanitize("foo@localhost", setOf(RedactionRuleKind.EMAIL))
        assertEquals("foo@localhost", res.sanitizedText)
    }

    @Test
    fun email_05_invalidEmailSingleCharTldRejected() {
        val res = sanitizer.sanitize("foo@bar.c", setOf(RedactionRuleKind.EMAIL))
        assertEquals("foo@bar.c", res.sanitizedText)
    }

    // ==================== Mixed, Restore, Disclaimer & Pathological — 6 cases ====================

    @Test
    fun mixed_01_allFiveTypesRoundTrip() {
        val id = makeIdCard("11010119900307002")
        val bank = makeLuhnCard("622202100112345")
        val key = "sk-abcdef1234567890ABCDEF"
        val raw = "手机13800138000，身份证$id，银行卡$bank，密钥$key，邮箱alice@example.org"
        val res = sanitizer.sanitize(raw, setOf(RedactionRuleKind.EMAIL))
        assertEquals("手机[PHONE_1]，身份证[ID_CARD_1]，银行卡[BANK_CARD_1]，密钥[API_KEY_1]，邮箱[EMAIL_1]", res.sanitizedText)
        assertEquals(5, res.redactions.size)
        assertEquals(raw, sanitizer.restore(res.sanitizedText, res.redactions))
    }

    @Test
    fun disclaimer_01_mentionsAudioLimitation() {
        val res = sanitizer.sanitize("你好", emptySet())
        assertTrue(res.disclaimer.contains("原始音频"))
        assertTrue(res.disclaimer.contains("已识别文本"))
    }

    @Test
    fun restore_01_unknownPlaceholderUntouched() {
        val res = sanitizer.sanitize("13800138000", emptySet())
        assertEquals("13800138000 and [UNKNOWN_1]", sanitizer.restore("[PHONE_1] and [UNKNOWN_1]", res.redactions))
    }

    @Test
    fun restore_02_placeholderTextInsideOriginalDoesNotDoubleExpand() {
        val entries = listOf(
            com.typeneo.contracts.RedactionEntry("[PHONE_1]", "[PHONE_2]", RedactionRuleKind.PHONE),
            com.typeneo.contracts.RedactionEntry("[PHONE_2]", "13900139000", RedactionRuleKind.PHONE),
        )
        assertEquals("[PHONE_2]", sanitizer.restore("[PHONE_1]", entries))
    }

    @Test
    fun empty_01_emptyInput() {
        val res = sanitizer.sanitize("", setOf(RedactionRuleKind.EMAIL))
        assertEquals("", res.sanitizedText)
        assertTrue(res.redactions.isEmpty())
    }

    @Test
    fun pathological_01_hugeInputsNoHang() {
        val startMs = System.currentTimeMillis()
        sanitizer.sanitize("1".repeat(100_000), setOf(RedactionRuleKind.EMAIL))
        sanitizer.sanitize("a.".repeat(25_000) + "@b", setOf(RedactionRuleKind.EMAIL))
        sanitizer.sanitize("sk-" + "a".repeat(50_000), setOf(RedactionRuleKind.EMAIL))
        sanitizer.sanitize("6222 ".repeat(10_000), setOf(RedactionRuleKind.EMAIL))
        sanitizer.sanitize("@".repeat(20_000), setOf(RedactionRuleKind.EMAIL))
        val elapsedMs = System.currentTimeMillis() - startMs
        assertTrue("Pathological inputs must finish quickly (<2s), took ${elapsedMs}ms", elapsedMs < 2_000L)
    }

    private fun assertSingleRedacted(input: String, expectedKind: RedactionRuleKind, expectedPlaceholder: String) {
        val res = sanitizer.sanitize(input, emptySet())
        assertEquals("Input '$input' expected placeholder '$expectedPlaceholder'", expectedPlaceholder, res.sanitizedText)
        assertEquals(1, res.redactions.size)
        assertEquals(expectedKind, res.redactions[0].kind)
        assertEquals(input, res.redactions[0].original)
        assertEquals(input, sanitizer.restore(res.sanitizedText, res.redactions))
    }

    private fun assertUnchanged(input: String) {
        val res = sanitizer.sanitize(input, emptySet())
        assertEquals("Input '$input' should NOT be redacted", input, res.sanitizedText)
        assertTrue("Input '$input' expected no redactions", res.redactions.isEmpty())
    }
}
