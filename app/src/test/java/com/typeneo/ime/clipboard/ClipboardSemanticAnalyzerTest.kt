package com.typeneo.ime.clipboard

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ClipboardSemanticAnalyzerTest {
    @Test
    fun extractsChineseAndEnglishOtpCodesAndUsesNinetySecondTtl() {
        val now = 1_000_000L
        val zh = ClipboardSemanticAnalyzer.analyze("【某银行】您的动态验证码为 482910，请在5分钟内输入。", nowMs = now)
        assertNotNull(zh)
        assertEquals(ClipboardSemanticKind.OTP, zh!!.kind)
        assertEquals("482910", zh.primaryValue)
        assertEquals("验证码 482910", zh.chipLabel)
        assertEquals(now + ClipboardSemanticAnalyzer.OTP_TTL_MS, zh.expiresAtMs)
        assertFalseRequiresAi(zh)

        val en = ClipboardSemanticAnalyzer.analyze("Your verification code is A94K21.")
        assertNotNull(en)
        assertEquals(ClipboardSemanticKind.OTP, en!!.kind)
        assertEquals("A94K21", en.primaryValue)

        val before = ClipboardSemanticAnalyzer.analyze("839201 is your OTP passcode")
        assertNotNull(before)
        assertEquals("839201", before!!.primaryValue)
    }

    @Test
    fun classifiesUrlEmailPhone() {
        assertEquals(ClipboardSemanticKind.URL, ClipboardSemanticAnalyzer.analyze("https://example.com/a?b=1")?.kind)
        assertEquals(ClipboardSemanticKind.EMAIL, ClipboardSemanticAnalyzer.analyze("user.name@example.org")?.kind)
        assertEquals(ClipboardSemanticKind.PHONE, ClipboardSemanticAnalyzer.analyze("+86 138-0013-8000")?.kind)
        assertEquals(ClipboardSemanticKind.PHONE, ClipboardSemanticAnalyzer.analyze("13800138000")?.kind)
        assertEquals(ClipboardSemanticKind.PHONE, ClipboardSemanticAnalyzer.analyze("010-88886666")?.kind)
        assertEquals(ClipboardSemanticKind.PHONE, ClipboardSemanticAnalyzer.analyze("(010)12345678")?.kind)
        assertEquals(ClipboardSemanticKind.PHONE, ClipboardSemanticAnalyzer.analyze("400-800-8888")?.kind)
    }

    @Test
    fun buildsMaskedSensitivePasteHintWithoutPlaintextLeak() {
        val hint = ClipboardSemanticAnalyzer.buildSensitivePasteHint("MySuperSecret!123", nowMs = 2_000L)
        assertNotNull(hint)
        assertEquals(ClipboardSemanticKind.PLAIN_TEXT, hint!!.kind)
        assertEquals("粘贴敏感内容", hint.chipLabel)
        assertEquals("粘贴敏感内容", hint.actions.single().label)
        assertEquals("MySuperSecret!123", hint.primaryValue)
        assertFalseRequiresAi(hint)
        assertNull(ClipboardSemanticAnalyzer.buildSensitivePasteHint("   "))
    }

    @Test
    fun classifiesEnglishParagraphWithLocalAndExplicitAiActions() {
        val hint = ClipboardSemanticAnalyzer.analyze("This is a complete English sentence for quick translation.")
        assertNotNull(hint)
        assertEquals(ClipboardSemanticKind.ENGLISH_PARAGRAPH, hint!!.kind)
        assertEquals(listOf("粘贴", "译并粘贴"), hint.actions.map { it.label })
        assertTrue(!hint.actions[0].requiresAi && hint.actions[1].requiresAi)
    }

    @Test
    fun classifiesLongTextAndNormalizesWhitespace() {
        val raw = "第一行   有多余空格\r\n\r\n  第二行继续内容" + "测试文本".repeat(25)
        val hint = ClipboardSemanticAnalyzer.analyze(raw)
        assertNotNull(hint)
        assertEquals(ClipboardSemanticKind.LONG_TEXT, hint!!.kind)
        assertTrue(!hint.primaryValue.contains("\n"))
        assertTrue(!hint.primaryValue.contains("   "))
        assertEquals(listOf("纯文本粘贴", "精简粘贴"), hint.actions.map { it.label })
    }

    @Test
    fun classifiesShortPlainTextFallbackAndIgnoresEmpty() {
        assertNull(ClipboardSemanticAnalyzer.analyze(""))
        assertNull(ClipboardSemanticAnalyzer.analyze("   "))

        val short = ClipboardSemanticAnalyzer.analyze("你好", nowMs = 5_000L)
        assertNotNull(short)
        assertEquals(ClipboardSemanticKind.PLAIN_TEXT, short!!.kind)
        assertEquals("粘贴：你好", short.chipLabel)
        assertEquals("粘贴：你好", short.actions.single().label)
        assertEquals("你好", short.primaryValue)
        assertEquals(5_000L + ClipboardSemanticAnalyzer.DEFAULT_TTL_MS, short.expiresAtMs)
        assertFalseRequiresAi(short)

        val truncated = ClipboardSemanticAnalyzer.analyze("下午三点在三号会议室开会记得带材料")
        assertNotNull(truncated)
        assertEquals(ClipboardSemanticKind.PLAIN_TEXT, truncated!!.kind)
        assertEquals("粘贴：下午三点在三号会议室开会…", truncated.chipLabel)
        assertEquals("下午三点在三号会议室开会记得带材料", truncated.primaryValue)
    }

    private fun assertFalseRequiresAi(hint: ClipboardSemanticHint) {
        assertTrue(hint.actions.none { it.requiresAi })
    }
}
