package com.typeneo.ime.clipboard

import com.typeneo.settings.ExtraImePrefsStore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class OtpMemoryVaultTest {
    @Before
    fun setUp() {
        OtpMemoryVault.resetForTest()
    }

    @Test
    fun extractsCommonChineseAndEnglishOtpMessages() {
        val t0 = 100_000L
        val e1 = OtpMemoryVault.offerFromMessage("【阿里云】您的验证码为 839201，5分钟内有效", "通知", nowMs = t0)
        assertNotNull(e1)
        assertEquals("839201", e1!!.code)
        assertEquals(t0 + OtpMemoryVault.DEFAULT_TTL_MS, e1.expiresAtMs)

        OtpMemoryVault.resetForTest()
        val e2 = OtpMemoryVault.offerFromMessage("Your verification code is 482910.", "通知", nowMs = t0)
        assertNotNull(e2)
        assertEquals("482910", e2!!.code)

        OtpMemoryVault.resetForTest()
        val e3 = OtpMemoryVault.offerFromMessage("908172 是您的动态验证码", "短信", nowMs = t0)
        assertNotNull(e3)
        assertEquals("908172", e3!!.code)
    }

    @Test
    fun avoidsCardLastFourDigitsInFavorOfRealOtp() {
        val entry = OtpMemoryVault.offerFromMessage("您尾号1234的银行卡验证码为654321，请勿泄露", "短信", nowMs = 1_000L)
        assertNotNull(entry)
        assertEquals("654321", entry!!.code)
    }

    @Test
    fun ignoresUnrelatedMessages() {
        assertNull(OtpMemoryVault.offerFromMessage("今天下午三点开会，编号 123456 会议室见。", "通知"))
        assertNull(OtpMemoryVault.offerFromMessage("您尾号1234的银行卡消费1200元。", "短信"))
        assertNull(OtpMemoryVault.offerFromMessage("unicode: a12b", "通知"))
        assertNull(OtpMemoryVault.offerFromMessage("decode: 1234", "通知"))
        assertNull(OtpMemoryVault.offerFromMessage("取件码：2025年活动已开始", "通知"))
        assertNull(OtpMemoryVault.offerFromMessage("2025年验证码已更新", "通知"))
    }

    @Test
    fun skipsConnectorYearInEnglishVerificationSentence() {
        val entry = OtpMemoryVault.offerFromMessage(
            "Your verification code for 2026 login is 839201",
            "通知",
            nowMs = 2_000L,
        )
        assertNotNull(entry)
        assertEquals("839201", entry!!.code)
    }

    @Test
    fun expiresAfterNinetySeconds() {
        val t0 = 50_000L
        assertNotNull(OtpMemoryVault.offerFromMessage("验证码：112233", "通知", nowMs = t0))
        assertNotNull(OtpMemoryVault.peekValid(nowMs = t0 + 89_999L))
        assertNull(OtpMemoryVault.peekValid(nowMs = t0 + 90_000L))
        assertNull(OtpMemoryVault.activeOtp.value)
    }

    @Test
    fun consumeWipesMemoryAndDeduplicatesWithinTtl() {
        val t0 = 10_000L
        val first = OtpMemoryVault.offerFromMessage("验证码 556677", "通知", nowMs = t0)
        assertNotNull(first)
        // Repeat delivery before consume returns same entry
        val dup = OtpMemoryVault.offerFromMessage("验证码 556677", "短信", nowMs = t0 + 1_000L)
        assertEquals(first, dup)

        // Consume wipes RAM and suppresses duplicate SMS/notification replay within TTL
        OtpMemoryVault.consume("556677", nowMs = t0 + 2_000L)
        assertNull(OtpMemoryVault.peekValid(nowMs = t0 + 2_001L))
        assertNull(OtpMemoryVault.offerFromMessage("验证码 556677", "短信", nowMs = t0 + 5_000L))

        // After TTL expires, same code can be accepted again
        assertNotNull(OtpMemoryVault.offerFromMessage("验证码 556677", "通知", nowMs = t0 + 95_000L))
    }

    @Test
    fun extraImePrefsStoreOtpToggleDefaultsAndUpdates() {
        val store = ExtraImePrefsStore()
        assertTrue(store.otpAutoFillOn.value)
        assertFalse(store.otpSmsFallbackOn.value)

        store.setOtpAutoFillOn(false)
        assertFalse(store.otpAutoFillOn.value)

        store.setOtpSmsFallbackOn(true)
        assertTrue(store.otpSmsFallbackOn.value)
    }
}
