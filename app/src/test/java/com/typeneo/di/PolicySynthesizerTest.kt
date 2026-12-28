package com.typeneo.di

import android.text.InputType
import android.view.inputmethod.EditorInfo
import com.typeneo.contracts.DefaultKeyboardKind
import com.typeneo.contracts.TypeNeoPrefs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PolicySynthesizerTest {

    private val synthesizer = PolicySynthesizer()

    private fun editorInfo(inputType: Int, imeOptions: Int = 0): EditorInfo {
        return EditorInfo().apply {
            this.inputType = inputType
            this.imeOptions = imeOptions
        }
    }

    @Test
    fun normalTextAllowsFullCapabilities() {
        val policy = synthesizer.synthesize(
            editorInfo(InputType.TYPE_CLASS_TEXT),
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        assertFalse(policy.isPasswordOrPin)
        assertFalse(policy.isIncognito)
        assertEquals(DefaultKeyboardKind.RESTORE_LAST, policy.defaultKeyboard)
        assertTrue(policy.allowAutoCaps)
        assertTrue(policy.allowContextRead)
        assertEquals(PolicySynthesizer.ALL_SOURCES_MASK, policy.readableSourceMask)
        assertTrue(policy.allowLearn)
        assertTrue(policy.allowPersonalRank)
        assertTrue(policy.allowTouchCalib)
        assertTrue(policy.allowEnWhitelist)
        assertTrue(policy.allowClipHistoryWrite)
        assertTrue(policy.hostSupportsComposing)
    }

    @Test
    fun passwordVariationsBlockAllSensitiveCapabilities() {
        val types = listOf(
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD,
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD,
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD,
            InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_VARIATION_PASSWORD,
        )
        for (t in types) {
            val policy = synthesizer.synthesize(editorInfo(t), TypeNeoPrefs(), hostSupportsComposing = true)
            assertTrue("Expected password for inputType=$t", policy.isPasswordOrPin)
            assertFalse(policy.allowContextRead)
            assertEquals(PolicySynthesizer.CORE_ONLY_MASK, policy.readableSourceMask)
            assertFalse(policy.allowLearn)
            assertFalse(policy.allowPersonalRank)
            assertFalse(policy.allowTouchCalib)
            assertFalse(policy.allowEnWhitelist)
            assertFalse(policy.allowVoice)
            assertFalse(policy.allowRewrite)
            assertFalse(policy.allowAskAi)
            assertTrue(policy.allowClipAutoPresent)
            assertTrue(policy.allowClipHistoryWrite)
            assertFalse(policy.hostSupportsComposing)
        }
    }

    @Test
    fun emailAndUriForceEmptyAskPromptAndCoreOnly() {
        val emailTypes = listOf(
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS,
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS,
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI,
        )
        for (t in emailTypes) {
            val policy = synthesizer.synthesize(editorInfo(t), TypeNeoPrefs(), hostSupportsComposing = true)
            assertEquals(DefaultKeyboardKind.EN_26, policy.defaultKeyboard)
            assertTrue(policy.askDefaultEmptyPrompt)
            assertEquals(PolicySynthesizer.CORE_ONLY_MASK, policy.readableSourceMask)
            assertFalse(policy.allowLearn)
            assertFalse(policy.allowEnWhitelist)
        }
    }

    @Test
    fun numberAndPhoneDefaultToNumpad() {
        for (t in listOf(InputType.TYPE_CLASS_NUMBER, InputType.TYPE_CLASS_PHONE)) {
            val policy = synthesizer.synthesize(editorInfo(t), TypeNeoPrefs(), hostSupportsComposing = true)
            assertEquals(DefaultKeyboardKind.NUM_123, policy.defaultKeyboard)
            assertFalse(policy.allowVoice)
            assertFalse(policy.allowEnWhitelist)
        }
    }

    @Test
    fun incognitoTightensWithoutLoosening() {
        val policy = synthesizer.synthesize(
            editorInfo(InputType.TYPE_CLASS_TEXT, EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING),
            TypeNeoPrefs(learningWriteOn = true, personalRankingOn = true, touchCalibOn = true),
            hostSupportsComposing = true,
        )
        assertTrue(policy.isIncognito)
        assertEquals(PolicySynthesizer.CORE_ONLY_MASK, policy.readableSourceMask)
        assertFalse(policy.allowLearn)
        assertFalse(policy.allowPersonalRank)
        assertFalse(policy.allowTouchCalib)
        assertTrue(policy.askSingleTurnOnly)
        assertFalse(policy.allowClipHistoryWrite)

        val pwdIncognito = synthesizer.synthesize(
            editorInfo(
                InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD,
                EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING,
            ),
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        assertTrue(pwdIncognito.isPasswordOrPin)
        assertTrue(pwdIncognito.isIncognito)
        assertFalse(pwdIncognito.allowContextRead)
        assertFalse(pwdIncognito.allowClipHistoryWrite)
    }

    @Test
    fun userPrefsCanOnlyTightenNeverLoosen() {
        val tightened = synthesizer.synthesize(
            editorInfo(InputType.TYPE_CLASS_TEXT),
            TypeNeoPrefs(
                learningWriteOn = false,
                personalRankingOn = false,
                touchCalibOn = false,
                enWhitelistOn = false,
                autoCapsOn = false,
                suffixSuggestOn = false,
            ),
            hostSupportsComposing = false,
        )
        assertFalse(tightened.allowLearn)
        assertFalse(tightened.allowPersonalRank)
        assertFalse(tightened.allowTouchCalib)
        assertFalse(tightened.allowEnWhitelist)
        assertFalse(tightened.allowAutoCaps)
        assertFalse(tightened.allowSuffixSuggest)
        assertFalse(tightened.hostSupportsComposing)
    }
}
