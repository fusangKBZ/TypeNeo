package com.typeneo.di

import android.text.InputType
import android.view.inputmethod.EditorInfo
import com.typeneo.contracts.DefaultKeyboardKind
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.PolicySynthesizerPort
import com.typeneo.contracts.TypeNeoPrefs
import java.util.concurrent.atomic.AtomicLong

/**
 * Implements C-6 unified policy intersection:
 * EffectivePolicy = BaseTypePolicy(inputType, variation) ∩ IncognitoOverride ∩ UserPrefs ∩ HostCapabilities
 * UserPrefs can only tighten protection, never loosen system hard limits.
 */
class PolicySynthesizer : PolicySynthesizerPort {

    private val revCounter = AtomicLong(0L)

    override fun synthesize(
        editorInfo: EditorInfo?,
        prefs: TypeNeoPrefs,
        hostSupportsComposing: Boolean,
    ): InputCapabilityPolicy {
        val inputType = editorInfo?.inputType ?: (InputType.TYPE_CLASS_TEXT)
        val inputClass = inputType and InputType.TYPE_MASK_CLASS
        val variation = inputType and InputType.TYPE_MASK_VARIATION
        val imeOptions = editorInfo?.imeOptions ?: 0

        val isPassword = when (inputClass) {
            InputType.TYPE_CLASS_TEXT -> variation == InputType.TYPE_TEXT_VARIATION_PASSWORD ||
                variation == InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD ||
                variation == InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD
            InputType.TYPE_CLASS_NUMBER -> variation == InputType.TYPE_NUMBER_VARIATION_PASSWORD
            else -> false
        }

        val isEmail = inputClass == InputType.TYPE_CLASS_TEXT && (
            variation == InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS ||
                variation == InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS
            )
        val isUri = inputClass == InputType.TYPE_CLASS_TEXT &&
            variation == InputType.TYPE_TEXT_VARIATION_URI
        val isNumber = inputClass == InputType.TYPE_CLASS_NUMBER
        val isPhone = inputClass == InputType.TYPE_CLASS_PHONE
        val isIncognito = (imeOptions and EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING) != 0

        // 1. BaseTypePolicy
        val defaultKeyboard = when {
            isNumber || isPhone -> DefaultKeyboardKind.NUM_123
            isPassword || isEmail || isUri -> DefaultKeyboardKind.EN_26
            else -> DefaultKeyboardKind.RESTORE_LAST
        }
        val baseAllowAutoCaps = !isPassword && !isEmail && !isUri && !isNumber && !isPhone
        val baseAllowSuffixSuggest = isEmail || isUri || (!isPassword && !isNumber && !isPhone)
        val baseAllowContextRead = !isPassword
        val baseReadableMask = if (isPassword || isEmail || isUri || isNumber || isPhone) {
            CORE_ONLY_MASK
        } else {
            ALL_SOURCES_MASK
        }
        val baseAllowLearn = !isPassword && !isEmail && !isUri && !isNumber && !isPhone
        val baseAllowPersonalRank = !isPassword && !isEmail && !isUri && !isNumber && !isPhone
        val baseAllowTouchCalib = !isPassword && !isEmail && !isUri && !isNumber && !isPhone
        val baseAllowEnWhitelist = !isPassword && !isEmail && !isUri && !isNumber && !isPhone
        val baseAllowVoice = !isPassword && !isNumber && !isPhone
        val baseAllowRewrite = !isPassword && !isNumber && !isPhone
        val baseAllowAskAi = !isPassword && !isNumber && !isPhone
        val baseAskEmptyPrompt = isEmail || isUri
        val baseAllowClipAutoPresent = !isPassword
        val baseAllowClipHistoryWrite = !isPassword

        // 2. IncognitoOverride (tighten only)
        val incAllowLearn = baseAllowLearn && !isIncognito
        val incAllowPersonalRank = baseAllowPersonalRank && !isIncognito
        val incAllowTouchCalib = baseAllowTouchCalib && !isIncognito
        val incReadableMask = if (isIncognito) CORE_ONLY_MASK else baseReadableMask
        val incAskSingleTurnOnly = isIncognito
        val incAllowClipHistoryWrite = baseAllowClipHistoryWrite && !isIncognito

        // 3. UserPrefs (tighten only, never loosen)
        val finalAllowAutoCaps = baseAllowAutoCaps && prefs.autoCapsOn
        val finalAllowSuffixSuggest = baseAllowSuffixSuggest && prefs.suffixSuggestOn
        val finalAllowLearn = incAllowLearn && prefs.learningWriteOn
        val finalAllowPersonalRank = incAllowPersonalRank && prefs.personalRankingOn
        val finalAllowTouchCalib = incAllowTouchCalib && prefs.touchCalibOn
        val finalAllowEnWhitelist = baseAllowEnWhitelist && prefs.enWhitelistOn

        // 4. HostCapabilities
        val finalHostSupportsComposing = hostSupportsComposing && !isPassword

        return InputCapabilityPolicy(
            policyRev = revCounter.incrementAndGet(),
            isPasswordOrPin = isPassword,
            isIncognito = isIncognito,
            defaultKeyboard = defaultKeyboard,
            allowAutoCaps = finalAllowAutoCaps,
            allowSuffixSuggest = finalAllowSuffixSuggest,
            allowContextRead = baseAllowContextRead,
            readableSourceMask = incReadableMask,
            allowLearn = finalAllowLearn,
            allowPersonalRank = finalAllowPersonalRank,
            allowTouchCalib = finalAllowTouchCalib,
            allowEnWhitelist = finalAllowEnWhitelist,
            allowVoice = baseAllowVoice,
            allowRewrite = baseAllowRewrite,
            allowAskAi = baseAllowAskAi,
            askDefaultEmptyPrompt = baseAskEmptyPrompt,
            askSingleTurnOnly = incAskSingleTurnOnly,
            allowClipAutoPresent = baseAllowClipAutoPresent,
            allowClipHistoryWrite = incAllowClipHistoryWrite,
            hostSupportsComposing = finalHostSupportsComposing,
        )
    }

    companion object {
        const val CORE_ONLY_MASK: Int = 1 shl 0
        const val ALL_SOURCES_MASK: Int = 0b11111
    }
}
