package com.typeneo

import android.text.InputType
import android.view.inputmethod.EditorInfo
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.di.PolicySynthesizer
import com.typeneo.di.filterHotwordsForScope
import com.typeneo.dict.LocalEcoConstants
import com.typeneo.dict.LocalEcoEntry
import com.typeneo.dict.LocalEcoLexiconSink
import com.typeneo.dict.LocalEcoScanner
import com.typeneo.dict.LocalEcoSyncCoordinator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class Wave3HostWiringAndGoldenE2ETest {

    @Test
    fun hotwordPolicyGateEnforcesSwitchesAndBlocksContactsEverywhere() {
        val scanner = LocalEcoScanner(
            contactsSource = { listOf("张秘书", "王老板") },
            appsSource = { listOf("微信", "飞书") },
        )
        val sink = object : LocalEcoLexiconSink {
            val saved = mutableMapOf<Int, List<LocalEcoEntry>>()
            override fun replaceSourceEntries(sourceFlag: Int, entries: List<LocalEcoEntry>) {
                saved[sourceFlag] = entries
            }
        }
        val eco = LocalEcoSyncCoordinator(
            scanner = scanner,
            sink = sink,
            defaultAppAllowedFlows = LocalEcoConstants.FLOW_LOCAL_DECODE or
                LocalEcoConstants.FLOW_OFFLINE_ASR_HOTWORD or
                LocalEcoConstants.FLOW_CLOUD_ASR_HOTWORD or
                LocalEcoConstants.FLOW_SYSTEM_ASR_HOTWORD,
        )
        eco.sync()

        val rustWords = { _: AsrScopeTag, _: Int -> listOf("TypeNeo", "小鹤双拼") }

        // Default prefs: cloud hotword OFF -> empty!
        val defaultPrefs = TypeNeoPrefs()
        assertTrue(filterHotwordsForScope(defaultPrefs, AsrScopeTag.CLOUD_ASR, rustWords, eco).isEmpty())

        // Offline hotword ON -> returns Rust + App words, ZERO contacts
        val offlineWords = filterHotwordsForScope(defaultPrefs, AsrScopeTag.OFFLINE_SENSEVOICE, rustWords, eco)
        assertEquals(listOf("TypeNeo", "小鹤双拼", "微信", "飞书"), offlineWords)
        assertFalse(offlineWords.contains("张秘书"))
        assertFalse(offlineWords.contains("王老板"))

        // Offline hotword explicitly disabled -> empty
        val noOffline = defaultPrefs.copy(hotwordToOfflineAsrOn = false)
        assertTrue(filterHotwordsForScope(noOffline, AsrScopeTag.OFFLINE_SENSEVOICE, rustWords, eco).isEmpty())

        // Cloud hotword explicitly enabled -> returns Rust + App words, STILL ZERO contacts!
        val cloudOn = defaultPrefs.copy(hotwordToCloudAsrOn = true)
        val cloudWords = filterHotwordsForScope(cloudOn, AsrScopeTag.CLOUD_ASR, rustWords, eco)
        assertEquals(listOf("TypeNeo", "小鹤双拼", "微信", "飞书"), cloudWords)
        assertFalse(cloudWords.contains("张秘书"))
        assertFalse(cloudWords.contains("王老板"))
    }

    @Test
    fun passwordBoxHardIsolatesAllSensitiveCapabilities() {
        val synth = PolicySynthesizer()
        val pwd = EditorInfo().apply {
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
        }
        val policy = synth.synthesize(
            editorInfo = pwd,
            prefs = TypeNeoPrefs(
                hotwordToCloudAsrOn = true,
                learningWriteOn = true,
                personalRankingOn = true,
                touchCalibOn = true,
            ),
            hostSupportsComposing = false,
        )
        assertTrue(policy.isPasswordOrPin)
        assertFalse(policy.allowVoice)
        assertFalse(policy.allowRewrite)
        assertFalse(policy.allowAskAi)
        assertFalse(policy.allowLearn)
        assertFalse(policy.allowClipHistoryWrite)
        assertFalse(policy.allowSuffixSuggest)
    }
}
