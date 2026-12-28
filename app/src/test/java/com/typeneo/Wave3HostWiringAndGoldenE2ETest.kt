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
import com.typeneo.ime.capsule.CapsuleSyncState
import com.typeneo.ime.capsule.FloatCapsuleController
import com.typeneo.ime.capsule.FloatOverlayHostPort
import com.typeneo.ime.guard.EditorGuard
import com.typeneo.ime.panels.InMemoryAskBuffer
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.PermissionProxyPort
import com.typeneo.contracts.RuntimePermissionKind
import com.typeneo.contracts.WriteResult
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
        assertTrue(policy.allowClipAutoPresent)
        assertTrue(policy.allowClipHistoryWrite)
        assertFalse(policy.allowSuffixSuggest)
    }

    @Test
    fun g2DualTargetEditorGuardIsolatesAskPanelFromHostEditor() {
        val synth = PolicySynthesizer()
        val policy = synth.synthesize(null, TypeNeoPrefs(), hostSupportsComposing = true)
        val guard = EditorGuard(initialPolicy = policy, clockMs = { 1_000L })
        val askBuffer = InMemoryAskBuffer()
        guard.attachAsk(sessionId = 77L, buffer = askBuffer, policy = policy)
        guard.switchTarget(InputTarget.ASK_PANEL)

        val result = guard.commitText(InputTarget.ASK_PANEL, "追问测试")
        assertEquals(WriteResult.COMMITTED, result.result)
        assertEquals("追问测试", askBuffer.currentText())
        assertEquals(InputTarget.ASK_PANEL, guard.currentTarget())
        // Closing/switching back to HOST_EDITOR must never corrupt askBuffer
        guard.switchTarget(InputTarget.HOST_EDITOR)
        assertEquals("追问测试", askBuffer.currentText())
    }

    @Test
    fun passwordBoxSuppressesFloatCapsuleEvenWhenPrefEnabled() {
        val prefs = com.typeneo.di.InMemoryPrefStore(TypeNeoPrefs(floatCapsuleOn = true))
        var showing = false
        val host = object : FloatOverlayHostPort {
            override val isShowing: Boolean get() = showing
            override fun show(x: Int, y: Int, onClick: () -> Unit, onDragTo: (Int, Int) -> Unit) { showing = true }
            override fun updatePosition(x: Int, y: Int) = Unit
            override fun hide() { showing = false }
        }
        val proxy = object : PermissionProxyPort {
            override fun isGranted(permission: RuntimePermissionKind): Boolean = true
            override fun requestPermission(permission: RuntimePermissionKind, rationale: String, onResult: (Boolean) -> Unit) = onResult(true)
        }
        val capsule = FloatCapsuleController(prefs, proxy, host)
        assertEquals(CapsuleSyncState.VISIBLE, capsule.sync(suppressForSensitiveInput = false))
        assertEquals(CapsuleSyncState.HIDDEN_SENSITIVE_INPUT, capsule.sync(suppressForSensitiveInput = true))
        assertFalse(showing)
    }
}
