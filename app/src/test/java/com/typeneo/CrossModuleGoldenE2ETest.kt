package com.typeneo

import com.typeneo.ai.PrivacySanitizer
import com.typeneo.contracts.AiActionTxn
import com.typeneo.contracts.AiTextClientPort
import com.typeneo.contracts.AsrRouterPort
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.AsrSessionHandle
import com.typeneo.contracts.AsrStreamListener
import com.typeneo.contracts.AudioCaptureMode
import com.typeneo.contracts.EffectiveRouteInfo
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.PendingIntentKind
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.SubPanelHost
import com.typeneo.contracts.SubPanelId
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.contracts.Utf16Range
import com.typeneo.contracts.VoicePostAction
import com.typeneo.contracts.VoiceTerminalState
import com.typeneo.contracts.WriteResult
import com.typeneo.di.PolicySynthesizer
import com.typeneo.ime.guard.EditorConnectionPort
import com.typeneo.ime.guard.EditorGuard
import com.typeneo.ime.host.EngineSessionBridge
import com.typeneo.ime.panels.AskAiPanelController
import com.typeneo.ime.panels.BigBangSelectionController
import com.typeneo.ime.panels.InMemoryAskBuffer
import com.typeneo.ime.panels.SystemClipboardPort
import com.typeneo.ime.topbar.SuffixSuggester
import com.typeneo.ime.topbar.TopBarActionCallbacks
import com.typeneo.ime.topbar.TopBarStateMachine
import com.typeneo.ime.voice.VoiceSessionController
import com.typeneo.ime.voice.VoiceSessionObserver
import com.typeneo.ime.voice.VoiceTerminalEvent
import com.typeneo.storage.InMemoryClipboardStore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.rust_ime_core.BackspaceOutcome
import uniffi.rust_ime_core.CandidateBatch
import uniffi.rust_ime_core.CandidateItem
import uniffi.rust_ime_core.CommitPlan
import uniffi.rust_ime_core.KeyInput
import uniffi.rust_ime_core.KeyRange
import uniffi.rust_ime_core.RangeConfidence
import uniffi.rust_ime_core.RerankCallback
import uniffi.rust_ime_core.SessionConfig
import uniffi.rust_ime_core.SyllableOption
import uniffi.rust_ime_core.InputTarget as RustTarget
import uniffi.rust_ime_core.WriteResult as RustWriteResult

/**
 * End-to-end cross-module golden tests verifying G-1, G-2, and Voice 5-terminal
 * `INTERRUPTED` wiring across `EditorGuard`, `TopBarStateMachine`, `VoiceSessionController`,
 * and `AskAiPanelController`.
 */
class CrossModuleGoldenE2ETest {

    private class FakeHostConnection : EditorConnectionPort {
        val text = StringBuilder()
        var cursor = 0
        val commits = mutableListOf<String>()

        override fun commitText(text: CharSequence, newCursorPosition: Int): Boolean {
            commits += text.toString()
            this.text.insert(cursor, text)
            cursor += text.length
            return true
        }

        override fun setComposingText(text: CharSequence, newCursorPosition: Int): Boolean = true
        override fun finishComposingText(): Boolean = true
        override fun deleteSurroundingText(beforeLength: Int, afterLength: Int): Boolean {
            val start = (cursor - beforeLength).coerceAtLeast(0)
            text.delete(start, cursor)
            cursor = start
            return true
        }

        override fun sendBackspaceKeyEvent(): Boolean = deleteSurroundingText(1, 0)
        override fun sendMoveCursorKeyEvent(delta: Int, extendSelection: Boolean): Boolean = true
        override fun getTextBeforeCursor(n: Int, flags: Int): CharSequence =
            text.substring((cursor - n).coerceAtLeast(0), cursor)

        override fun getTextAfterCursor(n: Int, flags: Int): CharSequence =
            text.substring(cursor, (cursor + n).coerceAtMost(text.length))

        override fun getSelectedText(flags: Int): CharSequence? = null
        override fun getCursorCapsMode(reqModes: Int): Int = 0
        override fun performEditorAction(editorAction: Int): Boolean = true
        override fun setSelection(start: Int, end: Int): Boolean {
            cursor = start
            return true
        }
    }

    private class FakePinnedFaSession : EngineSessionBridge {
        var inputRev = 1UL
        var batchId = 1UL
        var finishCalls = mutableListOf<Pair<Long, RustWriteResult>>()

        private fun makeBatch(): CandidateBatch = CandidateBatch(
            target = RustTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = inputRev,
            batchId = batchId,
            isReranked = false,
            defaultCandidateId = 100UL,
            items = listOf(
                CandidateItem(
                    candidateId = 100UL,
                    text = "你在发什么",
                    syllablePath = listOf("ni", "zd", "fa", "uf", "me"),
                    altPaths = emptyList(),
                    consumedKeys = KeyRange(0u, 10u),
                    wordSegments = emptyList(),
                    isFullCoverage = true,
                    isEnWhitelist = false,
                    sourceFlags = 1u,
                    allowedFlows = 1u,
                    score = -1.0f,
                ),
            ),
            activeDisplayPath = listOf("ni", "zd", "fa", "uf", "me"),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )

        override fun updateConfig(config: SessionConfig) = Unit
        override fun setRerankCallback(callback: RerankCallback?) = Unit
        override fun pushKey(key: KeyInput, contextBefore: String?, prevWord: String?): CandidateBatch {
            inputRev += 1UL; batchId += 1UL; return makeBatch()
        }

        override fun popKey(contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch()
        override fun redecode(contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch()
        override fun cancelRerank() = Unit
        override fun clearComposingWithSnapshot(): Long = 1L
        override fun restoreSnapshot(snapshotId: Long, contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch()
        override fun enumerateValidSyllables(slot: Int): List<SyllableOption> = emptyList()
        override fun lockSyllable(slot: Int, code: String, contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch()
        override fun pinChar(slot: Int, ch: String, contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch()
        override fun clearTempFilter(contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch()
        override fun unlockSlot(slot: Int, contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch()
        override fun unlockAll(contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch()
        override fun prepareCommit(inputRev: Long, batchId: Long, candidateId: Long): CommitPlan = CommitPlan(
            commitId = 42UL,
            target = RustTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = inputRev.toULong(),
            batchId = batchId.toULong(),
            candidateId = candidateId.toULong(),
            text = "你在发什么",
            consumedKeys = KeyRange(0u, 10u),
            wordSegments = emptyList(),
        )

        override fun finishCommit(
            commitId: Long,
            result: RustWriteResult,
            writtenRange: uniffi.rust_ime_core.Utf16Range?,
            rangeConfidence: RangeConfidence,
            monotonicTsMs: Long,
        ) {
            finishCalls += commitId to result
        }

        override fun reconcileCommitRange(
            commitId: Long,
            verifiedRange: uniffi.rust_ime_core.Utf16Range?,
            upgradePriorOptimistic: Boolean,
            monotonicTsMs: Long,
        ) = Unit

        override fun reconcileCommitRangesUpTo(
            upToCommitId: Long,
            verifiedRange: uniffi.rust_ime_core.Utf16Range?,
            monotonicTsMs: Long,
        ) = Unit

        override fun onBackspaceProgress(
            deletedRange: uniffi.rust_ime_core.Utf16Range,
            isContiguousSuffixFromTail: Boolean,
            monotonicTsMs: Long,
        ): BackspaceOutcome = BackspaceOutcome(0u, 0u, false)

        override fun onExternalEditOrInsert(affectedRange: uniffi.rust_ime_core.Utf16Range, monotonicTsMs: Long) = Unit
        override fun abortPendingRollbacks() = Unit
        override fun flushMaturedLearning(monotonicTsMs: Long) = Unit
        override fun endSession(monotonicTsMs: Long) = Unit
    }

    @Test
    fun g1_pinFaAndImmediateCommaCommitsSentenceAndCommaOnce() {
        val policy = PolicySynthesizer().synthesize(null, TypeNeoPrefs(), true)
        val conn = FakeHostConnection()
        val guard = EditorGuard(policy).apply {
            attachHost(1L, null, conn, policy, Utf16Range(0, 0))
        }
        val session = FakePinnedFaSession()
        val topBar = TopBarStateMachine(
            dispatcher = guard,
            editorGuard = guard,
            suffixSuggester = SuffixSuggester(),
            callbacks = object : TopBarActionCallbacks {
                override fun onSwitchToEnglish(target: InputTarget) = Unit
                override fun onOpenSubPanel(target: InputTarget, panelId: SubPanelId) = Unit
                override fun onPerformEnterAction(target: InputTarget) = Unit
                override fun onToast(message: String) = Unit
            },
        )
        topBar.attachSession(InputTarget.HOST_EDITOR, 1L, session, policy)
        topBar.onKeyInput(KeyInput.PhysicalKey("n", 1UL))
        topBar.submitIntent(PendingIntentKind.PUNCTUATION_AFTER_COMMIT, payload = "，")

        assertEquals("你在发什么，", conn.text.toString())
        assertEquals(listOf(42L to RustWriteResult.COMMITTED), session.finishCalls)
    }

    @Test
    fun g2_askAiTargetIsolationNeverWritesHostOnDraftOrCollapse() {
        val policy = PolicySynthesizer().synthesize(null, TypeNeoPrefs(), true)
        val conn = FakeHostConnection()
        val askBuf = InMemoryAskBuffer()
        val guard = EditorGuard(policy).apply {
            attachHost(7L, null, conn, policy, Utf16Range(0, 0))
            attachAsk(7L, askBuf, policy)
        }
        var recomputed = 0
        val askCtrl = AskAiPanelController(
            dispatcher = guard,
            askBuffer = askBuf,
            aiClient = object : AiTextClientPort {
                override fun streamRewrite(txn: AiActionTxn, styleId: String, onDelta: (Long, String) -> Unit, onComplete: (Long, String) -> Unit, onError: (Long, ProbeErrorKind, String) -> Unit) = Unit
                override fun streamAsk(txn: AiActionTxn, historyPairs: List<Pair<String, String>>, onDelta: (Long, String) -> Unit, onComplete: (Long, String) -> Unit, onError: (Long, ProbeErrorKind, String) -> Unit) = Unit
                override fun cancelRequest(aiTxnId: Long) = Unit
            },
            contextProvider = com.typeneo.ai.ContextProvider(guard),
            sanitizer = PrivacySanitizer(),
            systemClipboard = object : SystemClipboardPort {
                override fun setText(text: String) = Unit
                override fun getText(): String? = null
            },
            clipboardStore = InMemoryClipboardStore(),
            subPanelHost = object : SubPanelHost {
                override fun openPanel(panelId: SubPanelId, preserveTarget: Boolean) = Unit
                override fun closeToActiveKeyboard() = Unit
                override fun setAskPanelExpanded(expanded: Boolean) = Unit
                override fun setAskKeyboardDocked(docked: Boolean) = Unit
                override fun showToast(message: String) = Unit
            },
            onBatchRecomputeRequested = { _, _ -> recomputed++ },
            onTargetChanged = { guard.switchTarget(it) },
        )

        assertTrue(askCtrl.open())
        guard.commitText(InputTarget.ASK_PANEL, "你好123，")
        askCtrl.collapse()
        assertTrue(askCtrl.open())
        assertEquals("", conn.text.toString())
        assertTrue(askBuf.currentText().contains("你好123，"))
        assertTrue(recomputed >= 0)
    }

    @Test
    fun firstChineseSoftKeyInterruptsPendingVoiceWaitAndPreventsLateWrite() {
        val policy = PolicySynthesizer().synthesize(null, TypeNeoPrefs(), true)
        val conn = FakeHostConnection()
        var lateListener: AsrStreamListener? = null
        val terminals = mutableListOf<VoiceTerminalEvent>()

        val asrRouter = object : AsrRouterPort {
            override fun startSession(sessionId: Long, voiceTxnId: Long, captureId: Long, hotwordProvider: (AsrScopeTag) -> List<String>, listener: AsrStreamListener): AsrSessionHandle {
                lateListener = listener
                return AsrSessionHandle(
                    route = EffectiveRouteInfo(com.typeneo.contracts.AiScene.ONLINE_ASR, RouteBinding.SystemNativeAsr, "sys", AsrScopeTag.SYSTEM_ASR, "ok", true),
                    captureMode = AudioCaptureMode.SYSTEM_OWNED_MIC,
                    pcmSinkPipe = null,
                    supportsPostReleaseBatchFallback = false,
                )
            }

            override fun reportDroppedFrames(voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long) = Unit
            override fun finishAudio(voiceTxnId: Long, captureId: Long, deadlineMs: Long) = Unit
            override fun cancelSession(voiceTxnId: Long, captureId: Long) = Unit
            override fun runVoicePostProcess(sessionId: Long, voiceTxnId: Long, action: VoicePostAction, targetLangCode: String?, finalAsrText: String, timeoutMs: Long, onSuccess: (Long, String, String) -> Unit, onTimeoutOrFail: (Long, String) -> Unit) = Unit
            override fun cancelVoicePostProcess(voiceTxnId: Long) = Unit
        }

        lateinit var voiceCtrl: VoiceSessionController
        val guard = EditorGuard(
            initialPolicy = policy,
            onExternalEditListener = { target, reason -> voiceCtrl.onExternalOrManualEdit(target, reason) },
        ).apply {
            attachHost(99L, null, conn, policy, Utf16Range(0, 0))
        }
        voiceCtrl = VoiceSessionController(
            dispatcher = guard,
            asrRouter = asrRouter,
            observer = object : VoiceSessionObserver {
                override fun onTerminal(event: VoiceTerminalEvent) {
                    terminals += event
                }
            },
        )

        val txn = voiceCtrl.startVoiceSession()
        // First Chinese soft-key push emits onExternalOrManualEdit -> MUST immediately interrupt!
        guard.onExternalOrManualEdit(InputTarget.HOST_EDITOR, "zh_soft_key")
        assertEquals(1, terminals.size)
        assertEquals(VoiceTerminalState.INTERRUPTED, terminals[0].terminalState)

        // Late ASR final callback MUST be ignored and never write to host!
        lateListener?.onFinal(txn.voiceTxnId, txn.captureId, "迟到的语音结果", 999L)
        assertEquals("", conn.text.toString())
        assertTrue(conn.commits.isEmpty())
    }

    @Test
    fun bigBangPreservesExactNewlinesAndSpacesInCrossModuleFlow() {
        val sample = "第一行  空格\n第二行\n  缩进"
        val bb = BigBangSelectionController(InputTarget.HOST_EDITOR, sample)
        bb.onPointerDown(0)
        bb.onPointerMove(bb.tokens.lastIndex)
        bb.onPointerUp()
        assertEquals(sample, bb.selectedText())
        assertFalse(bb.isDragging)
    }
}
