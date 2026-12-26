package com.typeneo.ime

import android.text.InputType
import android.view.inputmethod.EditorInfo
import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.PendingIntentKind
import com.typeneo.contracts.RangeConfidence
import com.typeneo.contracts.SubPanelId
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.contracts.Utf16Range
import com.typeneo.contracts.WriteOutcome
import com.typeneo.contracts.WriteResult
import com.typeneo.di.PolicySynthesizer
import com.typeneo.ime.host.EngineSessionBridge
import com.typeneo.ime.topbar.ComposingPhase
import com.typeneo.ime.topbar.TopBarActionCallbacks
import com.typeneo.ime.topbar.TopBarStateMachine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.rust_ime_core.BackspaceOutcome
import uniffi.rust_ime_core.CandidateBatch
import uniffi.rust_ime_core.CandidateItem
import uniffi.rust_ime_core.CommitPlan
import uniffi.rust_ime_core.InputTarget as RustInputTarget
import uniffi.rust_ime_core.KeyInput
import uniffi.rust_ime_core.KeyRange as RustKeyRange
import uniffi.rust_ime_core.RangeConfidence as RustRangeConfidence
import uniffi.rust_ime_core.RerankCallback
import uniffi.rust_ime_core.SessionConfig
import uniffi.rust_ime_core.SyllableOption
import uniffi.rust_ime_core.Utf16Range as RustUtf16Range
import uniffi.rust_ime_core.WriteResult as RustWriteResult

class TopBarStateMachineTest {

    private val policySynth = PolicySynthesizer()
    private val normalPolicy = policySynth.synthesize(
        EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT },
        TypeNeoPrefs(),
        hostSupportsComposing = true,
    )

    private class FakeDispatcher(
        private val policy: com.typeneo.contracts.InputCapabilityPolicy,
    ) : InputActionDispatcher {
        val committedTexts = mutableListOf<String>()
        var nextWriteResult: WriteResult = WriteResult.COMMITTED
        var editVersion: Long = 1L

        override fun currentTarget(): InputTarget = InputTarget.HOST_EDITOR
        override fun currentPolicy() = policy
        override fun snapshot(target: InputTarget) = com.typeneo.contracts.EditorSnapshot(
            target = target,
            sessionId = 1L,
            editVersion = editVersion,
            policyRev = policy.policyRev,
            editorInfo = null,
            selection = Utf16Range(0, 0),
            fullDraftHash = null,
            contextWindowHash = null,
        )

        override fun onExternalOrManualEdit(target: InputTarget, reason: String) {
            editVersion++
        }

        override fun commitText(target: InputTarget, text: String, newCursorPosition: Int): WriteOutcome {
            if (nextWriteResult == WriteResult.COMMITTED) {
                committedTexts.add(text)
            }
            return WriteOutcome(
                result = nextWriteResult,
                writtenRange = if (nextWriteResult == WriteResult.COMMITTED) Utf16Range(0, text.length) else null,
                rangeConfidence = if (nextWriteResult == WriteResult.COMMITTED) RangeConfidence.OPTIMISTIC else RangeConfidence.UNKNOWN,
                monotonicTsMs = 100L,
            )
        }

        override fun setComposingText(target: InputTarget, text: String) =
            WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.UNKNOWN, 100L)

        override fun finishComposingText(target: InputTarget) =
            WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.UNKNOWN, 100L)

        override fun deleteGraphemesBefore(target: InputTarget, count: com.typeneo.contracts.GraphemeCount) =
            WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.UNKNOWN, 100L)

        override fun moveCursorByGraphemes(target: InputTarget, delta: Int, extendSelection: Boolean) = true
        override fun getTextBeforeCursor(target: InputTarget, maxChars: Int) = com.typeneo.contracts.ReadResult.Ok("")
        override fun getSelectedText(target: InputTarget) = com.typeneo.contracts.ReadResult.Ok("")
        override fun getDraftWithScope(target: InputTarget) = com.typeneo.contracts.ScopedRead.FullText("", 0L)
        override fun getCursorCapsMode(target: InputTarget) = 0
        override fun performEditorAction(target: InputTarget, imeAction: Int) = true
        override fun commitCrossTargetToHost(expectedHostSessionId: Long, text: String) =
            commitText(InputTarget.HOST_EDITOR, text, 1)
    }

    private class FakeSession(
        val sessionId: Long = 1L,
        var target: RustInputTarget = RustInputTarget.HOST_EDITOR,
    ) : EngineSessionBridge {
        var prepareCalls = 0
        var lastPreparedBatchId: Long = -1L
        var lastPreparedCandidateId: Long = -1L
        val finishedResults = mutableListOf<RustWriteResult>()
        val planMap = mutableMapOf<Pair<Long, Long>, Pair<String, RustKeyRange>>()
        var redecodeBatch: CandidateBatch? = null
        var nextCommitId = 1L
        var cancelledRerankCount = 0

        override fun pushKey(key: KeyInput, contextBefore: String?, prevWord: String?): CandidateBatch =
            error("Not needed in this test")

        override fun popKey(contextBefore: String?, prevWord: String?): CandidateBatch =
            error("Not needed in this test")

        override fun redecode(contextBefore: String?, prevWord: String?): CandidateBatch =
            redecodeBatch ?: error("redecodeBatch not configured")

        override fun lockSyllable(slot: Int, code: String, contextBefore: String?, prevWord: String?): CandidateBatch =
            error("Not needed in this test")

        override fun pinChar(slot: Int, ch: String, contextBefore: String?, prevWord: String?): CandidateBatch =
            error("Not needed in this test")

        override fun clearTempFilter(contextBefore: String?, prevWord: String?): CandidateBatch =
            error("Not needed in this test")

        override fun unlockSlot(slot: Int, contextBefore: String?, prevWord: String?): CandidateBatch =
            error("Not needed in this test")

        override fun unlockAll(contextBefore: String?, prevWord: String?): CandidateBatch =
            error("Not needed in this test")

        override fun enumerateValidSyllables(slot: Int): List<SyllableOption> = emptyList()
        override fun clearComposingWithSnapshot(): Long = 99L
        override fun restoreSnapshot(snapshotId: Long, contextBefore: String?, prevWord: String?): CandidateBatch =
            error("Not needed in this test")

        override fun prepareCommit(inputRev: Long, batchId: Long, candidateId: Long): CommitPlan {
            prepareCalls++
            lastPreparedBatchId = batchId
            lastPreparedCandidateId = candidateId
            val (text, range) = planMap[batchId to candidateId] ?: ("fallback" to RustKeyRange(0u, 0u))
            return CommitPlan(
                commitId = (nextCommitId++).toULong(),
                target = target,
                sessionId = sessionId.toULong(),
                inputRev = inputRev.toULong(),
                batchId = batchId.toULong(),
                candidateId = candidateId.toULong(),
                text = text,
                consumedKeys = range,
                wordSegments = emptyList(),
            )
        }

        override fun finishCommit(
            commitId: Long,
            result: RustWriteResult,
            writtenRange: RustUtf16Range?,
            rangeConfidence: RustRangeConfidence,
            monotonicTsMs: Long,
        ) {
            finishedResults.add(result)
        }

        override fun reconcileCommitRange(commitId: Long, verifiedRange: RustUtf16Range?, upgradePriorOptimistic: Boolean, monotonicTsMs: Long) = Unit
        override fun reconcileCommitRangesUpTo(upToCommitId: Long, verifiedRange: RustUtf16Range?, monotonicTsMs: Long) = Unit
        override fun onBackspaceProgress(deletedRange: RustUtf16Range, isContiguousSuffixFromTail: Boolean, monotonicTsMs: Long) =
            BackspaceOutcome(0u, 0u, false)
        override fun onExternalEditOrInsert(affectedRange: RustUtf16Range, monotonicTsMs: Long) = Unit
        override fun flushMaturedLearning(monotonicTsMs: Long) = Unit
        override fun abortPendingRollbacks() = Unit
        override fun cancelRerank() {
            cancelledRerankCount++
        }
        override fun setRerankCallback(callback: RerankCallback?) = Unit
        override fun updateConfig(config: SessionConfig) = Unit
        override fun endSession(monotonicTsMs: Long) = Unit
    }

    private fun cand(id: Long, text: String, endKey: Int, full: Boolean = true) = CandidateItem(
        candidateId = id.toULong(),
        text = text,
        syllablePath = listOf("ni", "zd"),
        altPaths = emptyList(),
        consumedKeys = RustKeyRange(0u, endKey.toUInt()),
        wordSegments = emptyList(),
        isFullCoverage = full,
        isEnWhitelist = false,
        sourceFlags = 1u,
        allowedFlows = 1u,
        score = 0f,
    )

    @Test
    fun g1PinFaThenImmediateCommaViaPendingInputIntentOutputsFullSentence() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val session = FakeSession(sessionId = 1L)
        session.planMap[20L to 201L] = "你在发什么" to RustKeyRange(0u, 10u)

        val sm = TopBarStateMachine(dispatcher, editorGuard = null, clockMs = { 500L })
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, session, normalPolicy)

        // Initial batch rev=1: "你在打什么"
        val rev1Batch = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 1UL,
            batchId = 10UL,
            isReranked = false,
            defaultCandidateId = 101UL,
            items = listOf(cand(101L, "你在打什么", 10)),
            activeDisplayPath = listOf("ni", "zd", "da", "uf", "me"),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )
        sm.onFirstPassBatchArrived(rev1Batch)

        // Pin "发" asynchronously -> rev=2 first-pass NOT arrived yet!
        sm.onPinChar(slot = 2, ch = "发", asyncFirstPass = true)

        // Immediately tap comma ',' BEFORE rev=2 first-pass returns!
        val queued = sm.submitIntent(PendingIntentKind.PUNCTUATION_AFTER_COMMIT, payload = "，")
        assertTrue(queued)
        assertTrue("Must NOT commit stale rev=1 batch before rev=2 arrives", dispatcher.committedTexts.isEmpty())

        // A rerank batch must NOT trigger the waiting PendingInputIntent (first-pass only!)
        val rev2Rerank = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 2UL,
            batchId = 21UL,
            isReranked = true,
            defaultCandidateId = 202UL,
            items = listOf(cand(202L, "WRONG_RERANK", 10)),
            activeDisplayPath = listOf("ni", "zd", "fa", "uf", "me"),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )
        sm.onRerankBatch(rev2Rerank)
        assertTrue("Rerank must not consume PendingInputIntent", dispatcher.committedTexts.isEmpty())

        // Now rev=2 FIRST-PASS arrives with "你在发什么" (even with prefix "你在" present in list!)
        val rev2FirstPass = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 2UL,
            batchId = 20UL,
            isReranked = false,
            defaultCandidateId = 201UL,
            items = listOf(
                cand(201L, "你在发什么", 10, full = true),
                cand(209L, "你在", 4, full = false),
            ),
            activeDisplayPath = listOf("ni", "zd", "fa", "uf", "me"),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )
        sm.onFirstPassBatchArrived(rev2FirstPass)

        // Outputs exact full sentence + comma with 0 tail keys remaining!
        assertEquals(listOf("你在发什么", "，"), dispatcher.committedTexts)
        assertEquals(ComposingPhase.IDLE, sm.uiState.value.composingPhase)
        assertEquals(listOf(RustWriteResult.COMMITTED), session.finishedResults)
    }

    @Test
    fun oddTailGuardAllowsSpacePrefixCommitAndBlocksPunctuationSwipeUpSwitchEnAndPanel() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val session = FakeSession(sessionId = 1L)
        session.planMap[1L to 1L] = "小" to RustKeyRange(0u, 2u)
        session.redecodeBatch = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 2UL,
            batchId = 2UL,
            isReranked = false,
            defaultCandidateId = null,
            items = emptyList(),
            activeDisplayPath = emptyList(),
            hasOddTailKey = true,
            oddTailDisplay = "GH",
        )

        var switchedEn = false
        var openedPanel = false
        val sm = TopBarStateMachine(
            dispatcher = dispatcher,
            editorGuard = null,
            callbacks = object : TopBarActionCallbacks {
                override fun onSwitchToEnglish(target: InputTarget) {
                    switchedEn = true
                }

                override fun onOpenSubPanel(target: InputTarget, panelId: SubPanelId) {
                    openedPanel = true
                }
            },
        )
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, session, normalPolicy)

        // ZX BN GH -> 2 even keys ("小") + 1 odd tail key ("GH")
        sm.onFirstPassBatchArrived(
            CandidateBatch(
                target = RustInputTarget.HOST_EDITOR,
                sessionId = 1UL,
                inputRev = 1UL,
                batchId = 1UL,
                isReranked = false,
                defaultCandidateId = 1UL,
                items = listOf(cand(1L, "小", 2, full = true)),
                activeDisplayPath = listOf("xn"),
                hasOddTailKey = true,
                oddTailDisplay = "GH",
            ),
        )

        // Punctuation, swipe-up symbol, switch-en, switch-panel MUST be blocked!
        assertFalse(sm.submitIntent(PendingIntentKind.PUNCTUATION_AFTER_COMMIT, payload = "，"))
        assertFalse(sm.submitIntent(PendingIntentKind.SWIPE_UP_SYMBOL_AFTER_COMMIT, payload = "!"))
        assertFalse(sm.submitIntent(PendingIntentKind.SWITCH_TO_EN))
        assertFalse(sm.submitIntent(PendingIntentKind.SWITCH_SUB_PANEL, targetPanel = SubPanelId.NUMPAD_123))
        assertFalse(switchedEn)
        assertFalse(openedPanel)
        assertTrue(dispatcher.committedTexts.isEmpty())
        assertNotNull(sm.uiState.value.statusHint)

        // Space MUST commit "小" consuming [0, 2) and KEEP odd tail "GH"!
        assertTrue(sm.submitIntent(PendingIntentKind.SPACE_COMMIT))
        assertEquals(listOf("小"), dispatcher.committedTexts)
        assertTrue(sm.uiState.value.hasOddTailKey)
        assertEquals(ComposingPhase.COMPOSING, sm.uiState.value.composingPhase)
        assertEquals("GH", sm.uiState.value.pinyinSegments.last().display)
    }

    @Test
    fun uncertainWriteResultNeverSilentlyRetries() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val session = FakeSession(sessionId = 1L)
        session.planMap[1L to 1L] = "你好" to RustKeyRange(0u, 4u)

        val sm = TopBarStateMachine(dispatcher, editorGuard = null)
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, session, normalPolicy)
        sm.onFirstPassBatchArrived(
            CandidateBatch(
                target = RustInputTarget.HOST_EDITOR,
                sessionId = 1UL,
                inputRev = 1UL,
                batchId = 1UL,
                isReranked = false,
                defaultCandidateId = 1UL,
                items = listOf(cand(1L, "你好", 4)),
                activeDisplayPath = listOf("ni", "hc"),
                hasOddTailKey = false,
                oddTailDisplay = null,
            ),
        )

        dispatcher.nextWriteResult = WriteResult.UNCERTAIN
        assertFalse(sm.submitIntent(PendingIntentKind.SPACE_COMMIT))
        assertEquals(1, session.prepareCalls)
        assertEquals(listOf(RustWriteResult.UNCERTAIN), session.finishedResults)
        assertTrue(sm.uiState.value.uncertainCommitPending)

        // Subsequent Space tap MUST NOT auto-retry prepareCommit or commitText!
        dispatcher.nextWriteResult = WriteResult.COMMITTED
        assertFalse(sm.submitIntent(PendingIntentKind.SPACE_COMMIT))
        assertEquals("UNCERTAIN must NEVER silently retry!", 1, session.prepareCalls)
        assertTrue(dispatcher.committedTexts.isEmpty())

        // After user explicitly acknowledges/clears uncertain state, committing works again.
        sm.acknowledgeUncertainCommit()
        assertFalse(sm.uiState.value.uncertainCommitPending)
        assertTrue(sm.submitIntent(PendingIntentKind.SPACE_COMMIT))
        assertEquals(2, session.prepareCalls)
        assertEquals(listOf("你好"), dispatcher.committedTexts)
    }

    @Test
    fun actionDownSnapshotProtectsAgainstLateRerank() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val session = FakeSession(sessionId = 1L)
        session.planMap[10L to 101L] = "首轮首选" to RustKeyRange(0u, 4u)
        session.planMap[11L to 202L] = "精排篡位" to RustKeyRange(0u, 4u)

        val sm = TopBarStateMachine(dispatcher, editorGuard = null)
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, session, normalPolicy)

        val firstPass = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 1UL,
            batchId = 10UL,
            isReranked = false,
            defaultCandidateId = 101UL,
            items = listOf(cand(101L, "首轮首选", 4)),
            activeDisplayPath = listOf("ni", "hc"),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )
        sm.onFirstPassBatchArrived(firstPass)

        // Pointer ACTION_DOWN captures immutable VisibleBatchRef for batch 10
        val ref = sm.onActionDown()
        assertNotNull(ref)
        assertEquals(10L, ref!!.batchId)
        assertEquals(101L, ref.defaultCandidateId)

        // Late rerank batch 11 arrives while finger is still down!
        val reranked = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 1UL,
            batchId = 11UL,
            isReranked = true,
            defaultCandidateId = 202UL,
            items = listOf(cand(202L, "精排篡位", 4)),
            activeDisplayPath = listOf("ni", "hc"),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )
        sm.onRerankBatch(reranked)

        // Commit MUST use held batch 10 candidate 101, NOT late rerank batch 11!
        val outcome = sm.onCandidateClicked(101L)
        assertEquals(WriteResult.COMMITTED, outcome?.result)
        assertEquals(10L, session.lastPreparedBatchId)
        assertEquals(101L, session.lastPreparedCandidateId)
        assertEquals(listOf("首轮首选"), dispatcher.committedTexts)
    }

    @Test
    fun spotEditFirstSpaceConfirmsLocalEditOnlySecondSpaceCommits() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val session = FakeSession(sessionId = 1L)
        session.planMap[1L to 1L] = "你在发什么" to RustKeyRange(0u, 10u)

        val sm = TopBarStateMachine(dispatcher, editorGuard = null)
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, session, normalPolicy)
        sm.onFirstPassBatchArrived(
            CandidateBatch(
                target = RustInputTarget.HOST_EDITOR,
                sessionId = 1UL,
                inputRev = 1UL,
                batchId = 1UL,
                isReranked = false,
                defaultCandidateId = 1UL,
                items = listOf(cand(1L, "你在发什么", 10)),
                activeDisplayPath = listOf("ni", "zd", "fa", "uf", "me"),
                hasOddTailKey = false,
                oddTailDisplay = null,
            ),
        )

        sm.openSpotEdit(2)
        assertEquals(ComposingPhase.SPOT_EDIT, sm.uiState.value.composingPhase)

        // First space exits SPOT_EDIT without committing whole sentence
        assertTrue(sm.submitIntent(PendingIntentKind.SPACE_COMMIT))
        assertEquals(ComposingPhase.COMPOSING, sm.uiState.value.composingPhase)
        assertTrue(dispatcher.committedTexts.isEmpty())

        // Second space commits whole sentence
        assertTrue(sm.submitIntent(PendingIntentKind.SPACE_COMMIT))
        assertEquals(listOf("你在发什么"), dispatcher.committedTexts)
        assertEquals(ComposingPhase.IDLE, sm.uiState.value.composingPhase)
    }

    @Test
    fun candidateExpandedKeepsCandidateModeAndAutoClosesWhenCleared() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val session = FakeSession(sessionId = 1L)
        session.planMap[1L to 1L] = "你在打什么" to RustKeyRange(0u, 10u)

        val sm = TopBarStateMachine(dispatcher, editorGuard = null)
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, session, normalPolicy)
        sm.onFirstPassBatchArrived(
            CandidateBatch(
                target = RustInputTarget.HOST_EDITOR,
                sessionId = 1UL,
                inputRev = 1UL,
                batchId = 1UL,
                isReranked = false,
                defaultCandidateId = 1UL,
                items = listOf(cand(1L, "你在打什么", 10)),
                activeDisplayPath = listOf("ni", "zd", "da", "uf", "me"),
                hasOddTailKey = false,
                oddTailDisplay = null,
            ),
        )

        sm.openSubPanelHeader(com.typeneo.contracts.SubPanelId.CANDIDATE_EXPANDED, "全部候选")
        assertEquals(com.typeneo.ime.topbar.TopBarMode.CANDIDATE, sm.uiState.value.mode)
        assertEquals(com.typeneo.contracts.SubPanelId.CANDIDATE_EXPANDED, sm.uiState.value.activePanel)

        // Spot edit inside expanded panel keeps temp syllable bar hidden (rail is shown instead)
        sm.openSpotEdit(2)
        assertEquals(ComposingPhase.SPOT_EDIT, sm.uiState.value.composingPhase)
        assertFalse(sm.uiState.value.showTempSyllableBar)

        // Second tap on same slot toggles spot edit off
        sm.openSpotEdit(2)
        assertEquals(ComposingPhase.COMPOSING, sm.uiState.value.composingPhase)

        // Clearing composing auto-closes expanded candidate panel back to KEYBOARD / IDLE
        sm.onClearComposingWithSnapshot()
        assertEquals(com.typeneo.contracts.SubPanelId.KEYBOARD, sm.uiState.value.activePanel)
        assertEquals(com.typeneo.ime.topbar.TopBarMode.IDLE, sm.uiState.value.mode)
        assertTrue(sm.uiState.value.showUndoChip)
    }

    @Test
    fun openSubPanelHeaderSupportsOptionalActionTagAndCloseLabel() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val sm = TopBarStateMachine(dispatcher, editorGuard = null)

        sm.openSubPanelHeader(
            panelId = com.typeneo.contracts.SubPanelId.QUICK_SUB,
            title = "键盘调节",
            tag = ":ai_worker",
            actionTag = "重置",
            closeLabel = "返回菜单",
        )
        assertEquals(com.typeneo.ime.topbar.TopBarMode.SUB_PANEL_HEADER, sm.uiState.value.mode)
        assertEquals("键盘调节", sm.uiState.value.subPanelTitle)
        assertEquals(":ai_worker", sm.uiState.value.subPanelTag)
        assertEquals("重置", sm.uiState.value.subPanelActionTag)
        assertEquals("返回菜单", sm.uiState.value.subPanelCloseLabel)

        sm.closeSubPanelHeader()
        assertEquals(com.typeneo.ime.topbar.TopBarMode.IDLE, sm.uiState.value.mode)
        assertEquals(null, sm.uiState.value.subPanelActionTag)
        assertEquals("返回", sm.uiState.value.subPanelCloseLabel)
    }

    @Test
    fun askPanelShowsCandidatesWhileComposingAndRestoresHeaderAfterCommit() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val sm = TopBarStateMachine(dispatcher, editorGuard = null)
        val askSession = FakeSession(sessionId = 20L, target = RustInputTarget.ASK_PANEL)
        askSession.planMap[10L to 101L] = "你好" to RustKeyRange(0u, 2u)
        askSession.redecodeBatch = CandidateBatch(
            target = RustInputTarget.ASK_PANEL,
            sessionId = 20UL,
            inputRev = 2UL,
            batchId = 11UL,
            isReranked = false,
            defaultCandidateId = 0UL,
            items = emptyList(),
            activeDisplayPath = emptyList(),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )
        sm.attachSession(InputTarget.ASK_PANEL, 20L, askSession, normalPolicy)
        sm.switchTarget(InputTarget.ASK_PANEL)
        sm.openSubPanelHeader(
            panelId = SubPanelId.ASK_AI,
            title = "问 AI",
            actionTag = "新对话",
            closeLabel = "收起",
        )
        assertEquals(com.typeneo.ime.topbar.TopBarMode.SUB_PANEL_HEADER, sm.uiState.value.mode)

        val composingBatch = CandidateBatch(
            target = RustInputTarget.ASK_PANEL,
            sessionId = 20UL,
            inputRev = 1UL,
            batchId = 10UL,
            isReranked = false,
            defaultCandidateId = 101UL,
            items = listOf(cand(101L, "你好", 2)),
            activeDisplayPath = listOf("ni", "hd"),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )
        sm.onFirstPassBatchArrived(composingBatch, target = InputTarget.ASK_PANEL)
        assertEquals(com.typeneo.ime.topbar.TopBarMode.CANDIDATE, sm.uiState.value.mode)
        assertTrue(sm.uiState.value.candidates.isNotEmpty())

        sm.onCandidateClicked(101L, target = InputTarget.ASK_PANEL)
        assertEquals(com.typeneo.ime.topbar.TopBarMode.SUB_PANEL_HEADER, sm.uiState.value.mode)
        assertEquals("问 AI", sm.uiState.value.subPanelTitle)
        assertEquals("新对话", sm.uiState.value.subPanelActionTag)
        assertEquals("收起", sm.uiState.value.subPanelCloseLabel)
    }

    @Test
    fun lockedSyllableWithEmptyMatchesPreservesDisplayPathAndBackspaceNeverLeaksAndClearsCleanly() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val emptyBatch = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 4UL,
            batchId = 4UL,
            isReranked = false,
            defaultCandidateId = null,
            items = emptyList(),
            activeDisplayPath = emptyList(),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )
        val lockedZeroMatchBatch = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 2UL,
            batchId = 2UL,
            isReranked = false,
            defaultCandidateId = null,
            items = emptyList(),
            activeDisplayPath = listOf("ni", "hd"),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )
        val afterFirstPopBatch = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 3UL,
            batchId = 3UL,
            isReranked = false,
            defaultCandidateId = null,
            items = emptyList(),
            activeDisplayPath = listOf("ni"),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )

        val session = object : EngineSessionBridge {
            private var popCount = 0
            override fun pushKey(key: KeyInput, contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun popKey(contextBefore: String?, prevWord: String?): CandidateBatch {
                popCount++
                return if (popCount == 1) afterFirstPopBatch else emptyBatch
            }
            override fun redecode(contextBefore: String?, prevWord: String?): CandidateBatch = lockedZeroMatchBatch
            override fun lockSyllable(slot: Int, code: String, contextBefore: String?, prevWord: String?): CandidateBatch =
                lockedZeroMatchBatch
            override fun pinChar(slot: Int, ch: String, contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun clearTempFilter(contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun unlockSlot(slot: Int, contextBefore: String?, prevWord: String?): CandidateBatch = lockedZeroMatchBatch
            override fun unlockAll(contextBefore: String?, prevWord: String?): CandidateBatch = lockedZeroMatchBatch
            override fun enumerateValidSyllables(slot: Int): List<SyllableOption> = listOf(
                SyllableOption(code = "ni", displayPinyin = "ni", touchLogProb = 0f, isLocked = false),
            )
            override fun clearComposingWithSnapshot(): Long = 1L
            override fun restoreSnapshot(snapshotId: Long, contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun prepareCommit(inputRev: Long, batchId: Long, candidateId: Long): CommitPlan = error("unused")
            override fun finishCommit(commitId: Long, result: RustWriteResult, writtenRange: RustUtf16Range?, rangeConfidence: RustRangeConfidence, monotonicTsMs: Long) = Unit
            override fun reconcileCommitRange(commitId: Long, verifiedRange: RustUtf16Range?, upgradePriorOptimistic: Boolean, monotonicTsMs: Long) = Unit
            override fun reconcileCommitRangesUpTo(upToCommitId: Long, verifiedRange: RustUtf16Range?, monotonicTsMs: Long) = Unit
            override fun onBackspaceProgress(deletedRange: RustUtf16Range, isContiguousSuffixFromTail: Boolean, monotonicTsMs: Long) = BackspaceOutcome(0u, 0u, false)
            override fun onExternalEditOrInsert(affectedRange: RustUtf16Range, monotonicTsMs: Long) = Unit
            override fun flushMaturedLearning(monotonicTsMs: Long) = Unit
            override fun abortPendingRollbacks() = Unit
            override fun cancelRerank() = Unit
            override fun setRerankCallback(callback: RerankCallback?) = Unit
            override fun updateConfig(config: SessionConfig) = Unit
            override fun endSession(monotonicTsMs: Long) = Unit
        }

        val sm = TopBarStateMachine(dispatcher, editorGuard = null)
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, session, normalPolicy)
        sm.onFirstPassBatchArrived(
            CandidateBatch(
                target = RustInputTarget.HOST_EDITOR,
                sessionId = 1UL,
                inputRev = 1UL,
                batchId = 1UL,
                isReranked = false,
                defaultCandidateId = 1UL,
                items = listOf(cand(1L, "你好", 4)),
                activeDisplayPath = listOf("ni", "hc"),
                hasOddTailKey = false,
                oddTailDisplay = null,
            ),
        )

        // Lock slot 0 yielding zero full-coverage matches but non-empty activeDisplayPath
        sm.openSpotEdit(0)
        assertEquals(ComposingPhase.SPOT_EDIT, sm.uiState.value.composingPhase)
        sm.onLockSyllable(0, "ni")
        assertEquals(listOf("ni", "hd"), sm.uiState.value.pinyinSegments.map { it.display })
        assertTrue(sm.uiState.value.candidates.isEmpty())
        assertTrue(sm.uiState.value.pinyinSegments[0].isLocked)

        // First backspace while in SPOT_EDIT after lock MUST consume from composing (return true), never leak!
        assertTrue(sm.onBackspaceKeyInComposing())
        assertEquals(listOf("ni"), sm.uiState.value.pinyinSegments.map { it.display })
        assertEquals(ComposingPhase.COMPOSING, sm.uiState.value.composingPhase)

        // Second backspace pops to empty -> completely clears pinyinSegments, candidates, locks, and returns to IDLE
        assertTrue(sm.onBackspaceKeyInComposing())
        assertEquals(ComposingPhase.IDLE, sm.uiState.value.composingPhase)
        assertTrue(sm.uiState.value.pinyinSegments.isEmpty())
        assertTrue(sm.uiState.value.candidates.isEmpty())
        assertFalse(sm.uiState.value.showTempSyllableBar)

        // Now buffer is empty, next backspace returns false (allowed to reach host box)
        assertFalse(sm.onBackspaceKeyInComposing())
    }
}
