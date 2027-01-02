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
import com.typeneo.ime.topbar.TopBarMode
import com.typeneo.ime.topbar.TopBarStateMachine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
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
    fun commitCandidateAtIndex_picksSecondAndThirdCandidatesAndClearsState() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val sm = TopBarStateMachine(dispatcher, editorGuard = null)
        val session = FakeSession(
            sessionId = 1L,
            target = RustInputTarget.HOST_EDITOR,
        )
        session.planMap[10L to 2L] = "来" to RustKeyRange(0u, 1u)
        session.planMap[11L to 3L] = "里" to RustKeyRange(0u, 1u)
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, session, normalPolicy)

        val batch = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 1UL,
            batchId = 10UL,
            isReranked = false,
            defaultCandidateId = 1UL,
            items = listOf(cand(1L, "了", 1), cand(2L, "来", 1), cand(3L, "里", 1)),
            activeDisplayPath = emptyList(),
            hasOddTailKey = true,
            oddTailDisplay = "L",
        )
        sm.onFirstPassBatchArrived(batch, target = InputTarget.HOST_EDITOR)

        // Index 1 (Comma) -> "来"
        val out2 = sm.commitCandidateAtIndex(1, InputTarget.HOST_EDITOR)
        assertEquals(WriteResult.COMMITTED, out2?.result)
        assertEquals("来", dispatcher.committedTexts.last())
        assertEquals(com.typeneo.ime.topbar.TopBarMode.IDLE, sm.uiState.value.mode)

        // Index 2 (Period) -> "里"
        sm.onFirstPassBatchArrived(
            batch.copy(inputRev = 2UL, batchId = 11UL),
            target = InputTarget.HOST_EDITOR,
        )
        val out3 = sm.commitCandidateAtIndex(2, InputTarget.HOST_EDITOR)
        assertEquals(WriteResult.COMMITTED, out3?.result)
        assertEquals("里", dispatcher.committedTexts.last())
        assertEquals(com.typeneo.ime.topbar.TopBarMode.IDLE, sm.uiState.value.mode)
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

    @Test
    fun associationModeShowsChipsAndSpaceCommitsFirstAssociation() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val session = FakeSession().apply {
            planMap[7L to 1L] = "智能" to RustKeyRange(0u, 0u)
            planMap[7L to 2L] = "技术" to RustKeyRange(0u, 0u)
        }
        val sm = TopBarStateMachine(dispatcher, editorGuard = null)
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, session, normalPolicy)

        val assocBatch = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 3UL,
            batchId = 7UL,
            isReranked = true,
            defaultCandidateId = null,
            items = listOf(cand(1L, "智能", 0, full = false), cand(2L, "技术", 0, full = false)),
            activeDisplayPath = emptyList(),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )
        assertTrue(sm.applyAssociationBatch(assocBatch))
        assertEquals(TopBarMode.ASSOCIATION, sm.uiState.value.mode)
        assertEquals(ComposingPhase.IDLE, sm.uiState.value.composingPhase)
        assertEquals(listOf("智能", "技术"), sm.uiState.value.candidates.map { it.text })
        assertEquals(1L, sm.uiState.value.defaultCandidateId)

        // Space commits the #1 recommended association via two-phase commit and returns to IDLE.
        assertTrue(sm.submitIntent(PendingIntentKind.SPACE_COMMIT))
        assertEquals(TopBarMode.IDLE, sm.uiState.value.mode)
        assertEquals(listOf("智能"), dispatcher.committedTexts)
        assertEquals(1, session.prepareCalls)
        assertEquals(listOf(RustWriteResult.COMMITTED), session.finishedResults)

        // Plain idle Space (no active associations) still commits a regular space.
        assertTrue(sm.submitIntent(PendingIntentKind.SPACE_COMMIT))
        assertEquals(listOf("智能", " "), dispatcher.committedTexts)

        // Non-space intent (e.g. punctuation) dismisses associations and commits the punctuation directly.
        assertTrue(sm.applyAssociationBatch(assocBatch))
        assertTrue(sm.submitIntent(PendingIntentKind.PUNCTUATION_AFTER_COMMIT, payload = "，"))
        assertEquals(TopBarMode.IDLE, sm.uiState.value.mode)
        assertEquals(listOf("智能", " ", "，"), dispatcher.committedTexts)
        assertEquals(1, session.prepareCalls)
    }

    @Test
    fun associationClickCommitsViaTwoPhaseAndClearsAndChainedApplyWorks() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val session = FakeSession().apply {
            planMap[10L to 1L] = "智能" to RustKeyRange(0u, 0u)
            planMap[11L to 1L] = "助手" to RustKeyRange(0u, 0u)
        }
        val sm = TopBarStateMachine(dispatcher, editorGuard = null)
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, session, normalPolicy)

        val firstAssoc = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 2UL,
            batchId = 10UL,
            isReranked = false,
            defaultCandidateId = null,
            items = listOf(cand(1L, "智能", 0, full = false)),
            activeDisplayPath = emptyList(),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )
        assertTrue(sm.applyAssociationBatch(firstAssoc))
        val outcome = sm.onAssociationClicked(1L)
        assertNotNull(outcome)
        assertEquals(WriteResult.COMMITTED, outcome!!.result)
        assertEquals(listOf("智能"), dispatcher.committedTexts)
        assertEquals(1, session.prepareCalls)
        assertEquals(listOf(RustWriteResult.COMMITTED), session.finishedResults)
        assertEquals(TopBarMode.IDLE, sm.uiState.value.mode)

        // Chained prediction
        val secondAssoc = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 3UL,
            batchId = 11UL,
            isReranked = true,
            defaultCandidateId = null,
            items = listOf(cand(1L, "助手", 0, full = false)),
            activeDisplayPath = emptyList(),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )
        assertTrue(sm.applyAssociationBatch(secondAssoc))
        assertEquals(TopBarMode.ASSOCIATION, sm.uiState.value.mode)
        assertEquals(listOf("助手"), sm.uiState.value.candidates.map { it.text })
    }

    @Test
    fun associationBlockedOnSensitiveOrComposingOrTypingDismisses() {
        // 1. Password policy blocks both fetch and apply
        val passwordPolicy = policySynth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD },
            TypeNeoPrefs(),
            hostSupportsComposing = false,
        )
        val pwSession = FakeSession().apply {
            redecodeBatch = CandidateBatch(
                target = RustInputTarget.HOST_EDITOR,
                sessionId = 1UL,
                inputRev = 1UL,
                batchId = 1UL,
                isReranked = false,
                defaultCandidateId = null,
                items = listOf(cand(1L, "密码", 0, full = false)),
                activeDisplayPath = emptyList(),
                hasOddTailKey = false,
                oddTailDisplay = null,
            )
        }
        val pwSm = TopBarStateMachine(FakeDispatcher(passwordPolicy), editorGuard = null)
        pwSm.attachSession(InputTarget.HOST_EDITOR, 1L, pwSession, passwordPolicy)
        assertEquals(null, pwSm.fetchAssociationBatch("你好"))
        assertFalse(pwSm.applyAssociationBatch(pwSession.redecodeBatch!!))
        assertEquals(TopBarMode.IDLE, pwSm.uiState.value.mode)

        // 2. Incognito policy blocks both fetch and apply
        val incognitoPolicy = policySynth.synthesize(
            EditorInfo().apply {
                inputType = InputType.TYPE_CLASS_TEXT
                imeOptions = EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING
            },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        val incSm = TopBarStateMachine(FakeDispatcher(incognitoPolicy), editorGuard = null)
        incSm.attachSession(InputTarget.HOST_EDITOR, 1L, pwSession, incognitoPolicy)
        assertEquals(null, incSm.fetchAssociationBatch("你好"))
        assertFalse(incSm.applyAssociationBatch(pwSession.redecodeBatch!!))

        // 3. Typing / sub-panel / composing dismisses associations
        val typingSession = object : EngineSessionBridge {
            override fun pushKey(key: KeyInput, contextBefore: String?, prevWord: String?) = CandidateBatch(
                target = RustInputTarget.HOST_EDITOR,
                sessionId = 1UL,
                inputRev = 2UL,
                batchId = 2UL,
                isReranked = false,
                defaultCandidateId = 1UL,
                items = listOf(cand(1L, "你", 1)),
                activeDisplayPath = listOf("ni"),
                hasOddTailKey = false,
                oddTailDisplay = null,
            )
            override fun popKey(contextBefore: String?, prevWord: String?) = error("unused")
            override fun redecode(contextBefore: String?, prevWord: String?) = error("unused")
            override fun lockSyllable(slot: Int, code: String, contextBefore: String?, prevWord: String?) = error("unused")
            override fun pinChar(slot: Int, ch: String, contextBefore: String?, prevWord: String?) = error("unused")
            override fun clearTempFilter(contextBefore: String?, prevWord: String?) = error("unused")
            override fun unlockSlot(slot: Int, contextBefore: String?, prevWord: String?) = error("unused")
            override fun unlockAll(contextBefore: String?, prevWord: String?) = error("unused")
            override fun enumerateValidSyllables(slot: Int) = emptyList<SyllableOption>()
            override fun clearComposingWithSnapshot() = 1L
            override fun restoreSnapshot(snapshotId: Long, contextBefore: String?, prevWord: String?) = error("unused")
            override fun prepareCommit(inputRev: Long, batchId: Long, candidateId: Long) = error("unused")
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
        val sm = TopBarStateMachine(FakeDispatcher(normalPolicy), editorGuard = null)
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, typingSession, normalPolicy)
        val assoc = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 1UL,
            batchId = 5UL,
            isReranked = false,
            defaultCandidateId = null,
            items = listOf(cand(1L, "好吗", 0, full = false)),
            activeDisplayPath = emptyList(),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )
        assertTrue(sm.applyAssociationBatch(assoc))
        assertEquals(TopBarMode.ASSOCIATION, sm.uiState.value.mode)

        // Sub-panel open blocks & clears association
        sm.openSubPanelHeader(SubPanelId.EMOJI, "表情")
        assertEquals(TopBarMode.SUB_PANEL_HEADER, sm.uiState.value.mode)
        assertFalse(sm.applyAssociationBatch(assoc))
        sm.closeSubPanelHeader()
        assertEquals(TopBarMode.IDLE, sm.uiState.value.mode)

        // Keystroke transitions from ASSOCIATION to CANDIDATE
        assertTrue(sm.applyAssociationBatch(assoc))
        sm.onKeyInput(KeyInput.PhysicalKey("n", 10UL), contextBefore = "你")
        assertEquals(TopBarMode.CANDIDATE, sm.uiState.value.mode)
        assertFalse(sm.applyAssociationBatch(assoc))
    }

    @Test
    fun associationClickRejectsStaleBatchIdSnapshot() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val session = FakeSession().apply {
            planMap[20L to 1L] = "新词" to RustKeyRange(0u, 0u)
        }
        val sm = TopBarStateMachine(dispatcher, editorGuard = null)
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, session, normalPolicy)

        val newerBatch = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 4UL,
            batchId = 20UL,
            isReranked = false,
            defaultCandidateId = null,
            items = listOf(cand(1L, "新词", 0, full = false)),
            activeDisplayPath = emptyList(),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )
        assertTrue(sm.applyAssociationBatch(newerBatch))
        assertEquals(20L, sm.uiState.value.associationBatchId)
        assertEquals(4L, sm.uiState.value.associationInputRev)

        // Click rendered against an older batchId (19) or older inputRev (3) MUST be rejected!
        assertEquals(null, sm.onAssociationClicked(1L, expectedBatchId = 19L, expectedInputRev = 4L))
        assertEquals(null, sm.onAssociationClicked(1L, expectedBatchId = 20L, expectedInputRev = 3L))
        assertEquals(0, session.prepareCalls)
        assertTrue(dispatcher.committedTexts.isEmpty())

        // Matching snapshot commits cleanly
        val outcome = sm.onAssociationClicked(1L, expectedBatchId = 20L, expectedInputRev = 4L)
        assertNotNull(outcome)
        assertEquals(listOf("新词"), dispatcher.committedTexts)
    }

    @Test
    fun activeSlotAdvancesFrontToBackAndUnlockIsContiguousAndFailedLockDoesNotMutate() {
        val dispatcher = FakeDispatcher(normalPolicy)
        var failNextLock = false
        val baseSession = FakeSession()
        val session = object : com.typeneo.ime.host.EngineSessionBridge by baseSession {
            override fun lockSyllable(
                slot: Int,
                code: String,
                contextBefore: String?,
                prevWord: String?,
            ): CandidateBatch {
                if (failNextLock) throw IllegalStateException("InvalidSyllableCode")
                return CandidateBatch(
                    target = RustInputTarget.HOST_EDITOR,
                    sessionId = 1UL,
                    inputRev = (10 + slot).toULong(),
                    batchId = (10 + slot).toULong(),
                    isReranked = false,
                    defaultCandidateId = 1UL,
                    items = listOf(cand(1L, "后会有期", 8)),
                    activeDisplayPath = listOf("hou", "hui", "you", "qi"),
                    hasOddTailKey = false,
                    oddTailDisplay = null,
                )
            }

            override fun unlockSlot(
                slot: Int,
                contextBefore: String?,
                prevWord: String?,
            ): CandidateBatch = CandidateBatch(
                target = RustInputTarget.HOST_EDITOR,
                sessionId = 1UL,
                inputRev = 30UL,
                batchId = 30UL,
                isReranked = false,
                defaultCandidateId = 1UL,
                items = listOf(cand(1L, "后会有期", 8)),
                activeDisplayPath = listOf("hou", "hui", "you", "qi"),
                hasOddTailKey = false,
                oddTailDisplay = null,
            )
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
                items = listOf(cand(1L, "后会有期", 8)),
                activeDisplayPath = listOf("hou", "hui", "you", "qi"),
                hasOddTailKey = false,
                oddTailDisplay = null,
            ),
        )
        // Front-to-back: first unlocked slot must be 0 (NOT 3).
        assertEquals(0, sm.uiState.value.activeSyllableSlot)

        // Failed lock must NOT mutate lockedSlots or advance activeSyllableSlot.
        failNextLock = true
        assertNull(sm.onLockSyllable(0, "qi"))
        assertEquals(0, sm.uiState.value.activeSyllableSlot)
        assertTrue(sm.uiState.value.pinyinSegments.none { it.isLocked })

        // Locking slot 0 succeeds and advances activeSyllableSlot to 1.
        failNextLock = false
        assertNotNull(sm.onLockSyllable(0, "hz"))
        assertEquals(1, sm.uiState.value.activeSyllableSlot)
        assertEquals(listOf(true, false, false, false), sm.uiState.value.pinyinSegments.map { it.isLocked })

        // Locking slot 2 auto-locks 0..=2 and advances activeSyllableSlot to 3.
        assertNotNull(sm.onLockSyllable(2, "yz"))
        assertEquals(3, sm.uiState.value.activeSyllableSlot)
        assertEquals(listOf(true, true, true, false), sm.uiState.value.pinyinSegments.map { it.isLocked })

        // Unlocking slot 1 contiguously unlocks 1..=3, leaving only slot 0 locked.
        assertNotNull(sm.onUnlockSlot(1))
        assertEquals(1, sm.uiState.value.activeSyllableSlot)
        assertEquals(listOf(true, false, false, false), sm.uiState.value.pinyinSegments.map { it.isLocked })
    }

    @Test
    fun openSpotEditImmediatelyLocksPrefixAndFiltersCandidates() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val baseSession = FakeSession()
        val lockedCalls = mutableListOf<Pair<Int, String>>()
        val unlockedCalls = mutableListOf<Int>()
        val lockedBatch = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 5UL,
            batchId = 5UL,
            isReranked = false,
            defaultCandidateId = 10UL,
            items = listOf(cand(10L, "后会有期", 8)),
            activeDisplayPath = listOf("hou", "hui", "you", "qi"),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )
        val railOpts = listOf(
            SyllableOption(code = "qi", displayPinyin = "qi", touchLogProb = -0.1f, isLocked = true),
            SyllableOption(code = "qu", displayPinyin = "qu", touchLogProb = -0.5f, isLocked = false),
            SyllableOption(code = "wu", displayPinyin = "wu", touchLogProb = -0.8f, isLocked = false),
        )
        val session = object : EngineSessionBridge by baseSession {
            override fun lockSyllable(
                slot: Int,
                code: String,
                contextBefore: String?,
                prevWord: String?,
            ): CandidateBatch {
                lockedCalls.add(slot to code)
                return lockedBatch
            }

            override fun unlockSlot(
                slot: Int,
                contextBefore: String?,
                prevWord: String?,
            ): CandidateBatch {
                unlockedCalls.add(slot)
                return lockedBatch.copy(inputRev = 6UL, batchId = 6UL)
            }

            override fun enumerateValidSyllables(slot: Int): List<SyllableOption> =
                if (slot == 3) railOpts else emptyList()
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
                items = listOf(
                    CandidateItem(
                        candidateId = 1UL,
                        text = "后会有期",
                        syllablePath = listOf("hz", "hv", "yz", "qi"),
                        altPaths = emptyList(),
                        consumedKeys = RustKeyRange(0u, 8u),
                        wordSegments = emptyList(),
                        isFullCoverage = true,
                        isEnWhitelist = false,
                        sourceFlags = 1u,
                        allowedFlows = 0x0Fu,
                        score = -1.0f,
                    ),
                    cand(2L, "挂会尤其", 8),
                ),
                activeDisplayPath = listOf("hou", "hui", "you", "qi"),
                hasOddTailKey = false,
                oddTailDisplay = null,
            ),
        )

        // Tapping "qi" (slot 3) on the pinyin strip must immediately lock 0..=3 and filter candidates.
        sm.openSpotEdit(3)
        assertEquals(listOf(3 to "qi"), lockedCalls)
        assertEquals(ComposingPhase.SPOT_EDIT, sm.uiState.value.composingPhase)
        assertEquals(listOf(true, true, true, true), sm.uiState.value.pinyinSegments.map { it.isLocked })
        assertEquals(listOf(false, false, false, true), sm.uiState.value.pinyinSegments.map { it.isEditing })
        assertEquals(listOf("后会有期"), sm.uiState.value.candidates.map { it.text })
        assertEquals(railOpts, sm.uiState.value.activeSyllableOptions)

        // Unlocking slot 3 clears spotEditSlot and returns to COMPOSING.
        sm.onUnlockSlot(3)
        assertEquals(listOf(3), unlockedCalls)
        assertEquals(ComposingPhase.COMPOSING, sm.uiState.value.composingPhase)
        assertNull(sm.uiState.value.tempSyllableSlot)
        assertEquals(listOf(true, true, true, false), sm.uiState.value.pinyinSegments.map { it.isLocked })
    }

    @Test
    fun clearAllEditorUndo_restoresTextAndCursor_guardsSessionMismatch_andAutoClears() {
        val conn = object : com.typeneo.ime.guard.EditorConnectionPort {
            var buffer = StringBuilder("今天天气不错")
            var selStart = 2
            var selEnd = 2
            override fun commitText(text: CharSequence, newCursorPosition: Int): Boolean {
                val s = minOf(selStart, selEnd).coerceIn(0, buffer.length)
                val e = maxOf(selStart, selEnd).coerceIn(s, buffer.length)
                buffer.replace(s, e, text.toString())
                selStart = s + text.length
                selEnd = selStart
                return true
            }
            override fun setComposingText(text: CharSequence, newCursorPosition: Int) = true
            override fun finishComposingText() = true
            override fun deleteSurroundingText(beforeLength: Int, afterLength: Int): Boolean {
                val s = (minOf(selStart, selEnd) - beforeLength).coerceAtLeast(0)
                val e = (maxOf(selStart, selEnd) + afterLength).coerceAtMost(buffer.length)
                buffer.delete(s, e)
                selStart = s
                selEnd = s
                return true
            }
            override fun sendBackspaceKeyEvent() = true
            override fun sendMoveCursorKeyEvent(delta: Int, extendSelection: Boolean) = true
            override fun setSelection(start: Int, end: Int): Boolean {
                selStart = start.coerceIn(0, buffer.length)
                selEnd = end.coerceIn(0, buffer.length)
                return true
            }
            override fun getTextBeforeCursor(maxChars: Int, flags: Int): CharSequence =
                buffer.substring((minOf(selStart, selEnd) - maxChars).coerceAtLeast(0), minOf(selStart, selEnd))
            override fun getTextAfterCursor(maxChars: Int, flags: Int): CharSequence =
                buffer.substring(maxOf(selStart, selEnd), (maxOf(selStart, selEnd) + maxChars).coerceAtMost(buffer.length))
            override fun getSelectedText(flags: Int): CharSequence =
                buffer.substring(minOf(selStart, selEnd), maxOf(selStart, selEnd))
            override fun getCursorCapsMode(reqModes: Int) = 0
            override fun performEditorAction(editorAction: Int) = true
        }
        val guard = com.typeneo.ime.guard.EditorGuard(normalPolicy, clockMs = { 10L })
        guard.attachHost(42L, null, conn, normalPolicy, Utf16Range(2, 2))
        val session = FakeSession(sessionId = 42L)
        val sm = TopBarStateMachine(guard, guard, clockMs = { 10L })
        sm.attachSession(InputTarget.HOST_EDITOR, 42L, session, normalPolicy)

        // Clear all and register undo snapshot
        val cleared = guard.clearAllTextWithSnapshot(InputTarget.HOST_EDITOR)
        assertNotNull(cleared)
        assertEquals("", conn.buffer.toString())
        sm.onClearAllEditorText(
            target = InputTarget.HOST_EDITOR,
            clearedText = cleared?.text,
            cursorOffset = cleared?.cursorOffset ?: 0,
            composingSnapshotId = null,
        )
        assertTrue(sm.uiState.value.showUndoChip)
        assertEquals("已清空输入框", sm.uiState.value.undoChipLabel)

        // Undo restores full text AND cursor offset 2
        sm.onUndoClear(target = InputTarget.HOST_EDITOR)
        assertEquals("今天天气不错", conn.buffer.toString())
        assertEquals(2, conn.selStart)
        assertEquals(2, conn.selEnd)
        assertFalse(sm.uiState.value.showUndoChip)
        assertNull(sm.uiState.value.undoChipLabel)

        // Session mismatch MUST NOT restore stale text into a new editor session
        sm.onClearAllEditorText(InputTarget.HOST_EDITOR, clearedText = "旧会话文本", cursorOffset = 2)
        guard.attachHost(99L, null, conn, normalPolicy, Utf16Range(conn.buffer.length, conn.buffer.length))
        sm.onUndoClear(target = InputTarget.HOST_EDITOR)
        assertEquals("今天天气不错", conn.buffer.toString())
        assertFalse(sm.uiState.value.showUndoChip)

        // clearUndoState hides chip explicitly
        sm.onClearAllEditorText(InputTarget.HOST_EDITOR, clearedText = "abc", cursorOffset = 3)
        assertTrue(sm.uiState.value.showUndoChip)
        sm.clearUndoState(InputTarget.HOST_EDITOR)
        assertFalse(sm.uiState.value.showUndoChip)

        // submitIntent auto-clears editor undo state
        sm.onClearAllEditorText(InputTarget.HOST_EDITOR, clearedText = "xyz", cursorOffset = 1)
        assertTrue(sm.uiState.value.showUndoChip)
        sm.submitIntent(PendingIntentKind.SPACE_COMMIT, target = InputTarget.HOST_EDITOR)
        assertFalse(sm.uiState.value.showUndoChip)

        // onUndoClear skips setSelection when commitText fails
        var failCommit = true
        var setSelectionCalls = 0
        val failConn = object : com.typeneo.ime.guard.EditorConnectionPort {
            override fun commitText(text: CharSequence, newCursorPosition: Int) = !failCommit
            override fun setComposingText(text: CharSequence, newCursorPosition: Int) = true
            override fun finishComposingText() = true
            override fun deleteSurroundingText(beforeLength: Int, afterLength: Int) = true
            override fun sendBackspaceKeyEvent() = true
            override fun sendMoveCursorKeyEvent(delta: Int, extendSelection: Boolean) = true
            override fun setSelection(start: Int, end: Int): Boolean {
                setSelectionCalls++
                return true
            }
            override fun getTextBeforeCursor(maxChars: Int, flags: Int) = ""
            override fun getTextAfterCursor(maxChars: Int, flags: Int) = ""
            override fun getSelectedText(flags: Int) = ""
            override fun getCursorCapsMode(reqModes: Int) = 0
            override fun performEditorAction(editorAction: Int) = true
        }
        guard.attachHost(101L, null, failConn, normalPolicy, Utf16Range(0, 0))
        sm.onClearAllEditorText(InputTarget.HOST_EDITOR, clearedText = "hello", cursorOffset = 2)
        sm.onUndoClear(target = InputTarget.HOST_EDITOR)
        assertEquals(0, setSelectionCalls)
        failCommit = false

        // External modification after clear MUST block stale undo restore cleanly
        conn.buffer = StringBuilder("外部新输入")
        conn.selStart = conn.buffer.length
        conn.selEnd = conn.buffer.length
        guard.attachHost(102L, null, conn, normalPolicy, Utf16Range(conn.buffer.length, conn.buffer.length))
        sm.onClearAllEditorText(
            InputTarget.HOST_EDITOR,
            clearedText = "旧草稿内容",
            cursorOffset = 5,
            postClearBefore = "",
            postClearAfter = "",
        )
        assertTrue(sm.uiState.value.showUndoChip)
        sm.onUndoClear(target = InputTarget.HOST_EDITOR)
        assertEquals("外部新输入", conn.buffer.toString())
        assertFalse(sm.uiState.value.showUndoChip)
    }

    @Test
    fun swipeUpDoubleQuotes_commitsQuotesAndCentersCursor() {
        val conn = object : com.typeneo.ime.guard.EditorConnectionPort {
            var buffer = StringBuilder("说")
            var selStart = 1
            var selEnd = 1
            override fun commitText(text: CharSequence, newCursorPosition: Int): Boolean {
                val s = minOf(selStart, selEnd).coerceIn(0, buffer.length)
                val e = maxOf(selStart, selEnd).coerceIn(s, buffer.length)
                buffer.replace(s, e, text.toString())
                selStart = s + text.length
                selEnd = selStart
                return true
            }
            override fun setComposingText(text: CharSequence, newCursorPosition: Int) = true
            override fun finishComposingText() = true
            override fun deleteSurroundingText(beforeLength: Int, afterLength: Int) = true
            override fun sendBackspaceKeyEvent() = true
            override fun sendMoveCursorKeyEvent(delta: Int, extendSelection: Boolean) = true
            override fun setSelection(start: Int, end: Int): Boolean {
                selStart = start.coerceIn(0, buffer.length)
                selEnd = end.coerceIn(0, buffer.length)
                return true
            }
            override fun getTextBeforeCursor(maxChars: Int, flags: Int): CharSequence =
                buffer.substring((minOf(selStart, selEnd) - maxChars).coerceAtLeast(0), minOf(selStart, selEnd))
            override fun getTextAfterCursor(maxChars: Int, flags: Int): CharSequence =
                buffer.substring(maxOf(selStart, selEnd), (maxOf(selStart, selEnd) + maxChars).coerceAtMost(buffer.length))
            override fun getSelectedText(flags: Int): CharSequence = ""
            override fun getCursorCapsMode(reqModes: Int) = 0
            override fun performEditorAction(editorAction: Int) = true
        }
        val guard = com.typeneo.ime.guard.EditorGuard(normalPolicy, clockMs = { 10L })
        guard.attachHost(7L, null, conn, normalPolicy, Utf16Range(1, 1))
        val sm = TopBarStateMachine(guard, guard, clockMs = { 10L })
        sm.attachSession(InputTarget.HOST_EDITOR, 7L, FakeSession(sessionId = 7L), normalPolicy)

        assertTrue(sm.submitIntent(PendingIntentKind.SWIPE_UP_SYMBOL_AFTER_COMMIT, payload = "“”", target = InputTarget.HOST_EDITOR))
        assertEquals("说“”", conn.buffer.toString())
        assertEquals(2, conn.selStart)
        assertEquals(2, conn.selEnd)
    }

    @Test
    fun singleKeyRerankWithInvalidSlotDoesNotCrashAndLeavesSyllableOptionsEmpty() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val throwingSession = object : EngineSessionBridge {
            override fun pushKey(key: KeyInput, contextBefore: String?, prevWord: String?): CandidateBatch =
                error("unused")
            override fun popKey(contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun redecode(contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun lockSyllable(slot: Int, code: String, contextBefore: String?, prevWord: String?): CandidateBatch =
                error("unused")
            override fun pinChar(slot: Int, ch: String, contextBefore: String?, prevWord: String?): CandidateBatch =
                error("unused")
            override fun clearTempFilter(contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun unlockSlot(slot: Int, contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun unlockAll(contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun enumerateValidSyllables(slot: Int): List<SyllableOption> =
                throw IllegalStateException("InvalidSlot")
            override fun clearComposingWithSnapshot(): Long = 1L
            override fun restoreSnapshot(snapshotId: Long, contextBefore: String?, prevWord: String?): CandidateBatch =
                error("unused")
            override fun prepareCommit(inputRev: Long, batchId: Long, candidateId: Long): CommitPlan =
                error("unused")
            override fun finishCommit(
                commitId: Long,
                result: RustWriteResult,
                writtenRange: RustUtf16Range?,
                rangeConfidence: RustRangeConfidence,
                monotonicTsMs: Long,
            ) = Unit
            override fun reconcileCommitRange(
                commitId: Long,
                verifiedRange: RustUtf16Range?,
                upgradePriorOptimistic: Boolean,
                monotonicTsMs: Long,
            ) = Unit
            override fun reconcileCommitRangesUpTo(
                upToCommitId: Long,
                verifiedRange: RustUtf16Range?,
                monotonicTsMs: Long,
            ) = Unit
            override fun onBackspaceProgress(
                deletedRange: RustUtf16Range,
                isContiguousSuffixFromTail: Boolean,
                monotonicTsMs: Long,
            ) = BackspaceOutcome(0u, 0u, false)
            override fun onExternalEditOrInsert(affectedRange: RustUtf16Range, monotonicTsMs: Long) = Unit
            override fun flushMaturedLearning(monotonicTsMs: Long) = Unit
            override fun abortPendingRollbacks() = Unit
            override fun cancelRerank() = Unit
            override fun setRerankCallback(callback: RerankCallback?) = Unit
            override fun updateConfig(config: SessionConfig) = Unit
            override fun endSession(monotonicTsMs: Long) = Unit
        }

        val sm = TopBarStateMachine(dispatcher, editorGuard = null, clockMs = { 100L })
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, throwingSession, normalPolicy)

        // Initial single-key first-pass batch (empty activeDisplayPath, hasOddTailKey = true)
        sm.onFirstPassBatchArrived(
            CandidateBatch(
                target = RustInputTarget.HOST_EDITOR,
                sessionId = 1UL,
                inputRev = 1UL,
                batchId = 1UL,
                isReranked = false,
                defaultCandidateId = null,
                items = listOf(cand(1L, "了", 1, full = true)),
                activeDisplayPath = emptyList(),
                hasOddTailKey = true,
                oddTailDisplay = "KL",
            ),
        )

        // Stale/malformed rerank batch arrives claiming activeDisplayPath.size = 1 while Rust rejects slot 0.
        sm.onRerankBatch(
            CandidateBatch(
                target = RustInputTarget.HOST_EDITOR,
                sessionId = 1UL,
                inputRev = 1UL,
                batchId = 2UL,
                isReranked = true,
                defaultCandidateId = 1UL,
                items = listOf(cand(1L, "了", 1, full = true)),
                activeDisplayPath = listOf("le"),
                hasOddTailKey = true,
                oddTailDisplay = "KL",
            ),
        )
        assertTrue(sm.uiState.value.activeSyllableOptions.isEmpty())

        // Opening spot-edit on the invalid slot must not crash or enter broken SPOT_EDIT phase.
        sm.openSpotEdit(slot = 0)
        assertEquals(ComposingPhase.COMPOSING, sm.uiState.value.composingPhase)
        assertTrue(sm.uiState.value.tempSyllableOptions.isEmpty())
    }

    @Test
    fun topBarCandidateFingerprintSkipsNoOpRerankAndDetectsChanges() {
        val baseCands = (1..30).map { i -> cand(i.toLong(), "词$i", 4, full = true) }
        val baseState = com.typeneo.ime.topbar.TopBarUiState(
            mode = TopBarMode.CANDIDATE,
            composingPhase = ComposingPhase.COMPOSING,
            candidates = baseCands,
            defaultCandidateId = 1L,
            pinyinSegments = listOf(
                com.typeneo.ime.topbar.FloatingPinyinSegment(
                    slot = 0,
                    display = "ni",
                    isLocked = false,
                    isPinned = false,
                    isEditing = false,
                    isOddTail = false,
                ),
            ),
        )

        val fp1 = com.typeneo.ime.host.computeTopBarCandidateFingerprint(baseState, isDark = false)
        assertNotNull(fp1)
        assertEquals(com.typeneo.ime.host.MAX_TOPBAR_CANDIDATES, fp1!!.visibleItems.size)

        // Identical visible candidates (e.g. no-op P3.5 rerank confirming L1 order, even if >18 tail changed)
        val tailChanged = baseCands.toMutableList().apply {
            this[25] = cand(26L, "改尾词", 4, full = true)
        }
        val fpNoOp = com.typeneo.ime.host.computeTopBarCandidateFingerprint(
            baseState.copy(candidates = tailChanged),
            isDark = false,
        )
        assertEquals(fp1, fpNoOp)

        // Visible order change must invalidate fingerprint
        val reordered = baseCands.toMutableList().apply {
            val tmp = this[0]
            this[0] = this[1]
            this[1] = tmp
        }
        val fpOrder = com.typeneo.ime.host.computeTopBarCandidateFingerprint(
            baseState.copy(candidates = reordered),
            isDark = false,
        )
        assertFalse(fp1 == fpOrder)

        // Default candidate change must invalidate fingerprint
        val fpDefault = com.typeneo.ime.host.computeTopBarCandidateFingerprint(
            baseState.copy(defaultCandidateId = 2L),
            isDark = false,
        )
        assertFalse(fp1 == fpDefault)

        // Theme change must invalidate fingerprint
        val fpTheme = com.typeneo.ime.host.computeTopBarCandidateFingerprint(baseState, isDark = true)
        assertFalse(fp1 == fpTheme)

        // Locked segment expands cap to 24
        val lockedState = baseState.copy(
            pinyinSegments = listOf(
                com.typeneo.ime.topbar.FloatingPinyinSegment(
                    slot = 0,
                    display = "ni",
                    isLocked = true,
                    isPinned = false,
                    isEditing = false,
                    isOddTail = false,
                ),
            ),
        )
        val fpLocked = com.typeneo.ime.host.computeTopBarCandidateFingerprint(lockedState, isDark = false)
        assertNotNull(fpLocked)
        assertEquals(com.typeneo.ime.host.MAX_TOPBAR_CANDIDATES_LOCKED, fpLocked!!.visibleItems.size)

        // Non-CANDIDATE modes return null
        val fpIdle = com.typeneo.ime.host.computeTopBarCandidateFingerprint(
            baseState.copy(mode = TopBarMode.IDLE),
            isDark = false,
        )
        assertNull(fpIdle)
    }

    @Test
    fun otpClipboardHintShowsAboveNumpad123AndReturnsToHeaderOnDismiss() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val sm = TopBarStateMachine(dispatcher, editorGuard = null)
        sm.openSubPanelHeader(SubPanelId.NUMPAD_123, "123 数字")
        assertEquals(TopBarMode.SUB_PANEL_HEADER, sm.uiState.value.mode)

        val now = System.currentTimeMillis()
        val otpHint = com.typeneo.ime.clipboard.ClipboardSemanticHint(
            kind = com.typeneo.ime.clipboard.ClipboardSemanticKind.OTP,
            chipLabel = "验证码 839201 · 填入",
            primaryValue = "839201",
            originalText = "839201",
            actions = listOf(
                com.typeneo.ime.clipboard.ClipboardHintAction(
                    kind = com.typeneo.ime.clipboard.ClipboardHintActionKind.PASTE_VALUE,
                    label = "验证码 839201 · 填入",
                    requiresAi = false,
                ),
            ),
            createdAtMs = now,
            expiresAtMs = now + 90_000L,
        )
        sm.showClipboardHint(otpHint)
        assertEquals(TopBarMode.CLIPBOARD_HINT, sm.uiState.value.mode)
        assertEquals("839201", sm.uiState.value.clipboardHint?.primaryValue)

        sm.dismissClipboardHint()
        assertEquals(TopBarMode.SUB_PANEL_HEADER, sm.uiState.value.mode)
        assertNull(sm.uiState.value.clipboardHint)
    }

    @Test
    fun plainTextAndPhoneHintsShowAboveNumpad123() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val sm = TopBarStateMachine(dispatcher, editorGuard = null)
        sm.openSubPanelHeader(SubPanelId.NUMPAD_123, "123 数字")
        val now = System.currentTimeMillis()
        val phoneHint = com.typeneo.ime.clipboard.ClipboardSemanticAnalyzer.analyze("13800138000", nowMs = now)!!
        sm.showClipboardHint(phoneHint)
        assertEquals(TopBarMode.CLIPBOARD_HINT, sm.uiState.value.mode)
        assertEquals("13800138000", sm.uiState.value.clipboardHint?.primaryValue)

        val plainHint = com.typeneo.ime.clipboard.ClipboardSemanticAnalyzer.analyze("SF1234567890", nowMs = now)!!
        sm.showClipboardHint(plainHint)
        assertEquals(TopBarMode.CLIPBOARD_HINT, sm.uiState.value.mode)
    }

    @Test
    fun oddTailLookaheadSpaceCommitConsumesAllThreeKeysCleanly() {
        val dispatcher = FakeDispatcher(normalPolicy)
        val sm = TopBarStateMachine(dispatcher, editorGuard = null)
        val session = object : EngineSessionBridge {
            override fun pushKey(key: KeyInput, contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun popKey(contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun redecode(contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun lockSyllable(slot: Int, code: String, contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun pinChar(slot: Int, ch: String, contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun clearTempFilter(contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun unlockSlot(slot: Int, contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun unlockAll(contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun enumerateValidSyllables(slot: Int): List<SyllableOption> = emptyList()
            override fun clearComposingWithSnapshot(): Long = 0L
            override fun restoreSnapshot(snapshotId: Long, contextBefore: String?, prevWord: String?): CandidateBatch = error("unused")
            override fun prepareCommit(inputRev: Long, batchId: Long, candidateId: Long): CommitPlan = CommitPlan(
                commitId = 99UL,
                target = RustInputTarget.HOST_EDITOR,
                sessionId = 1UL,
                inputRev = inputRev.toULong(),
                batchId = batchId.toULong(),
                candidateId = candidateId.toULong(),
                text = "双拼",
                consumedKeys = RustKeyRange(0u, 3u),
                wordSegments = emptyList(),
            )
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
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, session, normalPolicy)
        val batch = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = 3UL,
            batchId = 3UL,
            isReranked = false,
            defaultCandidateId = 10UL,
            items = listOf(
                cand(10L, "双拼", 2, full = true).copy(consumedKeys = RustKeyRange(0u, 3u)),
                cand(1L, "双", 1, full = true).copy(consumedKeys = RustKeyRange(0u, 2u)),
            ),
            activeDisplayPath = listOf("shuang"),
            hasOddTailKey = true,
            oddTailDisplay = "OP",
        )
        sm.onFirstPassBatchArrived(batch, target = InputTarget.HOST_EDITOR)
        assertTrue(sm.submitIntent(PendingIntentKind.SPACE_COMMIT, target = InputTarget.HOST_EDITOR))
        assertEquals(listOf("双拼"), dispatcher.committedTexts)
        assertEquals(ComposingPhase.IDLE, sm.uiState.value.composingPhase)
        assertEquals(TopBarMode.IDLE, sm.uiState.value.mode)
    }
}
