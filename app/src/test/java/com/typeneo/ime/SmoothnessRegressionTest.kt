package com.typeneo.ime

import android.text.InputType
import android.view.inputmethod.EditorInfo
import com.typeneo.contracts.EditorSnapshot
import com.typeneo.contracts.GraphemeCount
import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.RangeConfidence
import com.typeneo.contracts.ReadResult
import com.typeneo.contracts.ScopedRead
import com.typeneo.contracts.SubPanelId
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.contracts.Utf16Range
import com.typeneo.contracts.WriteOutcome
import com.typeneo.contracts.WriteResult
import com.typeneo.di.PolicySynthesizer
import com.typeneo.dict.CustomEnWhitelistStore
import com.typeneo.ime.clipboard.ClipboardSemanticAnalyzer
import com.typeneo.ime.host.EngineSessionBridge
import com.typeneo.ime.topbar.TopBarMode
import com.typeneo.ime.topbar.TopBarStateMachine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import uniffi.rust_ime_core.BackspaceOutcome
import uniffi.rust_ime_core.CandidateBatch
import uniffi.rust_ime_core.CandidateItem
import uniffi.rust_ime_core.CommitPlan
import uniffi.rust_ime_core.InputTarget as RustInputTarget
import uniffi.rust_ime_core.KeyInput
import uniffi.rust_ime_core.KeyRange
import uniffi.rust_ime_core.RangeConfidence as RustRangeConfidence
import uniffi.rust_ime_core.RerankCallback
import uniffi.rust_ime_core.SessionConfig
import uniffi.rust_ime_core.SyllableOption
import uniffi.rust_ime_core.Utf16Range as RustUtf16Range
import uniffi.rust_ime_core.WriteResult as RustWriteResult

class SmoothnessRegressionTest {
    private val policy: InputCapabilityPolicy = PolicySynthesizer().synthesize(
        EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT },
        TypeNeoPrefs(),
        hostSupportsComposing = true,
    )

    private class StubDispatcher(private val policy: InputCapabilityPolicy) : InputActionDispatcher {
        val committed = mutableListOf<String>()
        var editVer = 1L

        override fun currentTarget() = InputTarget.HOST_EDITOR
        override fun currentPolicy() = policy
        override fun snapshot(target: InputTarget) = EditorSnapshot(
            target = target,
            sessionId = 1L,
            editVersion = editVer,
            policyRev = policy.policyRev,
            editorInfo = null,
            selection = Utf16Range(0, 0),
            fullDraftHash = null,
            contextWindowHash = null,
        )

        override fun onExternalOrManualEdit(target: InputTarget, reason: String) {
            editVer++
        }

        override fun commitText(target: InputTarget, text: String, newCursorPosition: Int): WriteOutcome {
            committed.add(text)
            return WriteOutcome(WriteResult.COMMITTED, Utf16Range(0, text.length), RangeConfidence.OPTIMISTIC, 1L)
        }

        override fun setComposingText(target: InputTarget, text: String): WriteOutcome =
            WriteOutcome(WriteResult.COMMITTED, Utf16Range(0, text.length), RangeConfidence.UNKNOWN, 1L)

        override fun finishComposingText(target: InputTarget): WriteOutcome =
            WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.UNKNOWN, 1L)

        override fun deleteGraphemesBefore(target: InputTarget, count: GraphemeCount): WriteOutcome =
            WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.UNKNOWN, 1L)

        override fun moveCursorByGraphemes(target: InputTarget, delta: Int, extendSelection: Boolean): Boolean = true
        override fun getTextBeforeCursor(target: InputTarget, maxChars: Int) = ReadResult.Ok("")
        override fun getSelectedText(target: InputTarget) = ReadResult.Ok("")
        override fun getDraftWithScope(target: InputTarget) = ScopedRead.FullText("", 0L)
        override fun getCursorCapsMode(target: InputTarget): Int = 0
        override fun performEditorAction(target: InputTarget, imeAction: Int): Boolean = true
        override fun commitCrossTargetToHost(expectedHostSessionId: Long, text: String): WriteOutcome =
            commitText(InputTarget.HOST_EDITOR, text, 1)
    }

    private class CountingSessionBridge : EngineSessionBridge {
        var enumCalls = 0
        var prepareCommitCalls = 0
        var clearComposingCalls = 0
        private var rev = 0UL

        private fun makeBatch(isReranked: Boolean): CandidateBatch = CandidateBatch(
            target = RustInputTarget.HOST_EDITOR,
            sessionId = 1UL,
            inputRev = rev,
            batchId = if (isReranked) 2UL else 1UL,
            isReranked = isReranked,
            items = listOf(
                CandidateItem(10UL, "阿比", listOf("aa", "bi"), emptyList(), KeyRange(0u, 2u), emptyList(), true, false, 1u, 15u, -1f),
                CandidateItem(11UL, "啊比", listOf("aa", "bi"), emptyList(), KeyRange(0u, 2u), emptyList(), true, false, 1u, 15u, -2f),
            ),
            defaultCandidateId = 10UL,
            activeDisplayPath = listOf("a", "bi"),
            hasOddTailKey = false,
            oddTailDisplay = null,
        )

        override fun updateConfig(config: SessionConfig) {}
        override fun setRerankCallback(callback: RerankCallback?) {}
        override fun pushKey(key: KeyInput, contextBefore: String?, prevWord: String?): CandidateBatch {
            rev += 1UL
            return makeBatch(false)
        }

        override fun popKey(contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch(false)
        override fun redecode(contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch(false)
        override fun enumerateValidSyllables(slot: Int): List<SyllableOption> {
            enumCalls++
            return listOf(SyllableOption("sh", "sh", 0f, false))
        }

        override fun lockSyllable(slot: Int, code: String, contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch(false)
        override fun pinChar(slot: Int, ch: String, contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch(false)
        override fun clearTempFilter(contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch(false)
        override fun unlockSlot(slot: Int, contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch(false)
        override fun unlockAll(contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch(false)
        override fun clearComposingWithSnapshot(): Long {
            clearComposingCalls++
            return 1L
        }

        override fun restoreSnapshot(snapshotId: Long, contextBefore: String?, prevWord: String?): CandidateBatch = makeBatch(false)
        override fun cancelRerank() {}
        override fun prepareCommit(inputRev: Long, batchId: Long, candidateId: Long): CommitPlan {
            prepareCommitCalls++
            val text = makeBatch(false).items.firstOrNull { it.candidateId.toLong() == candidateId }?.text ?: "阿比"
            return CommitPlan(
                commitId = 1UL,
                target = RustInputTarget.HOST_EDITOR,
                sessionId = 1UL,
                inputRev = inputRev.toULong(),
                batchId = batchId.toULong(),
                candidateId = candidateId.toULong(),
                text = text,
                consumedKeys = KeyRange(0u, 2u),
                wordSegments = emptyList(),
            )
        }

        override fun finishCommit(commitId: Long, result: RustWriteResult, writtenRange: RustUtf16Range?, rangeConfidence: RustRangeConfidence, monotonicTsMs: Long) {}
        override fun reconcileCommitRange(commitId: Long, verifiedRange: RustUtf16Range?, upgradePriorOptimistic: Boolean, monotonicTsMs: Long) {}
        override fun reconcileCommitRangesUpTo(upToCommitId: Long, verifiedRange: RustUtf16Range?, monotonicTsMs: Long) {}
        override fun onBackspaceProgress(deletedRange: RustUtf16Range, isContiguousSuffixFromTail: Boolean, monotonicTsMs: Long): BackspaceOutcome =
            BackspaceOutcome(0u, 0u, false)
        override fun onExternalEditOrInsert(affectedRange: RustUtf16Range, monotonicTsMs: Long) {}
        override fun abortPendingRollbacks() {}
        override fun flushMaturedLearning(monotonicTsMs: Long) {}
        override fun endSession(monotonicTsMs: Long) {}
    }

    @Test
    fun topBarSkipsSyllableEnumWhenDisabledAndCachesAcrossRerank() {
        val disp = StubDispatcher(policy)
        val bridge = CountingSessionBridge()
        val sm = TopBarStateMachine(disp, editorGuard = null)
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, bridge, policy)
        sm.syllableOptionsEnabled = false

        val b1 = sm.onKeyInput(KeyInput.SoftKeyTouch("AS", 0.5f, 0.5f, 100UL))!!
        assertEquals(0, bridge.enumCalls)

        // Enable rail: should call enumerateValidSyllables once
        sm.syllableOptionsEnabled = true
        sm.onRerankBatch(b1.copy(batchId = 2UL, isReranked = true))
        assertEquals(1, bridge.enumCalls)

        // Identical (sessionId, inputRev, slot, lockSig) must hit cache (0 extra JNI calls!)
        sm.onRerankBatch(b1.copy(batchId = 3UL, isReranked = true))
        sm.openSubPanelHeader(SubPanelId.CANDIDATE_EXPANDED, "全部候选")
        assertEquals(1, bridge.enumCalls)
    }

    @Test
    fun clipboardHintPriorityAndAutoDismissOnKeyInput() {
        val disp = StubDispatcher(policy)
        val bridge = CountingSessionBridge()
        val sm = TopBarStateMachine(disp, editorGuard = null)
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, bridge, policy)

        val hint = ClipboardSemanticAnalyzer.analyze("您的验证码是 482910，5分钟内有效")!!
        sm.showClipboardHint(hint)
        assertEquals(TopBarMode.CLIPBOARD_HINT, sm.uiState.value.mode)
        assertEquals("验证码 482910", sm.uiState.value.clipboardHint?.chipLabel)

        // Key input has higher priority and dismisses clipboard hint
        sm.onKeyInput(KeyInput.SoftKeyTouch("AS", 0.5f, 0.5f, 100UL))
        assertEquals(TopBarMode.CANDIDATE, sm.uiState.value.mode)
        assertEquals(null, sm.uiState.value.clipboardHint)

        // Box switch also dismisses
        sm.showClipboardHint(hint)
        sm.onBoxSwitched()
        assertEquals(TopBarMode.IDLE, sm.uiState.value.mode)
    }

    @Test
    fun customEnWhitelistInjectedAtRank2AndCommitsWithoutRustPrepareCommit() {
        val disp = StubDispatcher(policy)
        val bridge = CountingSessionBridge()
        val sm = TopBarStateMachine(disp, editorGuard = null)
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, bridge, policy)
        sm.customEnMatcher = { keys ->
            if (keys == listOf("AS", "OP", "UI")) listOf("API") else emptyList()
        }

        sm.onKeyInput(KeyInput.SoftKeyTouch("AS", 0.5f, 0.5f, 100UL))
        sm.onKeyInput(KeyInput.SoftKeyTouch("OP", 0.5f, 0.5f, 150UL))
        sm.onKeyInput(KeyInput.SoftKeyTouch("UI", 0.5f, 0.5f, 200UL))

        val ui = sm.uiState.value
        assertEquals("阿比", ui.candidates[0].text) // Chinese default preserved at index 0!
        assertEquals("API", ui.candidates[1].text) // Custom EN injected at Rank 2 (index 1)
        assertTrue(CustomEnWhitelistStore.isCustomEnCandidateId(ui.candidates[1].candidateId.toLong()))

        val outcome = sm.onCandidateClicked(ui.candidates[1].candidateId.toLong())
        assertEquals(WriteResult.COMMITTED, outcome?.result)
        assertEquals(listOf("API"), disp.committed)
        assertEquals(0, bridge.prepareCommitCalls)
        assertEquals(1, bridge.clearComposingCalls)
        assertFalse(sm.uiState.value.mode == TopBarMode.CANDIDATE)
    }

    @Test
    fun commitCandidateAtIndexWithCustomEnShiftCommitsMatchingChineseCandidate() {
        val disp = StubDispatcher(policy)
        val bridge = CountingSessionBridge()
        val sm = TopBarStateMachine(disp, editorGuard = null)
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, bridge, policy)
        sm.customEnMatcher = { keys ->
            if (keys == listOf("AS", "OP")) listOf("SO") else emptyList()
        }

        sm.onKeyInput(KeyInput.SoftKeyTouch("AS", 0.5f, 0.5f, 100UL))
        sm.onKeyInput(KeyInput.SoftKeyTouch("OP", 0.5f, 0.5f, 150UL))

        // UI list is [阿比 (id=10), SO (custom), 啊比 (id=11)]
        val ui = sm.uiState.value
        assertEquals(listOf("阿比", "SO", "啊比"), ui.candidates.map { it.text })

        // Quick-picking UI index 2 MUST commit "啊比" (id=11), NOT out-of-bounds null / wrong shifted item!
        val outcome = sm.commitCandidateAtIndex(2)
        assertEquals(WriteResult.COMMITTED, outcome?.result)
        assertEquals(listOf("啊比"), disp.committed)
        assertEquals(1, bridge.prepareCommitCalls)
    }

    @Test
    fun clipboardHintAutoExpiresBasedOnWallClock() {
        var nowMs = 1_000L
        val disp = StubDispatcher(policy)
        val bridge = CountingSessionBridge()
        val sm = TopBarStateMachine(disp, editorGuard = null, wallClockMs = { nowMs })
        sm.attachSession(InputTarget.HOST_EDITOR, 1L, bridge, policy)

        val hint = ClipboardSemanticAnalyzer.analyze("您的验证码是 482910，5分钟内有效", nowMs = nowMs, ttlMs = 10_000L)!!
        sm.showClipboardHint(hint)
        assertEquals(TopBarMode.CLIPBOARD_HINT, sm.uiState.value.mode)

        // Advance past TTL and re-emit via dismissSuffixSuggestion/onBoxSwitched-free path (toggle rail / rerank / show check)
        nowMs = 11_001L
        sm.onSuffixAccepted("") // no-op when null? Trigger emitState via dismissAssociations
        sm.dismissAssociations()
        // Explicitly re-show expired hint to verify emitState immediately drops it
        sm.showClipboardHint(hint)
        assertEquals(TopBarMode.IDLE, sm.uiState.value.mode)
        assertEquals(null, sm.uiState.value.clipboardHint)
    }
}
