package com.typeneo.ime.topbar

import android.os.SystemClock
import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.PendingInputIntent
import com.typeneo.contracts.PendingIntentKind
import com.typeneo.contracts.RangeConfidence
import com.typeneo.contracts.SubPanelId
import com.typeneo.contracts.VisibleBatchRef
import com.typeneo.contracts.WriteOutcome
import com.typeneo.contracts.WriteResult
import com.typeneo.ime.guard.EditorGuard
import com.typeneo.ime.guard.ReconciledCommitEvent
import com.typeneo.ime.host.EngineSessionBridge
import com.typeneo.ime.host.toRust
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import uniffi.rust_ime_core.CandidateBatch
import uniffi.rust_ime_core.CandidateItem
import uniffi.rust_ime_core.KeyInput
import uniffi.rust_ime_core.SyllableOption

enum class TopBarMode {
    IDLE,
    CANDIDATE,
    SUFFIX_SUGGEST,
    SUB_PANEL_HEADER,
}

enum class ComposingPhase {
    IDLE,
    COMPOSING,
    SPOT_EDIT,
}

data class FloatingPinyinSegment(
    val slot: Int,
    val display: String,
    val isLocked: Boolean,
    val isPinned: Boolean,
    val isEditing: Boolean,
    val isOddTail: Boolean,
)

data class TopBarUiState(
    val mode: TopBarMode = TopBarMode.IDLE,
    val composingPhase: ComposingPhase = ComposingPhase.IDLE,
    val target: InputTarget = InputTarget.HOST_EDITOR,
    val activePanel: SubPanelId = SubPanelId.KEYBOARD,
    val subPanelTitle: String? = null,
    val subPanelTag: String? = null,
    val subPanelActionTag: String? = null,
    val subPanelCloseLabel: String = "返回",
    /** Partitioned right-aligned badge (`"无痕"` / `"密码模式"`), strictly separate from pinyin strip. */
    val badgeText: String? = null,
    val pinyinSegments: List<FloatingPinyinSegment> = emptyList(),
    val showTempSyllableBar: Boolean = false,
    val tempSyllableSlot: Int? = null,
    val tempSyllableOptions: List<SyllableOption> = emptyList(),
    val candidates: List<CandidateItem> = emptyList(),
    val defaultCandidateId: Long? = null,
    val activeSyllableSlot: Int? = null,
    val activeSyllableOptions: List<SyllableOption> = emptyList(),
    val hasOddTailKey: Boolean = false,
    val suffixSuggestion: SuffixSuggestion? = null,
    val showUndoChip: Boolean = false,
    val uncertainCommitPending: Boolean = false,
    val statusHint: String? = null,
)

interface TopBarActionCallbacks {
    fun onSwitchToEnglish(target: InputTarget) {}
    fun onOpenSubPanel(target: InputTarget, panelId: SubPanelId) {}
    fun onPerformEnterAction(target: InputTarget) {}
    fun onToast(message: String) {}
}

/**
 * Single 42dp TopBar state machine governing:
 * - Idle / Candidate / SuffixSuggest / SubPanelHeader modes
 * - Floating pinyin strip partitioned from incognito/password badge
 * - Non-shrinking floating temporary syllable bar
 * - Action-down immutable `VisibleBatchRef` snapshot holding against late rerank
 * - Unified one-shot [PendingInputIntent] (Space / Punctuation / SwipeUpSymbol / SwitchEn / SwitchSubPanel / Enter)
 * - Odd-tail guard (`ZX BN GH`)
 * - Two-phase `prepare_commit` -> `finish_commit` (all 4 [WriteResult] states, never silently retrying UNCERTAIN)
 * - `reconcile_commit_range` forwarding from [EditorGuard]
 * - Strict `HOST_EDITOR` vs `ASK_PANEL` session/state separation
 */
class TopBarStateMachine(
    private val dispatcher: InputActionDispatcher,
    private val editorGuard: EditorGuard?,
    private val suffixSuggester: SuffixSuggester = SuffixSuggester(),
    private val callbacks: TopBarActionCallbacks = object : TopBarActionCallbacks {},
    private val clockMs: () -> Long = { SystemClock.elapsedRealtime() },
) {
    private class TargetRuntimeState(
        val target: InputTarget,
        var sessionId: Long = 0L,
        var session: EngineSessionBridge? = null,
        var policy: InputCapabilityPolicy? = null,
        var currentInputRev: Long = 0L,
        var hasKeys: Boolean = false,
        var phase: ComposingPhase = ComposingPhase.IDLE,
        var currentBatch: CandidateBatch? = null,
        var pendingRerankBatch: CandidateBatch? = null,
        var heldDownBatch: CandidateBatch? = null,
        var heldDownBatchRef: VisibleBatchRef? = null,
        var pendingIntent: PendingInputIntent? = null,
        var awaitingFirstPassRev: Long? = null,
        var lockedSlots: MutableSet<Int> = mutableSetOf(),
        var pinnedSlots: MutableSet<Int> = mutableSetOf(),
        var spotEditSlot: Int? = null,
        var tempSyllableOptions: List<SyllableOption> = emptyList(),
        var undoSnapshotId: Long? = null,
        var uncertainCommitPending: Boolean = false,
        var statusHint: String? = null,
    ) {
        fun clearTransientForNewBox() {
            currentInputRev = 0L
            hasKeys = false
            phase = ComposingPhase.IDLE
            currentBatch = null
            pendingRerankBatch = null
            heldDownBatch = null
            heldDownBatchRef = null
            pendingIntent = null
            awaitingFirstPassRev = null
            lockedSlots.clear()
            pinnedSlots.clear()
            spotEditSlot = null
            tempSyllableOptions = emptyList()
            undoSnapshotId = null
            uncertainCommitPending = false
            statusHint = null
        }
    }

    private val states = mapOf(
        InputTarget.HOST_EDITOR to TargetRuntimeState(InputTarget.HOST_EDITOR),
        InputTarget.ASK_PANEL to TargetRuntimeState(InputTarget.ASK_PANEL),
    )

    private var activeTarget: InputTarget = InputTarget.HOST_EDITOR
    private var activePanel: SubPanelId = SubPanelId.KEYBOARD
    private var subPanelTitle: String? = null
    private var subPanelTag: String? = null
    private var subPanelActionTag: String? = null
    private var subPanelCloseLabel: String = "返回"

    private val _uiState = MutableStateFlow(TopBarUiState())
    val uiState: StateFlow<TopBarUiState> = _uiState.asStateFlow()

    fun attachSession(
        target: InputTarget,
        sessionId: Long,
        session: EngineSessionBridge,
        policy: InputCapabilityPolicy,
    ) {
        val st = stateFor(target)
        st.clearTransientForNewBox()
        st.sessionId = sessionId
        st.session = session
        st.policy = policy
        if (target == InputTarget.HOST_EDITOR) {
            suffixSuggester.clear(resetSuppress = true)
        }
        if (target == activeTarget) {
            emitState()
        }
    }

    fun updatePolicy(target: InputTarget, policy: InputCapabilityPolicy) {
        val st = stateFor(target)
        st.policy = policy
        if (!policy.allowSuffixSuggest && target == InputTarget.HOST_EDITOR) {
            suffixSuggester.clear(resetSuppress = true)
        }
        if (target == activeTarget) {
            emitState()
        }
    }

    fun switchTarget(target: InputTarget) {
        if (activeTarget == target) return
        // Cancel uncompleted press snapshot / pending intent of leaving target
        val prev = stateFor(activeTarget)
        prev.heldDownBatch = null
        prev.heldDownBatchRef = null
        prev.pendingIntent = null
        activeTarget = target
        emitState()
    }

    /** Re-decodes active composing keys for [target] (e.g. when resuming AskAI panel). */
    fun redecode(target: InputTarget = activeTarget): CandidateBatch? {
        val st = stateFor(target)
        val session = st.session ?: return null
        if (!st.hasKeys) return null
        val batch = session.redecode(null, null)
        st.currentBatch = batch
        st.currentInputRev = batch.inputRev.toLong()
        if (target == activeTarget) emitState()
        return batch
    }

    fun onBoxSwitched() {
        states.values.forEach { it.clearTransientForNewBox() }
        activePanel = SubPanelId.KEYBOARD
        subPanelTitle = null
        subPanelTag = null
        subPanelActionTag = null
        subPanelCloseLabel = "返回"
        suffixSuggester.onCommitBoundary()
        emitState()
    }

    fun openSubPanelHeader(
        panelId: SubPanelId,
        title: String,
        tag: String? = null,
        actionTag: String? = null,
        closeLabel: String = "返回",
    ) {
        activePanel = panelId
        subPanelTitle = if (panelId == SubPanelId.KEYBOARD) null else title
        subPanelTag = if (panelId == SubPanelId.KEYBOARD) null else tag
        subPanelActionTag = if (panelId == SubPanelId.KEYBOARD) null else actionTag
        subPanelCloseLabel = if (panelId == SubPanelId.KEYBOARD) "返回" else closeLabel
        emitState()
    }

    fun closeSubPanelHeader() {
        activePanel = SubPanelId.KEYBOARD
        subPanelTitle = null
        subPanelTag = null
        subPanelActionTag = null
        subPanelCloseLabel = "返回"
        emitState()
    }

    // ==================== Action-down Immutable Snapshot Holding ====================

    /**
     * Captures the currently visible [CandidateBatch] into an immutable snapshot for
     * the duration of an active pointer press (`ACTION_DOWN` .. `ACTION_UP/CANCEL`).
     * Late rerank arrivals MUST NOT replace this held snapshot.
     */
    fun onActionDown(target: InputTarget = activeTarget): VisibleBatchRef? {
        val st = stateFor(target)
        val batch = st.currentBatch
        if (batch == null || batch.sessionId.toLong() != st.sessionId) {
            st.heldDownBatch = null
            st.heldDownBatchRef = null
            return null
        }
        st.heldDownBatch = batch
        val ref = VisibleBatchRef(
            target = target,
            sessionId = batch.sessionId.toLong(),
            inputRev = batch.inputRev.toLong(),
            batchId = batch.batchId.toLong(),
            defaultCandidateId = batch.defaultCandidateId?.toLong(),
        )
        st.heldDownBatchRef = ref
        return ref
    }

    fun heldVisibleBatchRef(target: InputTarget = activeTarget): VisibleBatchRef? =
        stateFor(target).heldDownBatchRef

    fun onActionUpOrCancel(target: InputTarget = activeTarget) {
        val st = stateFor(target)
        st.heldDownBatch = null
        st.heldDownBatchRef = null
        val pending = st.pendingRerankBatch
        st.pendingRerankBatch = null
        if (pending != null &&
            pending.sessionId.toLong() == st.sessionId &&
            pending.inputRev.toLong() == st.currentInputRev
        ) {
            st.currentBatch = pending
            if (target == activeTarget) emitState()
        }
    }

    // ==================== Decoding Input & Async Batch Delivery ====================

    fun onKeyInput(
        key: KeyInput,
        contextBefore: String? = null,
        prevWord: String? = null,
        target: InputTarget = activeTarget,
    ): CandidateBatch? {
        val st = stateFor(target)
        val session = st.session ?: return null
        dispatcher.onExternalOrManualEdit(target, "key_input")
        suffixSuggester.clear(resetSuppress = true)
        st.pendingIntent = null
        st.heldDownBatch = null
        st.heldDownBatchRef = null
        st.pendingRerankBatch = null
        st.spotEditSlot = null
        st.tempSyllableOptions = emptyList()
        st.undoSnapshotId = null
        st.statusHint = null
        session.cancelRerank()

        val batch = session.pushKey(key, contextBefore, prevWord)
        applyFirstPassBatch(st, batch)
        return batch
    }

    fun onBackspaceKeyInComposing(
        contextBefore: String? = null,
        prevWord: String? = null,
        target: InputTarget = activeTarget,
    ): Boolean {
        val st = stateFor(target)
        if (!st.hasKeys) return false
        val session = st.session ?: return false
        dispatcher.onExternalOrManualEdit(target, "composing_backspace")
        st.pendingIntent = null
        st.heldDownBatch = null
        st.heldDownBatchRef = null
        st.pendingRerankBatch = null
        st.spotEditSlot = null
        st.tempSyllableOptions = emptyList()
        st.statusHint = null
        session.cancelRerank()

        val batch = session.popKey(contextBefore, prevWord)
        val segCount = batch.activeDisplayPath.size
        st.lockedSlots.removeAll { it >= segCount }
        st.pinnedSlots.removeAll { it >= segCount }
        applyFirstPassBatch(st, batch)
        return true
    }

    /**
     * Marks a new `inputRev` as awaiting its first-pass batch (e.g., immediately after
     * a pin/lock mutation before the engine delivers the new first-pass result).
     */
    fun markAwaitingFirstPass(inputRev: Long, target: InputTarget = activeTarget) {
        val st = stateFor(target)
        st.currentInputRev = inputRev
        st.awaitingFirstPassRev = inputRev
        st.hasKeys = true
        st.phase = ComposingPhase.COMPOSING
        st.currentBatch = null
        st.pendingRerankBatch = null
        st.heldDownBatch = null
        st.heldDownBatchRef = null
        if (target == activeTarget) emitState()
    }

    /**
     * Delivers a first-pass (`isReranked == false`) batch from the engine.
     * If a one-shot [PendingInputIntent] matches `(target, sessionId, inputRev, editVersion)`,
     * it is consumed and executed immediately ONCE.
     */
    fun onFirstPassBatchArrived(batch: CandidateBatch, target: InputTarget = activeTarget) {
        val st = stateFor(target)
        if (batch.sessionId.toLong() != st.sessionId) return
        if (batch.isReranked) {
            onRerankBatch(batch, target)
            return
        }
        applyFirstPassBatch(st, batch)
    }

    /**
     * Delivers an async rerank (`isReranked == true`) batch.
     * - Never triggers a waiting [PendingInputIntent] (first-pass only!).
     * - Never overwrites a snapshot currently held between `ACTION_DOWN` and `ACTION_UP`.
     */
    fun onRerankBatch(batch: CandidateBatch, target: InputTarget = activeTarget) {
        val st = stateFor(target)
        if (batch.sessionId.toLong() != st.sessionId) return
        if (batch.inputRev.toLong() != st.currentInputRev) return
        if (!st.hasKeys) return

        if (st.heldDownBatch != null) {
            // Defer UI replacement until active pointer gesture ends!
            st.pendingRerankBatch = batch
            return
        }

        st.currentBatch = batch
        if (target == activeTarget) emitState()
    }

    // ==================== Lock / Pin / Spot Edit ====================

    fun openSpotEdit(slot: Int, target: InputTarget = activeTarget) {
        val st = stateFor(target)
        val session = st.session ?: return
        if (!st.hasKeys) return
        if (st.spotEditSlot == slot) {
            closeSpotEdit(target)
            return
        }
        st.spotEditSlot = slot
        st.phase = ComposingPhase.SPOT_EDIT
        st.tempSyllableOptions = session.enumerateValidSyllables(slot)
        st.pendingIntent = null
        if (target == activeTarget) emitState()
    }

    fun closeSpotEdit(target: InputTarget = activeTarget) {
        val st = stateFor(target)
        if (st.phase == ComposingPhase.SPOT_EDIT) {
            st.phase = if (st.hasKeys) ComposingPhase.COMPOSING else ComposingPhase.IDLE
        }
        st.spotEditSlot = null
        st.tempSyllableOptions = emptyList()
        if (target == activeTarget) emitState()
    }

    fun onLockSyllable(
        slot: Int,
        code: String,
        contextBefore: String? = null,
        prevWord: String? = null,
        target: InputTarget = activeTarget,
    ): CandidateBatch? {
        val st = stateFor(target)
        val session = st.session ?: return null
        st.pendingIntent = null
        st.heldDownBatch = null
        st.heldDownBatchRef = null
        st.pendingRerankBatch = null
        session.cancelRerank()
        st.lockedSlots.add(slot)
        val batch = session.lockSyllable(slot, code, contextBefore, prevWord)
        applyFirstPassBatch(st, batch)
        return batch
    }

    fun onPinChar(
        slot: Int,
        ch: String,
        contextBefore: String? = null,
        prevWord: String? = null,
        asyncFirstPass: Boolean = false,
        target: InputTarget = activeTarget,
    ): CandidateBatch? {
        val st = stateFor(target)
        val session = st.session ?: return null
        st.pendingIntent = null
        st.heldDownBatch = null
        st.heldDownBatchRef = null
        st.pendingRerankBatch = null
        st.spotEditSlot = null
        st.tempSyllableOptions = emptyList()
        st.phase = if (st.hasKeys) ComposingPhase.COMPOSING else ComposingPhase.IDLE
        session.cancelRerank()
        st.pinnedSlots.add(slot)

        if (asyncFirstPass) {
            val nextRev = st.currentInputRev + 1L
            markAwaitingFirstPass(nextRev, target)
            return null
        }

        val batch = session.pinChar(slot, ch, contextBefore, prevWord)
        applyFirstPassBatch(st, batch)
        return batch
    }

    fun onClearTempFilter(
        contextBefore: String? = null,
        prevWord: String? = null,
        target: InputTarget = activeTarget,
    ): CandidateBatch? {
        val st = stateFor(target)
        val session = st.session ?: return null
        st.pendingIntent = null
        st.spotEditSlot = null
        st.tempSyllableOptions = emptyList()
        val batch = session.clearTempFilter(contextBefore, prevWord)
        applyFirstPassBatch(st, batch)
        return batch
    }

    fun onUnlockSlot(
        slot: Int,
        contextBefore: String? = null,
        prevWord: String? = null,
        target: InputTarget = activeTarget,
    ): CandidateBatch? {
        val st = stateFor(target)
        val session = st.session ?: return null
        st.pendingIntent = null
        st.lockedSlots.remove(slot)
        st.pinnedSlots.remove(slot)
        val batch = session.unlockSlot(slot, contextBefore, prevWord)
        applyFirstPassBatch(st, batch)
        return batch
    }

    fun onUnlockAll(
        contextBefore: String? = null,
        prevWord: String? = null,
        target: InputTarget = activeTarget,
    ): CandidateBatch? {
        val st = stateFor(target)
        val session = st.session ?: return null
        st.pendingIntent = null
        st.lockedSlots.clear()
        st.pinnedSlots.clear()
        val batch = session.unlockAll(contextBefore, prevWord)
        applyFirstPassBatch(st, batch)
        return batch
    }

    fun onClearComposingWithSnapshot(target: InputTarget = activeTarget): Long? {
        val st = stateFor(target)
        if (!st.hasKeys) return null
        val session = st.session ?: return null
        st.pendingIntent = null
        st.heldDownBatch = null
        st.heldDownBatchRef = null
        st.pendingRerankBatch = null
        session.cancelRerank()
        val snapId = session.clearComposingWithSnapshot()
        st.undoSnapshotId = snapId
        st.hasKeys = false
        st.phase = ComposingPhase.IDLE
        st.currentBatch = null
        st.lockedSlots.clear()
        st.pinnedSlots.clear()
        st.spotEditSlot = null
        st.tempSyllableOptions = emptyList()
        st.uncertainCommitPending = false
        st.statusHint = null
        if (target == activeTarget) emitState()
        return snapId
    }

    fun onUndoClear(
        contextBefore: String? = null,
        prevWord: String? = null,
        target: InputTarget = activeTarget,
    ): CandidateBatch? {
        val st = stateFor(target)
        val snapId = st.undoSnapshotId ?: return null
        val session = st.session ?: return null
        st.undoSnapshotId = null
        val batch = session.restoreSnapshot(snapId, contextBefore, prevWord)
        applyFirstPassBatch(st, batch)
        return batch
    }

    fun acknowledgeUncertainCommit(target: InputTarget = activeTarget) {
        val st = stateFor(target)
        st.uncertainCommitPending = false
        st.statusHint = null
        if (target == activeTarget) emitState()
    }

    fun cancelPendingIntent(target: InputTarget = activeTarget) {
        val st = stateFor(target)
        st.pendingIntent = null
    }

    // ==================== Unified PendingInputIntent ====================

    /**
     * Unified entry point for Space / Punctuation / SwipeUpSymbol / SwitchEn / SwitchSubPanel / Enter.
     * - If idle: executes outer action directly.
     * - If in `SPOT_EDIT`: Space confirms local spot edit only (returns to COMPOSING without committing whole sentence);
     *   other intents exit `SPOT_EDIT` first and then follow `COMPOSING` rules.
     * - If in `COMPOSING`:
     *   - Never silently retries when `uncertainCommitPending == true`.
     *   - If current `inputRev` first-pass batch is not ready yet, queues a single one-shot
     *     [PendingInputIntent] waiting ONLY for that `inputRev` first-pass batch.
     *   - Enforces odd-tail guard (`ZX BN GH`): Space commits even-pair default & keeps odd tail;
     *     punctuation/swipe-up/switch-en/switch-subpanel stay on odd tail with hint.
     */
    fun submitIntent(
        intentKind: PendingIntentKind,
        payload: String? = null,
        targetPanel: SubPanelId? = null,
        target: InputTarget = activeTarget,
    ): Boolean {
        val st = stateFor(target)
        val now = clockMs()

        if (!st.hasKeys) {
            return executeOuterActionOnly(target, intentKind, payload, targetPanel)
        }

        // SPOT_EDIT handling (Table 1.3)
        if (st.phase == ComposingPhase.SPOT_EDIT) {
            closeSpotEdit(target)
            if (intentKind == PendingIntentKind.SPACE_COMMIT) {
                st.statusHint = "已确认局部纠错，再按空格上屏整句"
                if (target == activeTarget) emitState()
                return true
            }
        }

        // UNCERTAIN invariant: NEVER silently retry on next space or intent!
        if (st.uncertainCommitPending) {
            st.statusHint = "上次上屏结果未确认，请先检查输入框或手动清除"
            callbacks.onToast(st.statusHint!!)
            if (target == activeTarget) emitState()
            return false
        }

        val editVersion = dispatcher.snapshot(target).editVersion

        // Check whether current inputRev batch is ready (prefer held snapshot if active press!)
        val candidateBatch = selectActiveBatchForCommit(st)
        val batchReady = candidateBatch != null &&
            candidateBatch.sessionId.toLong() == st.sessionId &&
            candidateBatch.inputRev.toLong() == st.currentInputRev &&
            st.awaitingFirstPassRev != st.currentInputRev

        if (!batchReady) {
            // Register one-shot PendingInputIntent awaiting ONLY this inputRev's first-pass batch!
            st.pendingIntent = PendingInputIntent(
                target = target,
                sessionId = st.sessionId,
                inputRev = st.currentInputRev,
                editVersion = editVersion,
                intentKind = intentKind,
                payload = payload,
                targetPanel = targetPanel,
                visibleBatchRef = null,
                createdMonotonicMs = now,
            )
            return true
        }

        val intent = PendingInputIntent(
            target = target,
            sessionId = st.sessionId,
            inputRev = st.currentInputRev,
            editVersion = editVersion,
            intentKind = intentKind,
            payload = payload,
            targetPanel = targetPanel,
            visibleBatchRef = VisibleBatchRef(
                target = target,
                sessionId = candidateBatch!!.sessionId.toLong(),
                inputRev = candidateBatch.inputRev.toLong(),
                batchId = candidateBatch.batchId.toLong(),
                defaultCandidateId = candidateBatch.defaultCandidateId?.toLong(),
            ),
            createdMonotonicMs = now,
        )
        return executeIntentWithBatch(st, intent, candidateBatch)
    }

    /**
     * Explicit candidate click (uses held `ACTION_DOWN` snapshot if present so late rerank
     * never hijacks the tapped candidate).
     */
    fun onCandidateClicked(
        candidateId: Long,
        target: InputTarget = activeTarget,
    ): WriteOutcome? {
        val st = stateFor(target)
        if (st.uncertainCommitPending) {
            st.statusHint = "上次上屏结果未确认，请先检查输入框或手动清除"
            callbacks.onToast(st.statusHint!!)
            if (target == activeTarget) emitState()
            return null
        }
        val batch = selectActiveBatchForCommit(st) ?: return null
        if (batch.sessionId.toLong() != st.sessionId) return null
        val item = batch.items.firstOrNull { it.candidateId.toLong() == candidateId } ?: return null
        return commitCandidateFromBatch(st, batch, item, outerIntent = null)
    }

    // ==================== Selection Reconciliation ====================

    fun onCommitRangesReconciled(event: ReconciledCommitEvent) {
        val st = stateFor(event.target)
        val session = st.session ?: return
        if (event.sessionId != st.sessionId) return
        val rustRange = event.verifiedRange?.toRust()
        if (event.upgradePriorOptimistic) {
            session.reconcileCommitRangesUpTo(event.upToCommitId, rustRange, event.monotonicTsMs)
        } else {
            session.reconcileCommitRange(event.upToCommitId, rustRange, false, event.monotonicTsMs)
        }
    }

    // ==================== Suffix Suggestion Integration ====================

    fun updateSuffixSuggestion(suggestion: SuffixSuggestion?) {
        if (activeTarget != InputTarget.HOST_EDITOR) return
        emitState(overrideSuffix = suggestion)
    }

    fun onSuffixAccepted(item: String) {
        val sg = suffixSuggester.currentSuggestion ?: return
        val target = activeTarget
        if (sg.replaceLength > 0) {
            repeat(sg.replaceLength) {
                dispatcher.deleteGraphemesBefore(target)
            }
        }
        dispatcher.commitText(target, item, 1)
        suffixSuggester.onSuggestionAccepted()
        emitState()
    }

    fun dismissSuffixSuggestion() {
        suffixSuggester.dismiss(suppressUntilBoundary = true)
        emitState()
    }

    // ==================== Internal Helpers ====================

    private fun applyFirstPassBatch(st: TargetRuntimeState, batch: CandidateBatch) {
        val newRev = batch.inputRev.toLong()
        st.currentInputRev = newRev
        if (st.awaitingFirstPassRev == newRev) {
            st.awaitingFirstPassRev = null
        }
        st.currentBatch = batch
        st.pendingRerankBatch = null
        st.hasKeys = batch.activeDisplayPath.isNotEmpty() || batch.hasOddTailKey || batch.items.isNotEmpty()
        st.phase = if (st.hasKeys) ComposingPhase.COMPOSING else ComposingPhase.IDLE
        if (!st.hasKeys) {
            st.currentBatch = null
            st.lockedSlots.clear()
            st.pinnedSlots.clear()
            st.spotEditSlot = null
            st.tempSyllableOptions = emptyList()
        }

        // Check one-shot PendingInputIntent waiting on this exact inputRev first-pass batch!
        val waiting = st.pendingIntent
        if (waiting != null) {
            val editNow = dispatcher.snapshot(st.target).editVersion
            if (waiting.target == st.target &&
                waiting.sessionId == st.sessionId &&
                waiting.inputRev == newRev &&
                waiting.editVersion == editNow
            ) {
                st.pendingIntent = null
                executeIntentWithBatch(st, waiting, batch)
                return
            } else if (waiting.inputRev < newRev || waiting.sessionId != st.sessionId) {
                // Stale intent -> discard
                st.pendingIntent = null
            }
        }

        if (st.target == activeTarget) {
            emitState()
        }
    }

    private fun selectActiveBatchForCommit(st: TargetRuntimeState): CandidateBatch? {
        return st.heldDownBatch ?: st.currentBatch
    }

    private fun executeIntentWithBatch(
        st: TargetRuntimeState,
        intent: PendingInputIntent,
        batch: CandidateBatch,
    ): Boolean {
        // Odd-tail guard (`ZX BN GH`): only SPACE_COMMIT may commit even prefix & keep odd tail.
        if (batch.hasOddTailKey && intent.intentKind != PendingIntentKind.SPACE_COMMIT) {
            st.statusHint = "请补齐尾键或清除"
            callbacks.onToast(st.statusHint!!)
            if (st.target == activeTarget) emitState()
            return false
        }

        val defaultId = batch.defaultCandidateId?.toLong()
        if (defaultId == null) {
            st.statusHint = "无合法整段候选，请点选字母或退格修改"
            callbacks.onToast(st.statusHint!!)
            if (st.target == activeTarget) emitState()
            return false
        }

        val item = batch.items.firstOrNull { it.candidateId.toLong() == defaultId }
        if (item == null) {
            st.statusHint = "候选已过期，请重试"
            if (st.target == activeTarget) emitState()
            return false
        }

        val outcome = commitCandidateFromBatch(st, batch, item, outerIntent = intent)
        return outcome?.result == WriteResult.COMMITTED
    }

    private fun commitCandidateFromBatch(
        st: TargetRuntimeState,
        batch: CandidateBatch,
        item: CandidateItem,
        outerIntent: PendingInputIntent?,
    ): WriteOutcome? {
        val session = st.session ?: return null
        val plan = session.prepareCommit(
            inputRev = batch.inputRev.toLong(),
            batchId = batch.batchId.toLong(),
            candidateId = item.candidateId.toLong(),
        )

        val outcome = dispatcher.commitText(st.target, plan.text, 1)

        // Two-phase finish_commit for ALL 4 WriteResult states!
        session.finishCommit(
            commitId = plan.commitId.toLong(),
            result = outcome.result.toRust(),
            writtenRange = outcome.writtenRange?.toRust(),
            rangeConfidence = outcome.rangeConfidence.toRust(),
            monotonicTsMs = outcome.monotonicTsMs,
        )

        when (outcome.result) {
            WriteResult.COMMITTED -> {
                st.statusHint = null
                st.uncertainCommitPending = false
                if (outcome.rangeConfidence == RangeConfidence.OPTIMISTIC) {
                    editorGuard?.registerOptimisticCommit(plan.commitId.toLong(), st.target, outcome)
                }

                // Clear active press snapshot after committing from it
                st.heldDownBatch = null
                st.heldDownBatchRef = null
                st.pendingRerankBatch = null

                // Check if odd tail or partial keys remain after commit
                val consumedEnd = plan.consumedKeys.end.toInt()
                val totalPairs = batch.activeDisplayPath.size * 2
                val totalKeys = totalPairs + if (batch.hasOddTailKey) 1 else 0
                val remains = totalKeys > consumedEnd

                if (!remains || item.isEnWhitelist) {
                    st.hasKeys = false
                    st.phase = ComposingPhase.IDLE
                    st.currentBatch = null
                    st.lockedSlots.clear()
                    st.pinnedSlots.clear()
                    st.spotEditSlot = null
                    st.tempSyllableOptions = emptyList()
                } else {
                    // Partial commit or even prefix commit leaving odd tail key (e.g. ZX BN GH -> GH remains)
                    val refreshed = session.redecode(contextBefore = null, prevWord = plan.text)
                    applyFirstPassBatch(st, refreshed)
                }

                // Execute outer action ONLY after commit succeeded!
                if (outerIntent != null && outerIntent.intentKind != PendingIntentKind.SPACE_COMMIT) {
                    executeOuterActionOnly(st.target, outerIntent.intentKind, outerIntent.payload, outerIntent.targetPanel)
                } else if (st.target == activeTarget) {
                    emitState()
                }
            }

            WriteResult.FAILED -> {
                st.statusHint = "上屏失败，请重试"
                callbacks.onToast(st.statusHint!!)
                if (st.target == activeTarget) emitState()
            }

            WriteResult.CANCELLED -> {
                // Preserve composing state, abort outer action silently.
                if (st.target == activeTarget) emitState()
            }

            WriteResult.UNCERTAIN -> {
                // HARD INVARIANT: NEVER silently retry or auto-resend UNCERTAIN commits!
                st.uncertainCommitPending = true
                st.statusHint = "上次上屏状态未确认，已暂停自动重试，请检查输入框"
                callbacks.onToast(st.statusHint!!)
                if (st.target == activeTarget) emitState()
            }
        }

        return outcome
    }

    private fun executeOuterActionOnly(
        target: InputTarget,
        intentKind: PendingIntentKind,
        payload: String?,
        targetPanel: SubPanelId?,
    ): Boolean {
        return when (intentKind) {
            PendingIntentKind.SPACE_COMMIT -> {
                suffixSuggester.onCommitBoundary()
                val out = dispatcher.commitText(target, " ", 1)
                emitState()
                out.result == WriteResult.COMMITTED
            }

            PendingIntentKind.PUNCTUATION_AFTER_COMMIT,
            PendingIntentKind.SWIPE_UP_SYMBOL_AFTER_COMMIT,
            -> {
                val text = payload ?: return false
                suffixSuggester.onCommitBoundary()
                val out = dispatcher.commitText(target, text, 1)
                emitState()
                out.result == WriteResult.COMMITTED
            }

            PendingIntentKind.SWITCH_TO_EN -> {
                suffixSuggester.onCommitBoundary()
                callbacks.onSwitchToEnglish(target)
                emitState()
                true
            }

            PendingIntentKind.SWITCH_SUB_PANEL -> {
                val panel = targetPanel ?: SubPanelId.KEYBOARD
                callbacks.onOpenSubPanel(target, panel)
                emitState()
                true
            }

            PendingIntentKind.ENTER_ACTION -> {
                suffixSuggester.onCommitBoundary()
                callbacks.onPerformEnterAction(target)
                emitState()
                true
            }
        }
    }

    private fun buildBadgeText(policy: InputCapabilityPolicy?): String? = when {
        policy == null -> null
        policy.isIncognito -> "无痕"
        else -> null
    }

    private fun buildPinyinSegments(st: TargetRuntimeState): List<FloatingPinyinSegment> {
        val batch = st.currentBatch ?: return emptyList()
        val list = ArrayList<FloatingPinyinSegment>(batch.activeDisplayPath.size + 1)
        batch.activeDisplayPath.forEachIndexed { idx, syl ->
            list.add(
                FloatingPinyinSegment(
                    slot = idx,
                    display = syl,
                    isLocked = idx in st.lockedSlots,
                    isPinned = idx in st.pinnedSlots,
                    isEditing = st.spotEditSlot == idx,
                    isOddTail = false,
                ),
            )
        }
        if (batch.hasOddTailKey) {
            list.add(
                FloatingPinyinSegment(
                    slot = batch.activeDisplayPath.size,
                    display = batch.oddTailDisplay ?: "",
                    isLocked = false,
                    isPinned = false,
                    isEditing = false,
                    isOddTail = true,
                ),
            )
        }
        return list
    }

    private fun emitState(overrideSuffix: SuffixSuggestion? = suffixSuggester.currentSuggestion) {
        val st = stateFor(activeTarget)
        if (!st.hasKeys && activePanel == SubPanelId.CANDIDATE_EXPANDED) {
            activePanel = SubPanelId.KEYBOARD
            subPanelTitle = null
            subPanelTag = null
            subPanelActionTag = null
            subPanelCloseLabel = "返回"
        }
        val suffix = if (activeTarget == InputTarget.HOST_EDITOR && !st.hasKeys) overrideSuffix else null

        val mode = when {
            activePanel == SubPanelId.ASK_AI && st.hasKeys -> TopBarMode.CANDIDATE
            activePanel != SubPanelId.KEYBOARD && activePanel != SubPanelId.CANDIDATE_EXPANDED -> TopBarMode.SUB_PANEL_HEADER
            st.hasKeys -> TopBarMode.CANDIDATE
            suffix != null -> TopBarMode.SUFFIX_SUGGEST
            else -> TopBarMode.IDLE
        }

        val batch = st.currentBatch
        val pairCount = batch?.activeDisplayPath?.size ?: 0
        val activeSlot = if (st.hasKeys) {
            st.spotEditSlot ?: (pairCount - 1).takeIf { it >= 0 }
        } else {
            null
        }
        val activeSylOpts = if (st.hasKeys && activeSlot != null) {
            if (st.spotEditSlot == activeSlot && st.tempSyllableOptions.isNotEmpty()) {
                st.tempSyllableOptions
            } else {
                st.session?.enumerateValidSyllables(activeSlot).orEmpty()
            }
        } else {
            emptyList()
        }
        _uiState.value = TopBarUiState(
            mode = mode,
            composingPhase = st.phase,
            target = activeTarget,
            activePanel = activePanel,
            subPanelTitle = subPanelTitle,
            subPanelTag = subPanelTag,
            subPanelActionTag = subPanelActionTag,
            subPanelCloseLabel = subPanelCloseLabel,
            badgeText = buildBadgeText(st.policy),
            pinyinSegments = if (st.hasKeys) buildPinyinSegments(st) else emptyList(),
            showTempSyllableBar = st.phase == ComposingPhase.SPOT_EDIT &&
                activePanel != SubPanelId.CANDIDATE_EXPANDED &&
                st.tempSyllableOptions.isNotEmpty(),
            tempSyllableSlot = st.spotEditSlot,
            tempSyllableOptions = st.tempSyllableOptions,
            candidates = if (st.hasKeys) batch?.items.orEmpty() else emptyList(),
            defaultCandidateId = if (st.hasKeys) batch?.defaultCandidateId?.toLong() else null,
            activeSyllableSlot = activeSlot,
            activeSyllableOptions = activeSylOpts,
            hasOddTailKey = st.hasKeys && (batch?.hasOddTailKey == true),
            suffixSuggestion = suffix,
            showUndoChip = st.undoSnapshotId != null && !st.hasKeys,
            uncertainCommitPending = st.uncertainCommitPending,
            statusHint = st.statusHint,
        )
    }

    private fun stateFor(target: InputTarget): TargetRuntimeState = states.getValue(target)
}
