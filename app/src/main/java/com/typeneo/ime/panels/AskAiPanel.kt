package com.typeneo.ime.panels

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.drawable.Drawable
import android.graphics.drawable.RippleDrawable
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.typeneo.ai.ContextProvider
import com.typeneo.contracts.AiActionTxn
import com.typeneo.contracts.AiTextClientPort
import com.typeneo.contracts.AskBufferPort
import com.typeneo.contracts.ClipboardStorePort
import com.typeneo.contracts.GraphemeCount
import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.PrivacySanitizerPort
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.RedactionRuleKind
import com.typeneo.contracts.ScopedRead
import com.typeneo.contracts.SubPanelHost
import com.typeneo.contracts.ThemeTokens
import com.typeneo.contracts.Utf16Range
import com.typeneo.contracts.WriteOutcome
import com.typeneo.ime.guard.GraphemeStepper
import java.util.concurrent.atomic.AtomicLong

/**
 * In-memory [AskBufferPort] implementation backing the dual-target `AskPanel`.
 * Never uses `EditText` or touches host `InputConnection`, keeping the IME window
 * strictly `WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE`.
 */
class InMemoryAskBuffer : AskBufferPort {
    private val buffer = StringBuilder()
    private var selStart: Int = 0
    private var selEnd: Int = 0
    private var compStart: Int = -1
    private var compEnd: Int = -1

    var caretVisible: Boolean = true
        private set

    fun toggleCaretBlink(): Boolean {
        caretVisible = !caretVisible
        return caretVisible
    }

    override fun currentText(): String = buffer.toString()

    override fun currentSelection(): Utf16Range {
        val lo = minOf(selStart, selEnd).coerceIn(0, buffer.length)
        val hi = maxOf(selStart, selEnd).coerceIn(lo, buffer.length)
        return Utf16Range(lo, hi)
    }

    override fun composingRange(): Utf16Range? {
        if (compStart < 0 || compEnd < compStart || compEnd > buffer.length) return null
        return Utf16Range(compStart, compEnd)
    }

    override fun setComposing(text: String) {
        if (compStart >= 0 && compEnd >= compStart && compEnd <= buffer.length) {
            buffer.replace(compStart, compEnd, text)
            compEnd = compStart + text.length
        } else {
            val lo = minOf(selStart, selEnd).coerceIn(0, buffer.length)
            val hi = maxOf(selStart, selEnd).coerceIn(lo, buffer.length)
            buffer.replace(lo, hi, text)
            compStart = lo
            compEnd = lo + text.length
        }
        selStart = compEnd
        selEnd = compEnd
        if (text.isEmpty()) {
            compStart = -1
            compEnd = -1
        }
    }

    override fun finishComposing() {
        compStart = -1
        compEnd = -1
    }

    override fun commitText(text: String) {
        if (compStart >= 0 && compEnd >= compStart && compEnd <= buffer.length) {
            buffer.replace(compStart, compEnd, text)
            val pos = compStart + text.length
            compStart = -1
            compEnd = -1
            selStart = pos
            selEnd = pos
            return
        }
        val lo = minOf(selStart, selEnd).coerceIn(0, buffer.length)
        val hi = maxOf(selStart, selEnd).coerceIn(lo, buffer.length)
        buffer.replace(lo, hi, text)
        val pos = lo + text.length
        selStart = pos
        selEnd = pos
    }

    override fun deleteGraphemesBefore(count: GraphemeCount): Int {
        if (count.value <= 0) return 0
        val lo = minOf(selStart, selEnd).coerceIn(0, buffer.length)
        val hi = maxOf(selStart, selEnd).coerceIn(lo, buffer.length)
        if (lo != hi) {
            val removed = hi - lo
            buffer.delete(lo, hi)
            selStart = lo
            selEnd = lo
            adjustComposingAfterDelete(lo, hi)
            return removed
        }
        if (lo == 0) return 0
        val start = GraphemeStepper.previousBoundary(buffer, lo).let { prev ->
            var cur = prev
            var remaining = count.value - 1
            while (remaining > 0 && cur > 0) {
                cur = GraphemeStepper.previousBoundary(buffer, cur)
                remaining--
            }
            cur
        }
        val removed = lo - start
        buffer.delete(start, lo)
        selStart = start
        selEnd = start
        adjustComposingAfterDelete(start, lo)
        return removed
    }

    override fun moveCursorByGraphemes(delta: Int, extendSelection: Boolean): Utf16Range {
        if (delta == 0) return currentSelection()
        val steps = kotlin.math.abs(delta)
        if (!extendSelection) {
            var pos = if (delta < 0) minOf(selStart, selEnd) else maxOf(selStart, selEnd)
            pos = pos.coerceIn(0, buffer.length)
            repeat(steps) {
                val next = if (delta < 0) {
                    GraphemeStepper.previousBoundary(buffer, pos)
                } else {
                    GraphemeStepper.nextBoundary(buffer, pos)
                }
                if (next == pos) return@repeat
                pos = next
            }
            selStart = pos
            selEnd = pos
        } else {
            var endPos = selEnd.coerceIn(0, buffer.length)
            repeat(steps) {
                val next = if (delta < 0) {
                    GraphemeStepper.previousBoundary(buffer, endPos)
                } else {
                    GraphemeStepper.nextBoundary(buffer, endPos)
                }
                if (next == endPos) return@repeat
                endPos = next
            }
            selEnd = endPos
        }
        return currentSelection()
    }

    override fun replaceAll(text: String, cursorOffset: Int) {
        buffer.setLength(0)
        buffer.append(text)
        val clamped = cursorOffset.coerceIn(0, buffer.length)
        selStart = clamped
        selEnd = clamped
        compStart = -1
        compEnd = -1
    }

    override fun clear() {
        buffer.setLength(0)
        selStart = 0
        selEnd = 0
        compStart = -1
        compEnd = -1
    }

    private fun adjustComposingAfterDelete(delStart: Int, delEnd: Int) {
        if (compStart < 0) return
        if (delEnd <= compStart) {
            val shift = delEnd - delStart
            compStart -= shift
            compEnd -= shift
        } else if (delStart >= compEnd) {
            // Unchanged
        } else {
            compStart = -1
            compEnd = -1
        }
    }
}

data class AskTurn(
    val hostSessionId: Long,
    val conversationId: Long,
    val aiTxnId: Long,
    val question: String,
    val sourceLabel: String,
    val answerSanitized: String = "",
    val answerRestored: String = "",
    val isStreaming: Boolean = false,
    val errorMessage: String? = null,
)

data class AskUiState(
    val conversationId: Long = 1L,
    val isOpen: Boolean = false,
    val isExpanded: Boolean = false,
    val isKeyboardDocked: Boolean = false,
    val isIncognitoSingleTurn: Boolean = false,
    val isEmailOrUriEmptyDefault: Boolean = false,
    val voiceEnabled: Boolean = true,
    val turns: List<AskTurn> = emptyList(),
    val draftText: String = "",
    val draftSelection: Utf16Range = Utf16Range(0, 0),
    val draftComposing: Utf16Range? = null,
    val recomputeRequestCount: Int = 0,
)

/**
 * Pure Kotlin controller for Dual-Target `InputTarget.ASK_PANEL`.
 *
 * Invariants:
 * - IME window remains `FLAG_NOT_FOCUSABLE` (never steals host focus).
 * - Email / URI boxes (`policy.askDefaultEmptyPrompt == true`) open with EMPTY prompt unless
 *   user explicitly opts in via [attachHostTextAndSend].
 * - Incognito (`policy.askSingleTurnOnly == true`) enforces single turn with zero history retention.
 * - New Chat mints fresh `conversationId`, invalidating stale streaming callbacks.
 * - Collapse preserves history (when non-incognito) and triggers batch recompute callback on resume;
 *   NEVER writes to `InputTarget.HOST_EDITOR`.
 * - Explicit "上屏到宿主" invokes `dispatcher.commitCrossTargetToHost(expectedHostSessionId, text)`.
 */
class AskAiPanelController(
    private val dispatcher: InputActionDispatcher,
    val askBuffer: AskBufferPort,
    private val aiClient: AiTextClientPort,
    private val contextProvider: ContextProvider,
    private val sanitizer: PrivacySanitizerPort,
    private val systemClipboard: SystemClipboardPort,
    private val clipboardStore: ClipboardStorePort,
    private val subPanelHost: SubPanelHost,
    private val onBatchRecomputeRequested: (target: InputTarget, conversationId: Long) -> Unit = { _, _ -> },
    private val onTargetChanged: (InputTarget) -> Unit = {},
    private val optionalRulesProvider: () -> Set<RedactionRuleKind> = { setOf(RedactionRuleKind.EMAIL) },
    private val txnIdGenerator: () -> Long = defaultTxnSeq::incrementAndGet,
    private val onBeforeSendFlushComposing: (() -> Unit)? = null,
    private val onStateChanged: (AskUiState) -> Unit = {},
) {
    private val stateLock = Any()
    private val conversationSeq = AtomicLong(1L)
    @Volatile
    private var activeHostSessionId: Long = 0L
    private var lastAutoAskedHostText: String? = null
    @Volatile
    private var activeAiTxnId: Long = -1L
    private val mutableTurns = mutableListOf<AskTurn>()

    @Volatile
    var uiState: AskUiState = AskUiState(conversationId = conversationSeq.get())
        private set

    fun open(
        initialPrompt: String? = null,
        sourceLabel: String? = null,
    ): Boolean {
        val policy = dispatcher.currentPolicy()
        if (!policy.allowAskAi) {
            subPanelHost.showToast("当前输入框类型已禁用问 AI")
            return false
        }

        val hostSnap = dispatcher.snapshot(InputTarget.HOST_EDITOR)
        val wasOpenBefore = uiState.isOpen
        val resumingHistory = mutableTurns.isNotEmpty() && hostSnap.sessionId == activeHostSessionId

        if (hostSnap.sessionId != activeHostSessionId && mutableTurns.isNotEmpty()) {
            resetConversationForNewHostSession(hostSnap.sessionId)
        } else {
            activeHostSessionId = hostSnap.sessionId
        }

        var recomputeCount = uiState.recomputeRequestCount
        val shouldEmitHistoryRecompute = !wasOpenBefore && resumingHistory

        updateState {
            it.copy(
                isOpen = true,
                isIncognitoSingleTurn = policy.askSingleTurnOnly,
                isEmailOrUriEmptyDefault = policy.askDefaultEmptyPrompt,
                voiceEnabled = policy.allowVoice,
                turns = mutableTurns.toList(),
                draftText = askBuffer.currentText(),
                draftSelection = askBuffer.currentSelection(),
                draftComposing = askBuffer.composingRange(),
                recomputeRequestCount = recomputeCount,
            )
        }

        var didAutoSubmit = false
        if (initialPrompt != null && initialPrompt.isNotBlank()) {
            didAutoSubmit = sendPrompt(initialPrompt, sourceLabel ?: "外部传入")
        } else if (!wasOpenBefore && !policy.askDefaultEmptyPrompt) {
            // Auto-submit host input text whenever non-empty and new/changed vs last auto-asked text.
            val scope = contextProvider.readForAsk(InputTarget.HOST_EDITOR, policy)
            val autoText = when (scope) {
                is ScopedRead.FullText -> scope.text.trim()
                is ScopedRead.PartialSnippet -> scope.selectedText.trim()
                is ScopedRead.Unreadable -> ""
            }
            if (autoText.isNotEmpty() && (mutableTurns.isEmpty() || autoText != lastAutoAskedHostText)) {
                lastAutoAskedHostText = autoText
                didAutoSubmit = sendPrompt(autoText, sourceLabel ?: "来自输入框")
            }
        }
        // Zero-extra-tap follow-up: whenever no auto-submit ran (empty host editor, email/URI
        // empty default, or reopening with existing history), auto-dock keyboard and switch
        // target straight to ASK_PANEL. Avoid emitting a redundant HOST_EDITOR recompute first.
        if (!didAutoSubmit) {
            setKeyboardDocked(true)
        } else if (shouldEmitHistoryRecompute) {
            recomputeCount++
            updateState { it.copy(recomputeRequestCount = recomputeCount) }
            onBatchRecomputeRequested(
                if (uiState.isKeyboardDocked) InputTarget.ASK_PANEL else InputTarget.HOST_EDITOR,
                uiState.conversationId,
            )
        }
        return true
    }

    fun setExpanded(expanded: Boolean) {
        val wasDocked = uiState.isKeyboardDocked
        val nextDocked = if (!expanded) false else wasDocked
        updateState { it.copy(isExpanded = expanded, isKeyboardDocked = nextDocked) }
        if (wasDocked && !nextDocked) {
            subPanelHost.setAskKeyboardDocked(false)
            onTargetChanged(InputTarget.HOST_EDITOR)
        }
        subPanelHost.setAskPanelExpanded(expanded)
    }

    fun setKeyboardDocked(docked: Boolean) {
        if (docked) {
            val count = uiState.recomputeRequestCount + 1
            updateState {
                it.copy(
                    isExpanded = true,
                    isKeyboardDocked = true,
                    recomputeRequestCount = count,
                    draftText = askBuffer.currentText(),
                    draftSelection = askBuffer.currentSelection(),
                    draftComposing = askBuffer.composingRange(),
                )
            }
            onTargetChanged(InputTarget.ASK_PANEL)
            subPanelHost.setAskPanelExpanded(true)
            subPanelHost.setAskKeyboardDocked(true)
            onBatchRecomputeRequested(InputTarget.ASK_PANEL, uiState.conversationId)
        } else {
            updateState { it.copy(isKeyboardDocked = false) }
            onTargetChanged(InputTarget.HOST_EDITOR)
            subPanelHost.setAskKeyboardDocked(false)
        }
    }

    /**
     * Collapses AskPanel:
     * - NEVER writes to `HOST_EDITOR`;
     * - Preserves history when non-incognito;
     * - Clears history & invalidates stream when `askSingleTurnOnly == true`.
     */
    fun collapse() {
        if (uiState.isKeyboardDocked) {
            onTargetChanged(InputTarget.HOST_EDITOR)
            subPanelHost.setAskKeyboardDocked(false)
        }
        subPanelHost.setAskPanelExpanded(false)

        if (uiState.isIncognitoSingleTurn) {
            cancelActiveStream()
            val freshConvId = conversationSeq.incrementAndGet()
            synchronized(stateLock) {
                mutableTurns.clear()
                lastAutoAskedHostText = null
            }
            askBuffer.clear()
            updateState {
                it.copy(
                    conversationId = freshConvId,
                    isOpen = false,
                    isExpanded = false,
                    isKeyboardDocked = false,
                    turns = emptyList(),
                    draftText = "",
                    draftSelection = Utf16Range(0, 0),
                    draftComposing = null,
                )
            }
        } else {
            val snapshot = synchronized(stateLock) { mutableTurns.toList() }
            updateState {
                it.copy(
                    isOpen = false,
                    isExpanded = false,
                    isKeyboardDocked = false,
                    turns = snapshot,
                )
            }
        }
        subPanelHost.closeToActiveKeyboard()
    }

    /**
     * Mints a fresh `conversationId`, cancels active stream, clears buffer & history,
     * and invalidates all stale streaming callbacks.
     */
    fun startNewChat() {
        cancelActiveStream()
        val freshConvId = conversationSeq.incrementAndGet()
        synchronized(stateLock) {
            mutableTurns.clear()
            lastAutoAskedHostText = null
        }
        askBuffer.clear()
        val count = if (uiState.isKeyboardDocked) {
            onBatchRecomputeRequested(InputTarget.ASK_PANEL, freshConvId)
            uiState.recomputeRequestCount + 1
        } else {
            uiState.recomputeRequestCount
        }
        updateState {
            it.copy(
                conversationId = freshConvId,
                turns = emptyList(),
                draftText = "",
                draftSelection = Utf16Range(0, 0),
                draftComposing = null,
                recomputeRequestCount = count,
            )
        }
        subPanelHost.showToast("已开启全新对话")
    }

    /**
     * Explicit opt-in for Email / URI boxes to attach host editor text as a prompt.
     */
    fun attachHostTextAndSend(): Boolean {
        val policy = dispatcher.currentPolicy()
        if (!policy.allowContextRead) {
            subPanelHost.showToast("当前输入框禁止读取宿主文本")
            return false
        }
        val scope = dispatcher.getDraftWithScope(InputTarget.HOST_EDITOR)
        val text = when (scope) {
            is ScopedRead.FullText -> scope.text.trim()
            is ScopedRead.PartialSnippet -> scope.selectedText.trim()
            is ScopedRead.Unreadable -> ""
        }
        if (text.isEmpty()) {
            subPanelHost.showToast("宿主输入框为空")
            return false
        }
        sendPrompt(text, "用户主动附带")
        return true
    }

    fun sendPrompt(
        explicitQuestion: String? = null,
        sourceLabel: String? = null,
    ): Boolean {
        val policy = dispatcher.currentPolicy()
        if (!policy.allowAskAi) return false

        val fromBuffer = explicitQuestion == null
        if (fromBuffer) {
            onBeforeSendFlushComposing?.invoke()
            askBuffer.finishComposing()
        }
        val question = (explicitQuestion ?: askBuffer.currentText()).trim()
        if (question.isEmpty()) return false

        dispatcher.onExternalOrManualEdit(InputTarget.ASK_PANEL, "ask_send")

        cancelActiveStream()
        val mySessionId = activeHostSessionId
        val myConvId = uiState.conversationId
        val txnId = txnIdGenerator()
        activeAiTxnId = txnId

        // Strict single-turn incognito: ZERO history retention!
        val historyPairs: List<Pair<String, String>> = if (policy.askSingleTurnOnly) {
            mutableTurns.clear()
            emptyList()
        } else {
            mutableTurns
                .filter { it.answerSanitized.isNotEmpty() }
                .map { it.question to it.answerSanitized }
        }

        val optionalRules = optionalRulesProvider()
        val sanitized = sanitizer.sanitize(question, optionalRules)
        val label = (sourceLabel ?: "第 ${mutableTurns.size + 1} 轮追问") +
            if (sanitized.redactions.isNotEmpty()) " · 已脱敏 ${sanitized.redactions.size} 项" else ""

        val turnIndex = mutableTurns.size
        val turn = AskTurn(
            hostSessionId = mySessionId,
            conversationId = myConvId,
            aiTxnId = txnId,
            question = question,
            sourceLabel = label,
            isStreaming = true,
        )
        mutableTurns.add(turn)

        if (fromBuffer) {
            askBuffer.clear()
        }

        updateState {
            it.copy(
                turns = mutableTurns.toList(),
                draftText = askBuffer.currentText(),
                draftSelection = askBuffer.currentSelection(),
                draftComposing = askBuffer.composingRange(),
            )
        }

        val txn = AiActionTxn(
            aiTxnId = txnId,
            target = InputTarget.ASK_PANEL,
            sessionId = mySessionId,
            conversationId = myConvId,
            editVersion = dispatcher.snapshot(InputTarget.ASK_PANEL).editVersion,
            policyRev = policy.policyRev,
            readScope = ScopedRead.Unreadable("ask_prompt"),
            sanitizedRequest = sanitized,
        )

        val redactions = sanitized.redactions
        val sb = StringBuilder()

        aiClient.streamAsk(
            txn = txn,
            historyPairs = historyPairs,
            onDelta = { id, chunk ->
                val snapshot = synchronized(stateLock) {
                    if (!isCallbackCurrent(id, myConvId, mySessionId)) return@streamAsk
                    if (turnIndex !in mutableTurns.indices) return@streamAsk
                    sb.append(chunk)
                    val san = sb.toString()
                    mutableTurns[turnIndex] = mutableTurns[turnIndex].copy(
                        answerSanitized = san,
                        answerRestored = sanitizer.restore(san, redactions),
                        isStreaming = true,
                    )
                    mutableTurns.toList()
                }
                updateState { it.copy(turns = snapshot) }
            },
            onComplete = { id, fullSanitized ->
                val snapshot = synchronized(stateLock) {
                    if (!isCallbackCurrent(id, myConvId, mySessionId)) return@streamAsk
                    if (turnIndex !in mutableTurns.indices) return@streamAsk
                    val san = if (fullSanitized.isNotEmpty()) fullSanitized else sb.toString()
                    mutableTurns[turnIndex] = mutableTurns[turnIndex].copy(
                        answerSanitized = san,
                        answerRestored = sanitizer.restore(san, redactions),
                        isStreaming = false,
                    )
                    mutableTurns.toList()
                }
                updateState { it.copy(turns = snapshot) }
            },
            onError = { id, errorKind: ProbeErrorKind, msg ->
                val snapshot = synchronized(stateLock) {
                    if (!isCallbackCurrent(id, myConvId, mySessionId)) return@streamAsk
                    if (turnIndex !in mutableTurns.indices) return@streamAsk
                    mutableTurns[turnIndex] = mutableTurns[turnIndex].copy(
                        isStreaming = false,
                        errorMessage = "$errorKind: $msg",
                    )
                    mutableTurns.toList()
                }
                updateState { it.copy(turns = snapshot) }
            },
        )
        return true
    }

    /**
     * Explicit user action "上屏到宿主": routes through [InputActionDispatcher.commitCrossTargetToHost].
     */
    fun commitTurnToHost(turnIndex: Int): WriteOutcome? {
        val turn = mutableTurns.getOrNull(turnIndex) ?: return null
        val answer = turn.answerRestored
        if (answer.isEmpty()) return null
        val outcome = dispatcher.commitCrossTargetToHost(
            expectedHostSessionId = turn.hostSessionId,
            text = answer,
        )
        if (outcome.result == com.typeneo.contracts.WriteResult.COMMITTED) {
            collapse()
            subPanelHost.showToast("回答已安全上屏到宿主")
        } else {
            subPanelHost.showToast("宿主会话已变更或拒绝写入，已阻止跨会话上屏")
        }
        return outcome
    }

    fun copyTurn(turnIndex: Int): String? {
        val turn = mutableTurns.getOrNull(turnIndex) ?: return null
        val answer = turn.answerRestored
        if (answer.isEmpty()) return null
        systemClipboard.setText(answer)
        val policy = dispatcher.currentPolicy()
        if (policy.allowClipHistoryWrite) {
            clipboardStore.recordCopy(answer, isSensitive = false, policy = policy)
        }
        subPanelHost.showToast("已复制回答")
        return answer
    }

    fun onHostSessionChanged(newHostSessionId: Long) {
        if (newHostSessionId != activeHostSessionId) {
            resetConversationForNewHostSession(newHostSessionId)
        }
    }

    fun syncBufferSnapshot() {
        updateState {
            it.copy(
                draftText = askBuffer.currentText(),
                draftSelection = askBuffer.currentSelection(),
                draftComposing = askBuffer.composingRange(),
            )
        }
    }

    private fun resetConversationForNewHostSession(newHostSessionId: Long) {
        cancelActiveStream()
        activeHostSessionId = newHostSessionId
        val freshConvId = conversationSeq.incrementAndGet()
        synchronized(stateLock) {
            mutableTurns.clear()
            lastAutoAskedHostText = null
        }
        askBuffer.clear()
        updateState {
            it.copy(
                conversationId = freshConvId,
                turns = emptyList(),
                draftText = "",
                draftSelection = Utf16Range(0, 0),
                draftComposing = null,
            )
        }
    }

    private fun cancelActiveStream() {
        if (activeAiTxnId >= 0) {
            aiClient.cancelRequest(activeAiTxnId)
            activeAiTxnId = -1L
        }
    }

    private fun isCallbackCurrent(txnId: Long, convId: Long, hostSessionId: Long): Boolean =
        txnId == activeAiTxnId &&
            convId == uiState.conversationId &&
            hostSessionId == activeHostSessionId

    private fun updateState(transform: (AskUiState) -> AskUiState) {
        val next = transform(uiState)
        uiState = next
        onStateChanged(next)
    }

    companion object {
        /** IME window MUST stay `FLAG_NOT_FOCUSABLE` so AskPanel never steals host window focus. */
        const val REQUIRED_WINDOW_FLAGS: Int = WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE

        private val defaultTxnSeq = AtomicLong(2000L)
    }
}

/**
 * Pure non-focusable `View` (NOT an `EditText`!) rendering [AskBufferPort] text,
 * composing underline, and a custom blinking caret so IME window stays `FLAG_NOT_FOCUSABLE`.
 */
class AskPromptCanvasView(
    context: Context,
    private val askBuffer: AskBufferPort,
    private var tokens: ThemeTokens,
) : View(context) {

    private val density = resources.displayMetrics.density
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = PanelTheme.text(tokens)
        textSize = 13f * density
    }
    private val hintPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = PanelTheme.sub(tokens)
        textSize = 13f * density
    }
    private val caretPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = PanelTheme.accent(tokens)
        strokeWidth = 2f * density
    }
    private val composingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = PanelTheme.accent(tokens)
        strokeWidth = 1.5f * density
    }
    private val activeBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = PanelTheme.accent(tokens)
        strokeWidth = 1.25f * density
    }
    private val borderRect = RectF()

    var hint: String = "直接打字或按住空格/点右侧麦克风提问..."
    var isActiveInput: Boolean = false
        set(value) {
            if (field != value) {
                field = value
                if (value) caretOn = true
                syncBlinkSchedule()
                invalidate()
            }
        }
    private var caretOn: Boolean = true
    private val blinkRunnable = object : Runnable {
        override fun run() {
            if (!shouldBlink()) return
            caretOn = !caretOn
            invalidate()
            postDelayed(this, 530L)
        }
    }

    private fun shouldBlink(): Boolean =
        isActiveInput && isAttachedToWindow && windowVisibility == View.VISIBLE && isShown

    private fun syncBlinkSchedule() {
        removeCallbacks(blinkRunnable)
        if (shouldBlink()) {
            postDelayed(blinkRunnable, 530L)
        }
    }

    init {
        isFocusable = false
        isFocusableInTouchMode = false
    }

    fun updateTokens(newTokens: ThemeTokens) {
        tokens = newTokens
        textPaint.color = PanelTheme.text(tokens)
        hintPaint.color = PanelTheme.sub(tokens)
        caretPaint.color = PanelTheme.accent(tokens)
        composingPaint.color = PanelTheme.accent(tokens)
        activeBorderPaint.color = PanelTheme.accent(tokens)
        invalidate()
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        syncBlinkSchedule()
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(blinkRunnable)
        super.onDetachedFromWindow()
    }

    override fun onWindowVisibilityChanged(visibility: Int) {
        super.onWindowVisibilityChanged(visibility)
        syncBlinkSchedule()
    }

    override fun onVisibilityChanged(changedView: View, visibility: Int) {
        super.onVisibilityChanged(changedView, visibility)
        syncBlinkSchedule()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val text = askBuffer.currentText()
        val baseline = height / 2f - (textPaint.descent() + textPaint.ascent()) / 2f
        val startX = paddingLeft.toFloat()
        val viewportWidth = (width - paddingLeft - paddingRight).coerceAtLeast(0).toFloat()

        if (isActiveInput && width > 0 && height > 0) {
            val inset = activeBorderPaint.strokeWidth * 0.5f + 1f * density
            borderRect.set(inset, 2f * density, width - inset, height - 2f * density)
            val radius = (height * 0.5f).coerceAtLeast(6f * density)
            canvas.drawRoundRect(borderRect, radius, radius, activeBorderPaint)
        }

        val clipLeft = startX
        val clipRight = (width - paddingRight).toFloat().coerceAtLeast(clipLeft)
        canvas.save()
        canvas.clipRect(clipLeft, 0f, clipRight, height.toFloat())

        if (text.isEmpty()) {
            canvas.drawText(hint, startX, baseline, hintPaint)
            if (isActiveInput && caretOn) {
                canvas.drawLine(startX, baseline + textPaint.ascent(), startX, baseline + textPaint.descent(), caretPaint)
            }
            canvas.restore()
            return
        }

        val sel = askBuffer.currentSelection()
        val caretIdx = sel.end.coerceIn(0, text.length)
        val totalWidth = textPaint.measureText(text)
        val caretOffset = textPaint.measureText(text, 0, caretIdx)
        val scrollX = computeHorizontalScroll(
            totalTextWidth = totalWidth,
            caretOffset = caretOffset,
            viewportWidth = viewportWidth,
            caretMargin = 4f * density,
        )
        canvas.translate(-scrollX, 0f)
        canvas.drawText(text, startX, baseline, textPaint)

        askBuffer.composingRange()?.let { comp ->
            val cs = comp.start.coerceIn(0, text.length)
            val ce = comp.end.coerceIn(cs, text.length)
            val x1 = startX + textPaint.measureText(text, 0, cs)
            val x2 = startX + textPaint.measureText(text, 0, ce)
            canvas.drawLine(x1, baseline + 2f * density, x2, baseline + 2f * density, composingPaint)
        }

        if (isActiveInput && caretOn) {
            val cx = startX + caretOffset
            canvas.drawLine(cx, baseline + textPaint.ascent(), cx, baseline + textPaint.descent(), caretPaint)
        }
        canvas.restore()
    }

    companion object {
        /** Computes horizontal scroll offset so the caret and tail stay inside the viewport. */
        internal fun computeHorizontalScroll(
            totalTextWidth: Float,
            caretOffset: Float,
            viewportWidth: Float,
            caretMargin: Float = 0f,
        ): Float {
            if (viewportWidth <= 0f || totalTextWidth + caretMargin <= viewportWidth) return 0f
            val maxScroll = (totalTextWidth + caretMargin - viewportWidth).coerceAtLeast(0f)
            val keepCaretVisible = (caretOffset + caretMargin - viewportWidth).coerceAtLeast(0f)
            return keepCaretVisible.coerceIn(0f, maxScroll)
        }
    }
}

class AskAiPanelView(
    context: Context,
    private val controller: AskAiPanelController,
    private var tokens: ThemeTokens,
    private val byokConfiguredProvider: (() -> Boolean)? = null,
    private val onOpenByokSettings: (() -> Unit)? = null,
    private val onVoiceClick: (() -> Unit)? = null,
) : LinearLayout(context) {

    private val streamScroll = ScrollView(context)
    private val streamContainer = LinearLayout(context).apply { orientation = VERTICAL }
    private val promptCanvas = AskPromptCanvasView(context, controller.askBuffer, tokens)
    private val density = resources.displayMetrics.density
    private val dockIcon = AskDockIconDrawable(AskDockIconKind.KEYBOARD, PanelTheme.sub(tokens), density)
    private val voiceIcon = AskDockIconDrawable(AskDockIconKind.MIC, PanelTheme.sub(tokens), density)
    private val sendIcon = AskDockIconDrawable(AskDockIconKind.SEND_UP, PanelTheme.onAccent(tokens), density)
    private val dockBtn = ImageView(context)
    private val voiceBtn = ImageView(context)
    private val grabView: View
    private val dockBar: LinearLayout
    private val sendBtn: ImageView

    init {
        val d = resources.displayMetrics.density
        orientation = VERTICAL
        background = PanelTheme.panelBackground(tokens, opaqueFallback = true)
        val pad = PanelTheme.dp(6, d)
        setPadding(pad, PanelTheme.dp(2, d), pad, PanelTheme.dp(4, d))

        val headerRow = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, PanelTheme.dp(24, d))
        }
        grabView = View(context).apply {
            background = PanelTheme.roundedBg(PanelTheme.sub(tokens), 999f, d)
            alpha = 0.45f
            layoutParams = LayoutParams(PanelTheme.dp(34, d), PanelTheme.dp(4, d))
        }
        val grabWrap = LinearLayout(context).apply {
            gravity = Gravity.CENTER
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f)
            setOnClickListener {
                controller.setExpanded(!controller.uiState.isExpanded)
                render()
            }
            addView(grabView)
        }
        headerRow.addView(grabWrap)
        addView(headerRow)

        streamScroll.apply {
            isVerticalScrollBarEnabled = false
            background = PanelTheme.roundedBg(
                PanelTheme.surface(tokens),
                14f,
                d,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.5f,
            )
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f).apply {
                bottomMargin = PanelTheme.dp(6, d)
            }
            addView(streamContainer.apply {
                setPadding(PanelTheme.dp(10, d), PanelTheme.dp(10, d), PanelTheme.dp(10, d), PanelTheme.dp(10, d))
            })
        }
        addView(streamScroll)

        dockBar = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = PanelTheme.roundedBg(
                PanelTheme.surface(tokens),
                999f,
                d,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.75f,
            )
            setPadding(PanelTheme.dp(4, d), PanelTheme.dp(4, d), PanelTheme.dp(4, d), PanelTheme.dp(4, d))
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, PanelTheme.dp(40, d))
        }
        val iconPad = PanelTheme.dp(6, d)
        val iconRippleColor = if (tokens.isDark) 0x33FFFFFF else 0x1F000000
        dockBtn.apply {
            setImageDrawable(dockIcon)
            scaleType = ImageView.ScaleType.FIT_CENTER
            setPadding(iconPad, iconPad, iconPad, iconPad)
            background = RippleDrawable(
                ColorStateList.valueOf(iconRippleColor),
                null,
                PanelTheme.roundedBg(0xFFFFFFFF.toInt(), 999f, d),
            )
            isClickable = true
            isFocusable = true
            contentDescription = "停靠键盘"
            layoutParams = LayoutParams(PanelTheme.dp(32, d), PanelTheme.dp(32, d))
            setOnClickListener {
                controller.setKeyboardDocked(!controller.uiState.isKeyboardDocked)
                render()
            }
        }
        promptCanvas.apply {
            setPadding(PanelTheme.dp(10, d), 0, PanelTheme.dp(10, d), 0)
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f).apply {
                marginStart = PanelTheme.dp(4, d)
                marginEnd = PanelTheme.dp(4, d)
            }
            isClickable = true
            setOnClickListener {
                if (!controller.uiState.isKeyboardDocked) {
                    controller.setKeyboardDocked(true)
                    render()
                }
            }
        }
        voiceBtn.apply {
            setImageDrawable(voiceIcon)
            scaleType = ImageView.ScaleType.FIT_CENTER
            setPadding(iconPad, iconPad, iconPad, iconPad)
            background = RippleDrawable(
                ColorStateList.valueOf(iconRippleColor),
                null,
                PanelTheme.roundedBg(0xFFFFFFFF.toInt(), 999f, d),
            )
            isClickable = true
            isFocusable = true
            contentDescription = "语音输入"
            layoutParams = LayoutParams(PanelTheme.dp(32, d), PanelTheme.dp(32, d)).apply {
                marginEnd = PanelTheme.dp(4, d)
            }
            setOnClickListener {
                if (!controller.uiState.isKeyboardDocked) {
                    controller.setKeyboardDocked(true)
                    render()
                }
                onVoiceClick?.invoke()
            }
        }
        val sendPad = PanelTheme.dp(7, d)
        sendBtn = ImageView(context).apply {
            setImageDrawable(sendIcon)
            scaleType = ImageView.ScaleType.FIT_CENTER
            setPadding(sendPad, sendPad, sendPad, sendPad)
            background = RippleDrawable(
                ColorStateList.valueOf(0x40FFFFFF),
                PanelTheme.roundedBg(PanelTheme.accent(tokens), 999f, d),
                PanelTheme.roundedBg(0xFFFFFFFF.toInt(), 999f, d),
            )
            isClickable = true
            isFocusable = true
            contentDescription = "发送"
            layoutParams = LayoutParams(PanelTheme.dp(32, d), PanelTheme.dp(32, d))
            setOnClickListener {
                controller.sendPrompt()
                render()
            }
        }
        dockBar.addView(dockBtn)
        dockBar.addView(promptCanvas)
        if (onVoiceClick != null) {
            dockBar.addView(voiceBtn)
        }
        dockBar.addView(sendBtn)
        addView(dockBar)

        render()
    }

    fun updateTokens(newTokens: ThemeTokens) {
        tokens = newTokens
        val d = resources.displayMetrics.density
        background = PanelTheme.panelBackground(tokens, opaqueFallback = true)
        grabView.background = PanelTheme.roundedBg(PanelTheme.sub(tokens), 999f, d)
        streamScroll.background = PanelTheme.roundedBg(
            PanelTheme.surface(tokens),
            14f,
            d,
            strokeColor = PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
        )
        dockBar.background = PanelTheme.roundedBg(
            PanelTheme.surface(tokens),
            999f,
            d,
            strokeColor = PanelTheme.border(tokens),
            strokeWidthDp = 0.75f,
        )
        val iconRippleColor = if (tokens.isDark) 0x33FFFFFF else 0x1F000000
        dockBtn.background = RippleDrawable(
            ColorStateList.valueOf(iconRippleColor),
            null,
            PanelTheme.roundedBg(0xFFFFFFFF.toInt(), 999f, d),
        )
        voiceBtn.background = RippleDrawable(
            ColorStateList.valueOf(iconRippleColor),
            null,
            PanelTheme.roundedBg(0xFFFFFFFF.toInt(), 999f, d),
        )
        sendBtn.background = RippleDrawable(
            ColorStateList.valueOf(0x40FFFFFF),
            PanelTheme.roundedBg(PanelTheme.accent(tokens), 999f, d),
            PanelTheme.roundedBg(0xFFFFFFFF.toInt(), 999f, d),
        )
        voiceIcon.iconColor = PanelTheme.sub(tokens)
        sendIcon.iconColor = PanelTheme.onAccent(tokens)
        promptCanvas.updateTokens(tokens)
        render()
    }

    fun render(state: AskUiState = controller.uiState) {
        val d = resources.displayMetrics.density
        dockIcon.iconColor = if (state.isKeyboardDocked) PanelTheme.accent(tokens) else PanelTheme.sub(tokens)
        dockBtn.contentDescription = if (state.isKeyboardDocked) "收起停靠键盘" else "停靠键盘"
        voiceBtn.isEnabled = state.voiceEnabled
        voiceBtn.alpha = if (state.voiceEnabled) 1f else 0.35f
        val docked = state.isKeyboardDocked
        promptCanvas.isActiveInput = docked
        promptCanvas.hint = if (docked) {
            "直接输入或按住空格/语音提问..."
        } else {
            "输入想问 AI 的内容..."
        }
        val streamPadH = PanelTheme.dp(10, d)
        val streamPadV = PanelTheme.dp(if (docked) 7 else 10, d)
        streamContainer.setPadding(streamPadH, streamPadV, streamPadH, streamPadV)
        streamContainer.removeAllViews()

        val hasUnconfiguredError = state.turns.any {
            it.errorMessage?.contains("UNCONFIGURED", ignoreCase = true) == true
        }
        val byokMissing = byokConfiguredProvider?.invoke() == false

        if ((byokMissing || hasUnconfiguredError) && onOpenByokSettings != null) {
            val card = LinearLayout(context).apply {
                orientation = VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                background = PanelTheme.roundedBg(
                    PanelTheme.accentSoft(tokens),
                    12f,
                    d,
                    strokeColor = PanelTheme.border(tokens),
                    strokeWidthDp = 0.5f,
                )
                setPadding(
                    PanelTheme.dp(12, d),
                    PanelTheme.dp(if (docked) 7 else 10, d),
                    PanelTheme.dp(12, d),
                    PanelTheme.dp(if (docked) 7 else 10, d),
                )
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = PanelTheme.dp(if (docked) 6 else 8, d)
                }
            }
            card.addView(TextView(context).apply {
                text = "尚未配置 AI 推理模型"
                textSize = 12.5f
                gravity = Gravity.CENTER
                setTextColor(PanelTheme.text(tokens))
            })
            card.addView(PanelTheme.flatButton(
                context = context,
                label = "前往 AI 模型配置 ›",
                textColor = PanelTheme.onAccent(tokens),
                bgColor = PanelTheme.accent(tokens),
                radiusDp = 999f,
                density = d,
                textSizeSp = 11.5f,
                padHDp = 12,
                padVDp = 4,
            ) { onOpenByokSettings.invoke() }.apply {
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(if (docked) 26 else 28, d)).apply {
                    topMargin = PanelTheme.dp(if (docked) 5 else 6, d)
                }
            })
            streamContainer.addView(card)
        }

        if (state.turns.isEmpty()) {
            streamContainer.addView(TextView(context).apply {
                text = when {
                    state.isEmailOrUriEmptyDefault ->
                        "当前为邮箱/网址框，默认打开空追问框（不自动附带宿主文本）"
                    docked ->
                        "已停靠键盘，直接输入即可连续追问"
                    else ->
                        "点击输入框或左下角键盘图标即可停靠打字追问"
                }
                textSize = if (docked) 12f else 12.5f
                gravity = Gravity.CENTER
                setTextColor(PanelTheme.sub(tokens))
                setPadding(0, PanelTheme.dp(if (docked) 4 else 12, d), 0, PanelTheme.dp(if (docked) 2 else 8, d))
            })
            if (state.isEmailOrUriEmptyDefault) {
                streamContainer.addView(PanelTheme.flatButton(
                    context = context,
                    label = "+ 主动附带当前宿主文本提问",
                    textColor = PanelTheme.accent(tokens),
                    bgColor = PanelTheme.accentSoft(tokens),
                    radiusDp = 999f,
                    density = d,
                    textSizeSp = 11.5f,
                    padHDp = 12,
                ) {
                    controller.attachHostTextAndSend()
                    render()
                }.apply {
                    layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(28, d)).apply {
                        gravity = Gravity.CENTER_HORIZONTAL
                    }
                })
            }
            promptCanvas.invalidate()
            return
        }

        state.turns.forEachIndexed { idx, turn ->
            val turnView = LinearLayout(context).apply {
                orientation = VERTICAL
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = PanelTheme.dp(12, d)
                }
            }
            if (turn.sourceLabel.isNotBlank()) {
                turnView.addView(TextView(context).apply {
                    text = turn.sourceLabel
                    textSize = 10.5f
                    setTextColor(PanelTheme.sub(tokens))
                    layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                        bottomMargin = PanelTheme.dp(4, d)
                    }
                })
            }
            val questionBubble = LinearLayout(context).apply {
                orientation = VERTICAL
                background = PanelTheme.roundedBg(PanelTheme.accentSoft(tokens), 12f, d)
                setPadding(PanelTheme.dp(10, d), PanelTheme.dp(7, d), PanelTheme.dp(10, d), PanelTheme.dp(7, d))
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = PanelTheme.dp(6, d)
                }
            }
            questionBubble.addView(TextView(context).apply {
                text = turn.question
                textSize = 13f
                setLineSpacing(0f, 1.32f)
                setTextColor(PanelTheme.text(tokens))
            })
            turnView.addView(questionBubble)

            val err = turn.errorMessage
            val displayAnswer = when {
                err != null && err.contains("UNCONFIGURED", ignoreCase = true) -> "未配置 AI 推理模型，请先前往 AI 模型配置"
                err != null -> err
                else -> turn.answerRestored.ifEmpty { if (turn.isStreaming) "思考中..." else "" }
            }
            val answerCard = LinearLayout(context).apply {
                orientation = VERTICAL
                background = PanelTheme.roundedBg(
                    PanelTheme.bg(tokens),
                    12f,
                    d,
                    strokeColor = PanelTheme.border(tokens),
                    strokeWidthDp = 0.5f,
                )
                setPadding(PanelTheme.dp(10, d), PanelTheme.dp(8, d), PanelTheme.dp(10, d), PanelTheme.dp(8, d))
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT)
            }
            answerCard.addView(TextView(context).apply {
                text = displayAnswer
                textSize = 13.5f
                setLineSpacing(0f, 1.38f)
                val errColor = if (tokens.isDark) 0xFFF87171.toInt() else 0xFFDC2626.toInt()
                setTextColor(if (err != null) errColor else PanelTheme.text(tokens))
            })
            if (turn.answerRestored.isNotEmpty()) {
                val links = LinearLayout(context).apply {
                    orientation = HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply {
                        topMargin = PanelTheme.dp(8, d)
                    }
                }
                links.addView(PanelTheme.flatButton(
                    context = context,
                    label = "上屏到宿主",
                    textColor = PanelTheme.accent(tokens),
                    bgColor = PanelTheme.accentSoft(tokens),
                    radiusDp = 999f,
                    density = d,
                    textSizeSp = 11.5f,
                    padHDp = 11,
                ) { controller.commitTurnToHost(idx) }.apply {
                    layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(30, d)).apply {
                        marginEnd = PanelTheme.dp(8, d)
                    }
                })
                links.addView(PanelTheme.flatButton(
                    context = context,
                    label = "复制",
                    textColor = PanelTheme.text(tokens),
                    bgColor = PanelTheme.surface(tokens),
                    radiusDp = 999f,
                    density = d,
                    textSizeSp = 11.5f,
                    strokeColor = PanelTheme.border(tokens),
                    strokeWidthDp = 0.5f,
                    padHDp = 11,
                ) { controller.copyTurn(idx) }.apply {
                    layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(30, d))
                })
                answerCard.addView(links)
            }
            turnView.addView(answerCard)
            streamContainer.addView(turnView)
        }
        promptCanvas.invalidate()
        streamScroll.post { streamScroll.fullScroll(View.FOCUS_DOWN) }
    }
}

private enum class AskDockIconKind {
    KEYBOARD,
    MIC,
    SEND_UP,
}

private class AskDockIconDrawable(
    private val kind: AskDockIconKind,
    initialColor: Int,
    private val density: Float,
) : Drawable() {

    var iconColor: Int = initialColor
        set(value) {
            if (field != value) {
                field = value
                invalidateSelf()
            }
        }

    private var iconAlpha: Int = 255

    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
        color = initialColor
    }

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
        color = initialColor
    }

    private val path = Path()

    override fun draw(canvas: Canvas) {
        val b = bounds
        val w = b.width().toFloat()
        val h = b.height().toFloat()
        if (w <= 0f || h <= 0f) return

        val size = minOf(w, h)
        val scale = size / 24f
        val ox = b.left + (w - size) * 0.5f
        val oy = b.top + (h - size) * 0.5f

        val effectiveAlpha = ((Color.alpha(iconColor) * iconAlpha) / 255).coerceIn(0, 255)
        strokePaint.color = iconColor
        strokePaint.alpha = effectiveAlpha
        fillPaint.color = iconColor
        fillPaint.alpha = effectiveAlpha
        strokePaint.strokeWidth = if (kind == AskDockIconKind.SEND_UP) 2.3f else 1.85f

        canvas.save()
        canvas.translate(ox, oy)
        canvas.scale(scale, scale)

        when (kind) {
            AskDockIconKind.KEYBOARD -> {
                canvas.drawRoundRect(RectF(2.5f, 5.5f, 21.5f, 18.5f), 2.2f, 2.2f, strokePaint)
                canvas.drawCircle(6.5f, 9.2f, 0.9f, fillPaint)
                canvas.drawCircle(10.17f, 9.2f, 0.9f, fillPaint)
                canvas.drawCircle(13.83f, 9.2f, 0.9f, fillPaint)
                canvas.drawCircle(17.5f, 9.2f, 0.9f, fillPaint)
                canvas.drawCircle(7.8f, 12.2f, 0.9f, fillPaint)
                canvas.drawCircle(12.0f, 12.2f, 0.9f, fillPaint)
                canvas.drawCircle(16.2f, 12.2f, 0.9f, fillPaint)
                canvas.drawLine(7.5f, 15.3f, 16.5f, 15.3f, strokePaint)
            }

            AskDockIconKind.MIC -> {
                canvas.drawRoundRect(RectF(9f, 3f, 15f, 13.5f), 3f, 3f, strokePaint)
                path.reset()
                path.arcTo(RectF(6f, 4.5f, 18f, 16.5f), 0f, 180f, true)
                canvas.drawPath(path, strokePaint)
                canvas.drawLine(12f, 16.5f, 12f, 20.5f, strokePaint)
                canvas.drawLine(8.5f, 20.5f, 15.5f, 20.5f, strokePaint)
            }

            AskDockIconKind.SEND_UP -> {
                canvas.drawLine(12f, 18.5f, 12f, 5.5f, strokePaint)
                path.reset()
                path.moveTo(6.5f, 11f)
                path.lineTo(12f, 5.5f)
                path.lineTo(17.5f, 11f)
                canvas.drawPath(path, strokePaint)
            }
        }

        canvas.restore()
    }

    override fun setAlpha(alpha: Int) {
        iconAlpha = alpha.coerceIn(0, 255)
        invalidateSelf()
    }

    override fun setColorFilter(colorFilter: ColorFilter?) {
        strokePaint.colorFilter = colorFilter
        fillPaint.colorFilter = colorFilter
        invalidateSelf()
    }

    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT

    override fun getIntrinsicWidth(): Int = (20f * density + 0.5f).toInt()
    override fun getIntrinsicHeight(): Int = (20f * density + 0.5f).toInt()
}
