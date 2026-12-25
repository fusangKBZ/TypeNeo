package com.typeneo.ime.panels

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.Button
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
                pos = if (delta < 0) {
                    GraphemeStepper.previousBoundary(buffer, pos)
                } else {
                    GraphemeStepper.nextBoundary(buffer, pos)
                }
            }
            selStart = pos
            selEnd = pos
        } else {
            var endPos = selEnd.coerceIn(0, buffer.length)
            repeat(steps) {
                endPos = if (delta < 0) {
                    GraphemeStepper.previousBoundary(buffer, endPos)
                } else {
                    GraphemeStepper.nextBoundary(buffer, endPos)
                }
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
    private val onStateChanged: (AskUiState) -> Unit = {},
) {
    private val conversationSeq = AtomicLong(1L)
    private var activeHostSessionId: Long = 0L
    private var activeAiTxnId: Long = -1L
    private val mutableTurns = mutableListOf<AskTurn>()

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
        if (!wasOpenBefore && resumingHistory) {
            recomputeCount++
            onBatchRecomputeRequested(
                if (uiState.isKeyboardDocked) InputTarget.ASK_PANEL else InputTarget.HOST_EDITOR,
                uiState.conversationId,
            )
        }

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

        if (initialPrompt != null && initialPrompt.isNotBlank()) {
            sendPrompt(initialPrompt, sourceLabel ?: "外部传入")
        } else if (!policy.askDefaultEmptyPrompt && mutableTurns.isEmpty()) {
            // Only auto-attach host context when policy does NOT require an empty prompt.
            val scope = contextProvider.readForAsk(InputTarget.HOST_EDITOR, policy)
            val autoText = when (scope) {
                is ScopedRead.FullText -> scope.text.trim()
                is ScopedRead.PartialSnippet -> scope.selectedText.trim()
                is ScopedRead.Unreadable -> ""
            }
            if (autoText.isNotEmpty()) {
                sendPrompt(autoText, sourceLabel ?: "来自输入框")
            }
        }
        return true
    }

    fun setExpanded(expanded: Boolean) {
        subPanelHost.setAskPanelExpanded(expanded)
        var docked = uiState.isKeyboardDocked
        if (!expanded && docked) {
            docked = false
            subPanelHost.setAskKeyboardDocked(false)
            onTargetChanged(InputTarget.HOST_EDITOR)
        }
        updateState { it.copy(isExpanded = expanded, isKeyboardDocked = docked) }
    }

    fun setKeyboardDocked(docked: Boolean) {
        if (docked) {
            onTargetChanged(InputTarget.ASK_PANEL)
            subPanelHost.setAskPanelExpanded(true)
            subPanelHost.setAskKeyboardDocked(true)
            val count = uiState.recomputeRequestCount + 1
            onBatchRecomputeRequested(InputTarget.ASK_PANEL, uiState.conversationId)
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
        } else {
            onTargetChanged(InputTarget.HOST_EDITOR)
            subPanelHost.setAskKeyboardDocked(false)
            updateState { it.copy(isKeyboardDocked = false) }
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
            mutableTurns.clear()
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
            updateState {
                it.copy(
                    isOpen = false,
                    isExpanded = false,
                    isKeyboardDocked = false,
                    turns = mutableTurns.toList(),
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
        mutableTurns.clear()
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
            if (sanitized.redactions.isNotEmpty()) " · 🛡已脱敏 ${sanitized.redactions.size} 项" else ""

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
                if (!isCallbackCurrent(id, myConvId, mySessionId)) return@streamAsk
                sb.append(chunk)
                val san = sb.toString()
                mutableTurns[turnIndex] = mutableTurns[turnIndex].copy(
                    answerSanitized = san,
                    answerRestored = sanitizer.restore(san, redactions),
                    isStreaming = true,
                )
                updateState { it.copy(turns = mutableTurns.toList()) }
            },
            onComplete = { id, fullSanitized ->
                if (!isCallbackCurrent(id, myConvId, mySessionId)) return@streamAsk
                val san = if (fullSanitized.isNotEmpty()) fullSanitized else sb.toString()
                mutableTurns[turnIndex] = mutableTurns[turnIndex].copy(
                    answerSanitized = san,
                    answerRestored = sanitizer.restore(san, redactions),
                    isStreaming = false,
                )
                updateState { it.copy(turns = mutableTurns.toList()) }
            },
            onError = { id, errorKind: ProbeErrorKind, msg ->
                if (!isCallbackCurrent(id, myConvId, mySessionId)) return@streamAsk
                mutableTurns[turnIndex] = mutableTurns[turnIndex].copy(
                    isStreaming = false,
                    errorMessage = "$errorKind: $msg",
                )
                updateState { it.copy(turns = mutableTurns.toList()) }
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
        mutableTurns.clear()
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
    private val tokens: ThemeTokens,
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

    var hint: String = "输入追问..."
    private var caretOn: Boolean = true
    private val blinkRunnable = object : Runnable {
        override fun run() {
            caretOn = !caretOn
            invalidate()
            postDelayed(this, 530L)
        }
    }

    init {
        isFocusable = false
        isFocusableInTouchMode = false
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        postDelayed(blinkRunnable, 530L)
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(blinkRunnable)
        super.onDetachedFromWindow()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val text = askBuffer.currentText()
        val baseline = height / 2f - (textPaint.descent() + textPaint.ascent()) / 2f
        val startX = paddingLeft.toFloat()

        if (text.isEmpty()) {
            canvas.drawText(hint, startX, baseline, hintPaint)
            if (caretOn) {
                canvas.drawLine(startX, baseline + textPaint.ascent(), startX, baseline + textPaint.descent(), caretPaint)
            }
            return
        }

        canvas.drawText(text, startX, baseline, textPaint)

        askBuffer.composingRange()?.let { comp ->
            val cs = comp.start.coerceIn(0, text.length)
            val ce = comp.end.coerceIn(cs, text.length)
            val x1 = startX + textPaint.measureText(text, 0, cs)
            val x2 = startX + textPaint.measureText(text, 0, ce)
            canvas.drawLine(x1, baseline + 2f * density, x2, baseline + 2f * density, composingPaint)
        }

        if (caretOn) {
            val sel = askBuffer.currentSelection()
            val caretIdx = sel.end.coerceIn(0, text.length)
            val cx = startX + textPaint.measureText(text, 0, caretIdx)
            canvas.drawLine(cx, baseline + textPaint.ascent(), cx, baseline + textPaint.descent(), caretPaint)
        }
    }
}

class AskAiPanelView(
    context: Context,
    private val controller: AskAiPanelController,
    private val tokens: ThemeTokens,
) : LinearLayout(context) {

    private val streamContainer = LinearLayout(context).apply { orientation = VERTICAL }
    private val promptCanvas = AskPromptCanvasView(context, controller.askBuffer, tokens)
    private val dockBtn = Button(context)
    private val newChatBtn = Button(context)

    init {
        val d = resources.displayMetrics.density
        orientation = VERTICAL
        setBackgroundColor(PanelTheme.bg(tokens))
        val pad = PanelTheme.dp(6, d)
        setPadding(pad, PanelTheme.dp(2, d), pad, PanelTheme.dp(4, d))

        val headerRow = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, PanelTheme.dp(26, d))
        }
        val grab = View(context).apply {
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
            addView(grab)
        }
        newChatBtn.apply {
            text = "新对话"
            isAllCaps = false
            textSize = 11f
            setTextColor(PanelTheme.accent(tokens))
            background = PanelTheme.roundedBg(PanelTheme.accentSoft(tokens), 999f, d)
            setPadding(PanelTheme.dp(8, d), 0, PanelTheme.dp(8, d), 0)
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(22, d))
            setOnClickListener {
                controller.startNewChat()
                render()
            }
        }
        headerRow.addView(grabWrap)
        headerRow.addView(newChatBtn)
        addView(headerRow)

        val streamScroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            background = PanelTheme.roundedBg(PanelTheme.surface(tokens), 12f, d)
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f).apply {
                bottomMargin = PanelTheme.dp(6, d)
            }
            addView(streamContainer.apply {
                setPadding(PanelTheme.dp(10, d), PanelTheme.dp(10, d), PanelTheme.dp(10, d), PanelTheme.dp(10, d))
            })
        }
        addView(streamScroll)

        val dockBar = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = PanelTheme.roundedBg(PanelTheme.surface(tokens), 999f, d)
            setPadding(PanelTheme.dp(6, d), PanelTheme.dp(4, d), PanelTheme.dp(6, d), PanelTheme.dp(4, d))
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, PanelTheme.dp(36, d))
        }
        dockBtn.apply {
            text = "⌨"
            isAllCaps = false
            textSize = 14f
            setTextColor(PanelTheme.sub(tokens))
            setBackgroundColor(0x00000000)
            layoutParams = LayoutParams(PanelTheme.dp(32, d), PanelTheme.dp(28, d))
            setOnClickListener {
                controller.setKeyboardDocked(!controller.uiState.isKeyboardDocked)
                render()
            }
        }
        promptCanvas.layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f).apply {
            marginStart = PanelTheme.dp(4, d)
            marginEnd = PanelTheme.dp(4, d)
        }
        val sendBtn = Button(context).apply {
            text = "发送"
            isAllCaps = false
            textSize = 11.5f
            setTextColor(0xFFFFFFFF.toInt())
            background = PanelTheme.roundedBg(PanelTheme.accent(tokens), 999f, d)
            setPadding(PanelTheme.dp(10, d), 0, PanelTheme.dp(10, d), 0)
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(28, d))
            setOnClickListener {
                controller.sendPrompt()
                render()
            }
        }
        dockBar.addView(dockBtn)
        dockBar.addView(promptCanvas)
        dockBar.addView(sendBtn)
        addView(dockBar)

        render()
    }

    fun render(state: AskUiState = controller.uiState) {
        val d = resources.displayMetrics.density
        dockBtn.setTextColor(if (state.isKeyboardDocked) PanelTheme.accent(tokens) else PanelTheme.sub(tokens))
        streamContainer.removeAllViews()

        if (state.turns.isEmpty()) {
            streamContainer.addView(TextView(context).apply {
                text = if (state.isEmailOrUriEmptyDefault) {
                    "当前为邮箱/网址框，默认打开空追问框（不自动附带宿主文本）"
                } else {
                    "点击左下角 ⌨ 可停靠完整 14/26 键连续追问"
                }
                textSize = 12.5f
                gravity = Gravity.CENTER
                setTextColor(PanelTheme.sub(tokens))
                setPadding(0, PanelTheme.dp(16, d), 0, PanelTheme.dp(8, d))
            })
            if (state.isEmailOrUriEmptyDefault) {
                streamContainer.addView(Button(context).apply {
                    text = "+ 主动附带当前宿主文本提问"
                    isAllCaps = false
                    textSize = 11.5f
                    setTextColor(PanelTheme.accent(tokens))
                    background = PanelTheme.roundedBg(PanelTheme.accentSoft(tokens), 999f, d)
                    layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(28, d)).apply {
                        gravity = Gravity.CENTER_HORIZONTAL
                    }
                    setOnClickListener {
                        controller.attachHostTextAndSend()
                        render()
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
                    bottomMargin = PanelTheme.dp(10, d)
                }
            }
            turnView.addView(TextView(context).apply {
                text = turn.sourceLabel
                textSize = 10.5f
                setTextColor(PanelTheme.sub(tokens))
            })
            turnView.addView(TextView(context).apply {
                text = turn.question
                textSize = 13f
                setTextColor(PanelTheme.text(tokens))
            })
            turnView.addView(TextView(context).apply {
                text = turn.errorMessage ?: turn.answerRestored.ifEmpty { if (turn.isStreaming) "思考中..." else "" }
                textSize = 13f
                setTextColor(PanelTheme.text(tokens))
            })
            val links = LinearLayout(context).apply {
                orientation = HORIZONTAL
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply {
                    topMargin = PanelTheme.dp(3, d)
                }
            }
            links.addView(Button(context).apply {
                text = "上屏到宿主"
                isAllCaps = false
                textSize = 11.5f
                setTextColor(PanelTheme.accent(tokens))
                setBackgroundColor(0x00000000)
                setPadding(0, 0, PanelTheme.dp(12, d), 0)
                setOnClickListener { controller.commitTurnToHost(idx) }
            })
            links.addView(Button(context).apply {
                text = "复制"
                isAllCaps = false
                textSize = 11.5f
                setTextColor(PanelTheme.accent(tokens))
                setBackgroundColor(0x00000000)
                setPadding(0, 0, 0, 0)
                setOnClickListener { controller.copyTurn(idx) }
            })
            turnView.addView(links)
            streamContainer.addView(turnView)
        }
        promptCanvas.invalidate()
    }
}
