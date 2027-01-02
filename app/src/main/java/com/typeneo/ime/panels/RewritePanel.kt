package com.typeneo.ime.panels

import android.content.Context
import android.graphics.Typeface
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.HorizontalScrollView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.typeneo.ai.ContextProvider
import com.typeneo.contracts.AiActionTxn
import com.typeneo.contracts.AiTextClientPort
import com.typeneo.contracts.ClipboardStorePort
import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.PrivacySanitizerPort
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.RedactionEntry
import com.typeneo.contracts.RedactionRuleKind
import com.typeneo.contracts.ScopedRead
import com.typeneo.contracts.SubPanelHost
import com.typeneo.contracts.ThemeTokens
import com.typeneo.contracts.Utf16Range
import com.typeneo.contracts.WriteResult
import com.typeneo.ime.guard.EditorGuard
import java.util.concurrent.atomic.AtomicLong

enum class RewriteStyle(val id: String, val label: String) {
    POLISH("polish", "润色"),
    SHORT("short", "精简"),
    FORMAL("formal", "改正式"),
    EQ("eq", "高情商"),
    CONT("cont", "续写"),
    EN("en", "译英文"),
}

enum class StaleAnchorAction {
    INSERT_AT_CURRENT_CURSOR,
    COPY_RESULT,
    CANCEL,
}

data class RewriteAnchor(
    val target: InputTarget,
    val sessionId: Long,
    val editVersion: Long,
    val policyRev: Long,
    val isSelection: Boolean,
    val selectionRange: Utf16Range?,
    val fullDraftHash: Long?,
    val contextWindowHash: Long?,
    val readScope: ScopedRead,
)

sealed interface RewriteApplyOutcome {
    data class Applied(
        val mode: String,
        val insertedAt: Int,
        val text: String,
    ) : RewriteApplyOutcome

    data class StaleAnchorBlocked(
        val reason: String,
        val currentCaretOffset: Int,
        val availableActions: List<StaleAnchorAction>,
    ) : RewriteApplyOutcome

    data class Rejected(val reason: String) : RewriteApplyOutcome
}

data class RewriteUiState(
    val originatingTarget: InputTarget,
    val style: RewriteStyle = RewriteStyle.POLISH,
    val activeStyleId: String = style.id,
    val activeStyleLabel: String = style.label,
    val availableStyles: List<com.typeneo.settings.RewriteStyleItem> = emptyList(),
    val isSelection: Boolean = false,
    val isStreaming: Boolean = false,
    val rawText: String = "",
    val sanitizedPreview: String = "",
    val redactions: List<RedactionEntry> = emptyList(),
    val disclaimer: String = "",
    val cloudSanitizedOutput: String = "",
    val restoredOutput: String = "",
    val showSanitizedPreview: Boolean = false,
    val showDiff: Boolean = false,
    val stalePrompt: RewriteApplyOutcome.StaleAnchorBlocked? = null,
    val errorMessage: String? = null,
)

/**
 * Pure Kotlin controller for Rewrite/Help-Write panel.
 *
 * Security & anchor invariants:
 * - Jointly validates `(target, sessionId, editVersion, policyRev)` + `fullDraftHash` /
 *   `contextWindowHash` before any replace or append.
 * - When anchor is stale, NEVER auto-replaces or auto-appends; explicitly preserves
 *   `selectionStart == 0` (never falls back to end-of-text!) and only offers explicit user
 *   actions ("插入到当前光标" / "复制" / "取消").
 * - Always displays sanitized preview & disclaimer from [PrivacySanitizerPort].
 */
class RewritePanelController(
    val originatingTarget: InputTarget,
    private val dispatcher: InputActionDispatcher,
    private val aiClient: AiTextClientPort,
    private val contextProvider: ContextProvider,
    private val sanitizer: PrivacySanitizerPort,
    private val systemClipboard: SystemClipboardPort,
    private val clipboardStore: ClipboardStorePort,
    private val subPanelHost: SubPanelHost,
    private val optionalRulesProvider: () -> Set<RedactionRuleKind> = { setOf(RedactionRuleKind.EMAIL) },
    private val txnIdGenerator: () -> Long = defaultTxnSeq::incrementAndGet,
    private val selectRangeHandler: (target: InputTarget, start: Int, end: Int) -> Boolean = { _, _, _ -> false },
    private val styleStore: com.typeneo.settings.RewriteStyleStorePort? = null,
    private val onStateChanged: (RewriteUiState) -> Unit = {},
) {
    @Volatile
    var uiState: RewriteUiState = run {
        val initialEnabled = styleStore?.listEnabled()?.takeIf { it.isNotEmpty() } ?: defaultStyleItems()
        val first = initialEnabled.first()
        RewriteUiState(
            originatingTarget = originatingTarget,
            style = RewriteStyle.entries.firstOrNull { it.id == first.id } ?: RewriteStyle.POLISH,
            activeStyleId = first.id,
            activeStyleLabel = first.label,
            availableStyles = initialEnabled,
        )
    }
        private set

    @Volatile
    var anchor: RewriteAnchor? = null
        private set

    @Volatile
    private var activeTxnId: Long = -1L

    fun open(
        fallbackText: String? = null,
        style: RewriteStyle? = null,
    ): Boolean {
        val policy = dispatcher.currentPolicy()
        if (!policy.allowRewrite) {
            subPanelHost.showToast("当前输入框类型已禁用帮写与改写")
            return false
        }
        val enabledStyles = currentEnabledStyles()
        val chosen = if (style != null) {
            enabledStyles.firstOrNull { it.id == style.id } ?: enabledStyles.first()
        } else {
            enabledStyles.first()
        }
        val mappedEnum = RewriteStyle.entries.firstOrNull { it.id == chosen.id } ?: (style ?: RewriteStyle.POLISH)

        val snap = dispatcher.snapshot(originatingTarget)
        val scope = contextProvider.readForRewrite(originatingTarget, policy)
        val sel = snap.selection
        val isSel = when (scope) {
            is ScopedRead.PartialSnippet -> scope.anchorRange.start != scope.anchorRange.end
            is ScopedRead.FullText -> sel != null && sel.start != sel.end
            is ScopedRead.Unreadable -> false
        }

        val rawText = when (scope) {
            is ScopedRead.FullText -> {
                if (sel != null && sel.start != sel.end) {
                    val s = minOf(sel.start, sel.end).coerceIn(0, scope.text.length)
                    val e = maxOf(sel.start, sel.end).coerceIn(s, scope.text.length)
                    scope.text.substring(s, e)
                } else {
                    scope.text.ifBlank { fallbackText.orEmpty() }
                }
            }

            is ScopedRead.PartialSnippet -> scope.selectedText.ifBlank { fallbackText.orEmpty() }

            is ScopedRead.Unreadable -> fallbackText.orEmpty()
        }

        anchor = RewriteAnchor(
            target = originatingTarget,
            sessionId = snap.sessionId,
            editVersion = snap.editVersion,
            policyRev = snap.policyRev,
            isSelection = isSel,
            selectionRange = when (scope) {
                is ScopedRead.PartialSnippet -> scope.anchorRange
                else -> sel?.let { Utf16Range(minOf(it.start, it.end), maxOf(it.start, it.end)) }
            },
            fullDraftHash = (scope as? ScopedRead.FullText)?.fullDraftHash ?: snap.fullDraftHash,
            contextWindowHash = (scope as? ScopedRead.PartialSnippet)?.contextWindowHash ?: snap.contextWindowHash,
            readScope = scope,
        )

        if (rawText.isBlank()) {
            updateState {
                it.copy(
                    style = mappedEnum,
                    activeStyleId = chosen.id,
                    activeStyleLabel = chosen.label,
                    availableStyles = enabledStyles,
                    isSelection = isSel,
                    isStreaming = false,
                    rawText = "",
                    sanitizedPreview = "",
                    redactions = emptyList(),
                    disclaimer = "",
                    cloudSanitizedOutput = "",
                    restoredOutput = "",
                    showSanitizedPreview = false,
                    showDiff = false,
                    stalePrompt = null,
                    errorMessage = null,
                )
            }
            return true
        }

        runRewrite(rawText, mappedEnum, chosen.id, chosen.label, enabledStyles)
        return true
    }

    fun rewriteExternalText(text: String, style: RewriteStyle? = null): Boolean {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) {
            subPanelHost.showToast("剪贴板为空")
            return false
        }
        val currentAnchor = anchor ?: run {
            val snap = dispatcher.snapshot(originatingTarget)
            RewriteAnchor(
                target = originatingTarget,
                sessionId = snap.sessionId,
                editVersion = snap.editVersion,
                policyRev = snap.policyRev,
                isSelection = false,
                selectionRange = snap.selection,
                fullDraftHash = snap.fullDraftHash,
                contextWindowHash = snap.contextWindowHash,
                readScope = ScopedRead.Unreadable("clipboard_import"),
            ).also { anchor = it }
        }
        anchor = currentAnchor.copy(isSelection = false)
        val enabledStyles = currentEnabledStyles()
        val match = if (style != null) {
            enabledStyles.firstOrNull { it.id == style.id } ?: enabledStyles.first()
        } else {
            enabledStyles.firstOrNull { it.id == uiState.activeStyleId } ?: enabledStyles.first()
        }
        val mappedEnum = RewriteStyle.entries.firstOrNull { it.id == match.id } ?: (style ?: uiState.style)
        runRewrite(trimmed, mappedEnum, match.id, match.label, enabledStyles)
        return true
    }

    fun selectStyle(style: RewriteStyle) {
        selectStyleById(style.id)
    }

    fun selectStyleById(styleId: String) {
        val enabledStyles = currentEnabledStyles()
        val target = enabledStyles.firstOrNull { it.id == styleId }
            ?: styleStore?.findById(styleId)
            ?: defaultStyleItems().firstOrNull { it.id == styleId }
            ?: return
        val mapped = RewriteStyle.entries.firstOrNull { it.id == target.id } ?: uiState.style
        if (uiState.rawText.isBlank()) {
            updateState {
                it.copy(
                    style = mapped,
                    activeStyleId = target.id,
                    activeStyleLabel = target.label,
                    availableStyles = enabledStyles,
                )
            }
            return
        }
        runRewrite(uiState.rawText, mapped, target.id, target.label, enabledStyles)
    }

    fun refreshStyles() {
        val enabled = currentEnabledStyles()
        val cur = enabled.firstOrNull { it.id == uiState.activeStyleId } ?: enabled.first()
        val mapped = RewriteStyle.entries.firstOrNull { it.id == cur.id } ?: uiState.style
        updateState {
            it.copy(
                style = mapped,
                activeStyleId = cur.id,
                activeStyleLabel = cur.label,
                availableStyles = enabled,
            )
        }
    }

    fun toggleStyleEnabledInline(styleId: String, enabled: Boolean): Boolean {
        val store = styleStore ?: return false
        val ok = store.setEnabled(styleId, enabled)
        if (!ok) {
            subPanelHost.showToast("至少需保留 1 个启用风格")
            return false
        }
        refreshStyles()
        return true
    }

    fun moveStyleToTopInline(styleId: String): Boolean {
        val store = styleStore ?: return false
        if (!store.moveToTop(styleId)) return false
        val label = store.findById(styleId)?.label
        if (label != null) {
            subPanelHost.showToast("已将「$label」置顶")
        }
        refreshStyles()
        return true
    }

    fun allConfiguredStyles(): List<com.typeneo.settings.RewriteStyleItem> =
        styleStore?.listAll() ?: defaultStyleItems()

    fun retry() {
        if (uiState.rawText.isBlank()) return
        runRewrite(uiState.rawText, uiState.style, uiState.activeStyleId, uiState.activeStyleLabel, currentEnabledStyles())
    }

    private fun currentEnabledStyles(): List<com.typeneo.settings.RewriteStyleItem> =
        styleStore?.listEnabled()?.takeIf { it.isNotEmpty() } ?: defaultStyleItems()

    private fun defaultStyleItems(): List<com.typeneo.settings.RewriteStyleItem> =
        com.typeneo.settings.RewriteStyleStorePort.defaultBuiltins()

    fun toggleSanitizedPreview() {
        updateState {
            it.copy(
                showSanitizedPreview = !it.showSanitizedPreview,
                showDiff = false,
            )
        }
    }

    fun toggleDiff() {
        updateState {
            it.copy(
                showDiff = !it.showDiff,
                showSanitizedPreview = false,
            )
        }
    }

    fun cancel() {
        if (activeTxnId >= 0) {
            aiClient.cancelRequest(activeTxnId)
            activeTxnId = -1L
        }
        updateState { it.copy(isStreaming = false, stalePrompt = null) }
    }

    /**
     * Jointly validates `(target, sessionId, editVersion, policyRev)` +
     * `fullDraftHash` / `contextWindowHash`. Returns null if valid, or a non-null reason if stale.
     */
    fun validateAnchor(): String? {
        val currentAnchor = anchor ?: return "missing_anchor"
        val currentSnap = dispatcher.snapshot(currentAnchor.target)

        if (currentSnap.target != currentAnchor.target) return "target_changed"
        if (currentSnap.sessionId != currentAnchor.sessionId) return "session_changed"
        if (currentSnap.editVersion != currentAnchor.editVersion) return "edit_version_changed"
        if (currentSnap.policyRev != currentAnchor.policyRev) return "policy_rev_changed"

        val currentRead = contextProvider.readDraft(currentAnchor.target)

        when (currentAnchor.readScope) {
            is ScopedRead.FullText -> {
                if (currentRead !is ScopedRead.FullText) return "draft_scope_changed"
                if (currentAnchor.fullDraftHash != null &&
                    currentRead.fullDraftHash != currentAnchor.fullDraftHash
                ) {
                    return "full_draft_hash_mismatch"
                }
                if (currentSnap.fullDraftHash != null &&
                    currentAnchor.fullDraftHash != null &&
                    currentSnap.fullDraftHash != currentAnchor.fullDraftHash
                ) {
                    return "snapshot_draft_hash_mismatch"
                }
            }

            is ScopedRead.PartialSnippet -> {
                if (currentRead !is ScopedRead.PartialSnippet) return "snippet_scope_changed"
                if (currentAnchor.contextWindowHash != null &&
                    currentRead.contextWindowHash != currentAnchor.contextWindowHash
                ) {
                    return "context_window_hash_mismatch"
                }
                if (currentSnap.contextWindowHash != null &&
                    currentAnchor.contextWindowHash != null &&
                    currentSnap.contextWindowHash != currentAnchor.contextWindowHash
                ) {
                    return "snapshot_context_hash_mismatch"
                }
                if (currentAnchor.selectionRange != null &&
                    currentRead.anchorRange != currentAnchor.selectionRange
                ) {
                    return "anchor_range_mismatch"
                }
            }

            is ScopedRead.Unreadable -> {
                // Only session/editVersion/policyRev apply when draft was unreadable.
            }
        }
        return null
    }

    fun applyReplace(): RewriteApplyOutcome {
        val output = uiState.restoredOutput
        if (output.isEmpty()) return RewriteApplyOutcome.Rejected("empty_output")

        val staleReason = validateAnchor()
        if (staleReason != null) {
            return blockForStaleAnchor(staleReason)
        }

        val currentAnchor = anchor!!
        val snap = dispatcher.snapshot(originatingTarget)
        val fullScope = currentAnchor.readScope as? ScopedRead.FullText
        val isFullDraftReplace = !currentAnchor.isSelection && fullScope != null
        val insertedAt = when {
            currentAnchor.isSelection && currentAnchor.selectionRange != null -> currentAnchor.selectionRange.start
            isFullDraftReplace -> 0
            else -> resolveCaretOffset(snap.selection, fallbackWhenNull = 0)
        }

        dispatcher.onExternalOrManualEdit(originatingTarget, "rewrite_replace")
        val outcome = if (isFullDraftReplace && fullScope!!.text.isNotEmpty()) {
            if (dispatcher is EditorGuard) {
                dispatcher.replaceFullText(originatingTarget, output)
            } else {
                val selected = selectRangeHandler(originatingTarget, 0, fullScope.text.length)
                if (!selected) {
                    return RewriteApplyOutcome.Rejected("select_range_failed")
                }
                dispatcher.commitText(originatingTarget, output, 1)
            }
        } else {
            dispatcher.commitText(originatingTarget, output, 1)
        }
        if (outcome.result != WriteResult.COMMITTED) {
            return RewriteApplyOutcome.Rejected("commit_failed:${outcome.result}")
        }
        updateState { it.copy(stalePrompt = null) }
        subPanelHost.closeToActiveKeyboard()
        subPanelHost.showToast(if (currentAnchor.isSelection) "已安全替换所选片段" else "已安全替换全文")
        return RewriteApplyOutcome.Applied(mode = "replace", insertedAt = insertedAt, text = output)
    }

    fun applyAppend(): RewriteApplyOutcome {
        val output = uiState.restoredOutput
        if (output.isEmpty()) return RewriteApplyOutcome.Rejected("empty_output")

        val staleReason = validateAnchor()
        if (staleReason != null) {
            return blockForStaleAnchor(staleReason)
        }

        val currentAnchor = anchor!!
        val insertedAt = when (val scope = currentAnchor.readScope) {
            is ScopedRead.FullText -> if (currentAnchor.isSelection && currentAnchor.selectionRange != null) {
                currentAnchor.selectionRange.end.coerceAtMost(scope.text.length)
            } else {
                scope.text.length
            }

            is ScopedRead.PartialSnippet -> scope.anchorRange.end
            is ScopedRead.Unreadable -> resolveCaretOffset(dispatcher.snapshot(originatingTarget).selection, fallbackWhenNull = 0)
        }

        dispatcher.onExternalOrManualEdit(originatingTarget, "rewrite_append")
        if (currentAnchor.isSelection || currentAnchor.readScope is ScopedRead.FullText) {
            if (dispatcher is EditorGuard) {
                dispatcher.setSelection(originatingTarget, insertedAt, insertedAt)
            } else {
                selectRangeHandler(originatingTarget, insertedAt, insertedAt)
            }
        }
        val outcome = dispatcher.commitText(originatingTarget, output, 1)
        if (outcome.result != WriteResult.COMMITTED) {
            return RewriteApplyOutcome.Rejected("commit_failed:${outcome.result}")
        }
        updateState { it.copy(stalePrompt = null) }
        subPanelHost.closeToActiveKeyboard()
        subPanelHost.showToast(if (currentAnchor.isSelection) "已保留原选区并在末尾追加" else "已在草稿末尾追加")
        return RewriteApplyOutcome.Applied(mode = "append", insertedAt = insertedAt, text = output)
    }

    /**
     * Explicit user action when anchor is stale: inserts at exact current cursor offset,
     * strictly preserving `selectionStart == 0` (never erroneously jumping to end!).
     */
    fun confirmInsertAtCurrentCursor(explicitCaretOffset: Int? = null): RewriteApplyOutcome {
        val output = uiState.restoredOutput
        if (output.isEmpty()) return RewriteApplyOutcome.Rejected("empty_output")

        val snap = dispatcher.snapshot(originatingTarget)
        val caretPos = when {
            explicitCaretOffset != null -> explicitCaretOffset.coerceAtLeast(0)
            snap.selection != null -> minOf(snap.selection.start, snap.selection.end).coerceAtLeast(0)
            else -> uiState.stalePrompt?.currentCaretOffset ?: 0
        }

        dispatcher.onExternalOrManualEdit(originatingTarget, "rewrite_insert_at_cursor")
        val outcome = dispatcher.commitText(originatingTarget, output, 1)
        if (outcome.result != WriteResult.COMMITTED) {
            return RewriteApplyOutcome.Rejected("commit_failed:${outcome.result}")
        }
        updateState { it.copy(stalePrompt = null) }
        subPanelHost.closeToActiveKeyboard()
        subPanelHost.showToast("已安全插入到当前光标位置（偏移 $caretPos）")
        return RewriteApplyOutcome.Applied(
            mode = "insert_at_current_cursor",
            insertedAt = caretPos,
            text = output,
        )
    }

    fun confirmCopyResult(): String {
        val output = uiState.restoredOutput
        if (output.isEmpty()) return ""
        systemClipboard.setText(output)
        val policy = dispatcher.currentPolicy()
        if (policy.allowClipHistoryWrite) {
            clipboardStore.recordCopy(output, isSensitive = uiState.redactions.isNotEmpty(), policy = policy)
        }
        updateState { it.copy(stalePrompt = null) }
        subPanelHost.showToast("已复制改写结果")
        return output
    }

    fun dismissStalePrompt() {
        updateState { it.copy(stalePrompt = null) }
    }

    private fun blockForStaleAnchor(reason: String): RewriteApplyOutcome.StaleAnchorBlocked {
        val snap = dispatcher.snapshot(originatingTarget)
        // CRITICAL FIX: selectionStart == 0 is valid! Never use (pos || text.length)!
        val curCaret = resolveCaretOffset(snap.selection, fallbackWhenNull = 0)
        val blocked = RewriteApplyOutcome.StaleAnchorBlocked(
            reason = reason,
            currentCaretOffset = curCaret,
            availableActions = listOf(
                StaleAnchorAction.INSERT_AT_CURRENT_CURSOR,
                StaleAnchorAction.COPY_RESULT,
                StaleAnchorAction.CANCEL,
            ),
        )
        updateState { it.copy(stalePrompt = blocked) }
        return blocked
    }

    private fun runRewrite(
        rawText: String,
        style: RewriteStyle,
        styleId: String = style.id,
        styleLabel: String = style.label,
        availableStyles: List<com.typeneo.settings.RewriteStyleItem> = currentEnabledStyles(),
    ) {
        if (activeTxnId >= 0) {
            aiClient.cancelRequest(activeTxnId)
        }
        val currentAnchor = anchor ?: return
        val sanitized = sanitizer.sanitize(rawText, optionalRulesProvider())
        val txnId = txnIdGenerator()
        activeTxnId = txnId

        updateState {
            it.copy(
                style = style,
                activeStyleId = styleId,
                activeStyleLabel = styleLabel,
                availableStyles = availableStyles,
                isSelection = currentAnchor.isSelection,
                isStreaming = true,
                rawText = rawText,
                sanitizedPreview = sanitized.sanitizedText,
                redactions = sanitized.redactions,
                disclaimer = sanitized.disclaimer,
                cloudSanitizedOutput = "",
                restoredOutput = "",
                showSanitizedPreview = false,
                showDiff = false,
                stalePrompt = null,
                errorMessage = null,
            )
        }

        val txn = AiActionTxn(
            aiTxnId = txnId,
            target = currentAnchor.target,
            sessionId = currentAnchor.sessionId,
            conversationId = null,
            editVersion = currentAnchor.editVersion,
            policyRev = currentAnchor.policyRev,
            readScope = currentAnchor.readScope,
            sanitizedRequest = sanitized,
        )

        val redactions = sanitized.redactions
        val expectedSessionId = currentAnchor.sessionId
        val sb = StringBuilder()

        aiClient.streamRewrite(
            txn = txn,
            styleId = styleId,
            onDelta = { id, chunk ->
                if (!isCallbackCurrent(id, expectedSessionId)) return@streamRewrite
                sb.append(chunk)
                val cloud = sb.toString()
                updateState {
                    it.copy(
                        isStreaming = true,
                        cloudSanitizedOutput = cloud,
                        restoredOutput = sanitizer.restore(cloud, redactions),
                    )
                }
            },
            onComplete = { id, fullSanitized ->
                if (!isCallbackCurrent(id, expectedSessionId)) return@streamRewrite
                val finalSanitized = if (fullSanitized.isNotEmpty()) fullSanitized else sb.toString()
                updateState {
                    it.copy(
                        isStreaming = false,
                        cloudSanitizedOutput = finalSanitized,
                        restoredOutput = sanitizer.restore(finalSanitized, redactions),
                    )
                }
            },
            onError = { id, errorKind: ProbeErrorKind, msg ->
                if (!isCallbackCurrent(id, expectedSessionId)) return@streamRewrite
                updateState {
                    it.copy(
                        isStreaming = false,
                        errorMessage = "$errorKind: $msg",
                    )
                }
            },
        )
    }

    private fun isCallbackCurrent(txnId: Long, expectedSessionId: Long): Boolean {
        if (txnId != activeTxnId) return false
        return dispatcher.snapshot(originatingTarget).sessionId == expectedSessionId
    }

    private fun updateState(transform: (RewriteUiState) -> RewriteUiState) {
        val next = transform(uiState)
        uiState = next
        onStateChanged(next)
    }

    companion object {
        private val defaultTxnSeq = AtomicLong(1000L)

        /**
         * Resolves caret offset strictly preserving `0` (never treats `0` as falsy/end-of-text).
         */
        fun resolveCaretOffset(selection: Utf16Range?, fallbackWhenNull: Int): Int {
            if (selection == null) return fallbackWhenNull.coerceAtLeast(0)
            return minOf(selection.start, selection.end).coerceAtLeast(0)
        }
    }
}

/**
 * Programmatic Android View for the minimalist Rewrite panel.
 */
class RewritePanelView(
    context: Context,
    private val controller: RewritePanelController,
    private var tokens: ThemeTokens,
    private val onOpenByokSettings: (() -> Unit)? = null,
    private val onReadClipboardText: (() -> String?)? = null,
    private val onOpenStyleSettings: (() -> Unit)? = null,
) : LinearLayout(context) {

    private var managingStylesInline: Boolean = false
    private val pillsRow = LinearLayout(context).apply { orientation = HORIZONTAL }
    private val pillScroll: HorizontalScrollView
    private val cardView: LinearLayout
    private val outputText = TextView(context)
    private val actionCtaBtn = Button(context).apply { visibility = View.GONE }
    private val disclaimerText = TextView(context)
    private val privacyPill = Button(context)
    private val staleBar = LinearLayout(context).apply { orientation = VERTICAL; visibility = View.GONE }
    private val staleMsg = TextView(context)
    private val secondaryBtns = mutableListOf<Button>()
    private val primaryStaleBtns = mutableListOf<Button>()
    private val replaceBtn = Button(context)

    init {
        val d = resources.displayMetrics.density
        orientation = VERTICAL
        background = PanelTheme.panelBackground(tokens)
        val pad = PanelTheme.dp(6, d)
        setPadding(pad, pad, pad, PanelTheme.dp(4, d))

        pillScroll = HorizontalScrollView(context).apply {
            isHorizontalScrollBarEnabled = false
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(6, d)
            }
            addView(pillsRow)
        }
        addView(pillScroll)

        cardView = LinearLayout(context).apply {
            orientation = VERTICAL
            background = PanelTheme.roundedBg(
                PanelTheme.surface(tokens),
                14f,
                d,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.5f,
            )
            setPadding(PanelTheme.dp(12, d), PanelTheme.dp(10, d), PanelTheme.dp(12, d), PanelTheme.dp(8, d))
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f).apply {
                bottomMargin = PanelTheme.dp(6, d)
            }
        }
        val outScroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f)
            addView(LinearLayout(context).apply {
                orientation = VERTICAL
                addView(outputText.apply {
                    textSize = 13.5f
                    setLineSpacing(0f, 1.38f)
                    setTextColor(PanelTheme.text(tokens))
                })
                addView(actionCtaBtn.apply {
                    PanelTheme.applyFlatStyle(this)
                    textSize = 12f
                    setTextColor(PanelTheme.onAccent(tokens))
                    background = PanelTheme.pressableRoundedBg(PanelTheme.accent(tokens), 999f, d)
                    setPadding(PanelTheme.dp(14, d), PanelTheme.dp(6, d), PanelTheme.dp(14, d), PanelTheme.dp(6, d))
                    layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(32, d)).apply {
                        topMargin = PanelTheme.dp(8, d)
                    }
                })
            })
        }
        cardView.addView(outScroll)

        val cardFooter = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                topMargin = PanelTheme.dp(4, d)
            }
        }
        disclaimerText.apply {
            textSize = 10.5f
            setTextColor(PanelTheme.sub(tokens))
            layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f)
        }
        privacyPill.apply {
            PanelTheme.applyFlatStyle(this)
            textSize = 11f
            setTextColor(if (tokens.isDark) 0xFF34D399.toInt() else 0xFF059669.toInt())
            background = PanelTheme.pressableRoundedBg(0x2410B981, 999f, d)
            setPadding(PanelTheme.dp(9, d), PanelTheme.dp(3, d), PanelTheme.dp(9, d), PanelTheme.dp(3, d))
            setOnClickListener {
                controller.toggleSanitizedPreview()
                render()
            }
        }
        cardFooter.addView(disclaimerText)
        cardFooter.addView(privacyPill)
        cardView.addView(cardFooter)
        addView(cardView)

        // Explicit stale-anchor confirmation bar (never auto-replaces or auto-appends!)
        staleBar.apply {
            background = PanelTheme.roundedBg(0x29F59E0B, 10f, d)
            setPadding(PanelTheme.dp(10, d), PanelTheme.dp(6, d), PanelTheme.dp(10, d), PanelTheme.dp(6, d))
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(6, d)
            }
        }
        staleBar.addView(staleMsg.apply {
            textSize = 11.5f
            setTextColor(PanelTheme.text(tokens))
        })
        val staleActions = LinearLayout(context).apply {
            orientation = HORIZONTAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, PanelTheme.dp(34, d)).apply {
                topMargin = PanelTheme.dp(6, d)
            }
        }
        staleActions.addView(makeBtn("取消", false, d) {
            controller.dismissStalePrompt()
            render()
        }.also { secondaryBtns.add(it) })
        staleActions.addView(makeBtn("复制", false, d) {
            controller.confirmCopyResult()
            render()
        }.also { secondaryBtns.add(it) })
        staleActions.addView(makeBtn("插入到当前光标", true, d) {
            controller.confirmInsertAtCurrentCursor()
            render()
        }.also { primaryStaleBtns.add(it) })
        staleBar.addView(staleActions)
        addView(staleBar)

        val footer = LinearLayout(context).apply {
            orientation = HORIZONTAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, PanelTheme.dp(36, d))
        }
        footer.addView(makeBtn("换一版", false, d) {
            controller.retry()
            render()
        }.also { secondaryBtns.add(it) })
        footer.addView(makeBtn("对比", false, d) {
            controller.toggleDiff()
            render()
        }.also { secondaryBtns.add(it) })
        footer.addView(makeBtn("追加", false, d) {
            controller.applyAppend()
            render()
        }.also { secondaryBtns.add(it) })
        replaceBtn.apply {
            PanelTheme.applyFlatStyle(this)
            text = "替换全文"
            textSize = 12f
            maxLines = 1
            setTextColor(PanelTheme.onAccent(tokens))
            background = PanelTheme.pressableRoundedBg(PanelTheme.accent(tokens), 10f, d)
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1.45f)
            setOnClickListener {
                controller.applyReplace()
                render()
            }
        }
        footer.addView(replaceBtn)
        addView(footer)

        render()
    }

    fun updateTokens(newTokens: ThemeTokens) {
        tokens = newTokens
        val d = resources.displayMetrics.density
        background = PanelTheme.panelBackground(tokens)
        cardView.background = PanelTheme.roundedBg(
            PanelTheme.surface(tokens),
            14f,
            d,
            strokeColor = PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
        )
        outputText.setTextColor(PanelTheme.text(tokens))
        disclaimerText.setTextColor(PanelTheme.sub(tokens))
        privacyPill.setTextColor(if (tokens.isDark) 0xFF34D399.toInt() else 0xFF059669.toInt())
        privacyPill.background = PanelTheme.pressableRoundedBg(0x2410B981, 999f, d)
        staleMsg.setTextColor(PanelTheme.text(tokens))
        actionCtaBtn.apply {
            setTextColor(PanelTheme.onAccent(tokens))
            background = PanelTheme.pressableRoundedBg(PanelTheme.accent(tokens), 999f, d)
        }
        replaceBtn.apply {
            setTextColor(PanelTheme.onAccent(tokens))
            background = PanelTheme.pressableRoundedBg(PanelTheme.accent(tokens), 10f, d)
        }
        secondaryBtns.forEach { btn ->
            btn.setTextColor(PanelTheme.text(tokens))
            btn.background = PanelTheme.pressableRoundedBg(
                PanelTheme.surface(tokens),
                10f,
                d,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.5f,
            )
        }
        primaryStaleBtns.forEach { btn ->
            btn.setTextColor(PanelTheme.onAccent(tokens))
            btn.background = PanelTheme.pressableRoundedBg(PanelTheme.accent(tokens), 10f, d)
        }
        render()
    }

    fun render(state: RewriteUiState = controller.uiState) {
        val d = resources.displayMetrics.density
        pillsRow.removeAllViews()
        if (managingStylesInline) {
            pillsRow.addView(PanelTheme.flatButton(
                context = context,
                label = "‹ 返回",
                textColor = PanelTheme.text(tokens),
                bgColor = PanelTheme.surface(tokens),
                radiusDp = 999f,
                density = d,
                textSizeSp = 11.5f,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.5f,
                padHDp = 10,
                padVDp = 2,
            ) {
                managingStylesInline = false
                render()
            }.apply {
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(30, d)).apply {
                    marginEnd = PanelTheme.dp(6, d)
                }
            })
            controller.allConfiguredStyles().forEachIndexed { idx, item ->
                val enabled = item.enabled
                pillsRow.addView(PanelTheme.flatButton(
                    context = context,
                    label = if (enabled) "✓ ${item.label}" else item.label,
                    textColor = if (enabled) PanelTheme.onAccent(tokens) else PanelTheme.sub(tokens),
                    bgColor = if (enabled) PanelTheme.accent(tokens) else PanelTheme.surface(tokens),
                    radiusDp = 999f,
                    density = d,
                    textSizeSp = 11.5f,
                    strokeColor = if (enabled) null else PanelTheme.border(tokens),
                    strokeWidthDp = 0.5f,
                    padHDp = 10,
                    padVDp = 2,
                ) {
                    controller.toggleStyleEnabledInline(item.id, !enabled)
                    render()
                }.apply {
                    layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(30, d)).apply {
                        marginEnd = PanelTheme.dp(if (idx > 0) 4 else 6, d)
                    }
                })
                if (idx > 0) {
                    pillsRow.addView(PanelTheme.flatButton(
                        context = context,
                        label = "置顶",
                        textColor = PanelTheme.accent(tokens),
                        bgColor = PanelTheme.accentSoft(tokens),
                        radiusDp = 999f,
                        density = d,
                        textSizeSp = 11f,
                        padHDp = 8,
                        padVDp = 2,
                    ) {
                        if (controller.moveStyleToTopInline(item.id)) {
                            render()
                            pillScroll.post { pillScroll.smoothScrollTo(0, 0) }
                        }
                    }.apply {
                        contentDescription = "置顶${item.label}"
                        layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(30, d)).apply {
                            marginEnd = PanelTheme.dp(8, d)
                        }
                    })
                }
            }
            if (onOpenStyleSettings != null) {
                pillsRow.addView(PanelTheme.flatButton(
                    context = context,
                    label = "+ 排序/新增 ›",
                    textColor = PanelTheme.accent(tokens),
                    bgColor = PanelTheme.accentSoft(tokens),
                    radiusDp = 999f,
                    density = d,
                    textSizeSp = 11.5f,
                    padHDp = 11,
                    padVDp = 2,
                ) {
                    managingStylesInline = false
                    onOpenStyleSettings.invoke()
                }.apply {
                    layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(30, d)).apply {
                        marginEnd = PanelTheme.dp(4, d)
                    }
                })
            }
        } else {
            val styles = state.availableStyles.ifEmpty {
                RewriteStyle.entries.map {
                    com.typeneo.settings.RewriteStyleItem(it.id, it.label, it.label, true, true)
                }
            }
            styles.forEach { st ->
                val active = st.id == state.activeStyleId
                pillsRow.addView(PanelTheme.flatButton(
                    context = context,
                    label = st.label,
                    textColor = if (active) PanelTheme.onAccent(tokens) else PanelTheme.sub(tokens),
                    bgColor = if (active) PanelTheme.accent(tokens) else PanelTheme.surface(tokens),
                    radiusDp = 999f,
                    density = d,
                    textSizeSp = 12f,
                    strokeColor = if (active) null else PanelTheme.border(tokens),
                    strokeWidthDp = 0.5f,
                    padHDp = 11,
                    padVDp = 2,
                ) {
                    controller.selectStyleById(st.id)
                    render()
                }.apply {
                    layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(30, d)).apply {
                        marginEnd = PanelTheme.dp(6, d)
                    }
                })
            }
            pillsRow.addView(PanelTheme.flatButton(
                context = context,
                label = "管理",
                textColor = PanelTheme.sub(tokens),
                bgColor = PanelTheme.surface(tokens),
                radiusDp = 999f,
                density = d,
                textSizeSp = 11.5f,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.5f,
                padHDp = 10,
                padVDp = 2,
            ) {
                managingStylesInline = true
                render()
            }.apply {
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(30, d)).apply {
                    marginEnd = PanelTheme.dp(4, d)
                }
            })
        }

        val err = state.errorMessage
        val isUnconfigured = err != null && err.contains("UNCONFIGURED", ignoreCase = true)
        when {
            err != null -> {
                outputText.typeface = Typeface.DEFAULT
                outputText.text = if (isUnconfigured) {
                    "尚未配置 AI 推理模型，请前往 AI 模型配置后重试。"
                } else {
                    err
                }
                if (isUnconfigured && onOpenByokSettings != null) {
                    actionCtaBtn.visibility = View.VISIBLE
                    actionCtaBtn.text = "前往 AI 模型配置 ›"
                    actionCtaBtn.setOnClickListener { onOpenByokSettings.invoke() }
                } else {
                    actionCtaBtn.visibility = View.GONE
                }
            }

            state.rawText.isBlank() && !state.isStreaming && state.restoredOutput.isEmpty() -> {
                outputText.typeface = Typeface.DEFAULT
                outputText.text = "当前输入框为空，请先输入/选中文本，或点击下方导入剪贴板文本"
                if (onReadClipboardText != null) {
                    actionCtaBtn.visibility = View.VISIBLE
                    actionCtaBtn.text = "改写剪贴板文本"
                    actionCtaBtn.setOnClickListener {
                        val clip = onReadClipboardText.invoke().orEmpty()
                        controller.rewriteExternalText(clip)
                        render()
                    }
                } else {
                    actionCtaBtn.visibility = View.GONE
                }
            }

            state.showSanitizedPreview -> {
                actionCtaBtn.visibility = View.GONE
                outputText.typeface = Typeface.MONOSPACE
                outputText.text = "【脱敏请求预览】\n${state.sanitizedPreview}"
            }

            state.showDiff -> {
                actionCtaBtn.visibility = View.GONE
                outputText.typeface = Typeface.DEFAULT
                outputText.text = "原文：${state.rawText}\n\n改写：${state.restoredOutput}"
            }

            else -> {
                actionCtaBtn.visibility = View.GONE
                outputText.typeface = Typeface.DEFAULT
                outputText.text = state.restoredOutput.ifEmpty { if (state.isStreaming) "正在改写..." else "" }
            }
        }

        disclaimerText.text = state.disclaimer
        if (state.redactions.isNotEmpty()) {
            privacyPill.visibility = View.VISIBLE
            privacyPill.text = if (state.showSanitizedPreview) {
                "查看还原结果"
            } else {
                "已脱敏 ${state.redactions.size} 项"
            }
        } else {
            privacyPill.visibility = View.GONE
        }

        val stale = state.stalePrompt
        if (stale != null) {
            staleBar.visibility = View.VISIBLE
            staleMsg.text = "原文锚点已变更（${stale.reason}），已阻止自动覆盖。当前光标偏移：${stale.currentCaretOffset}"
        } else {
            staleBar.visibility = View.GONE
        }

        replaceBtn.text = if (state.isSelection) "替换所选片段" else "替换全文"
    }

    private fun makeBtn(label: String, primary: Boolean, d: Float, onClick: () -> Unit): Button =
        PanelTheme.flatButton(
            context = context,
            label = label,
            textColor = if (primary) PanelTheme.onAccent(tokens) else PanelTheme.text(tokens),
            bgColor = if (primary) PanelTheme.accent(tokens) else PanelTheme.surface(tokens),
            radiusDp = 10f,
            density = d,
            textSizeSp = 12f,
            strokeColor = if (primary) null else PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
            onClick = onClick,
        ).apply {
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f).apply {
                marginEnd = PanelTheme.dp(6, d)
            }
        }
}
