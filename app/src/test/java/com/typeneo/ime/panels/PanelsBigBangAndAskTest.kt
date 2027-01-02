package com.typeneo.ime.panels

import android.view.WindowManager
import com.typeneo.ai.ContextProvider
import com.typeneo.ai.PrivacySanitizer
import com.typeneo.contracts.AiActionTxn
import com.typeneo.contracts.AiTextClientPort
import com.typeneo.contracts.ClipboardBucket
import com.typeneo.contracts.DefaultKeyboardKind
import com.typeneo.contracts.EditorSnapshot
import com.typeneo.contracts.GraphemeCount
import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.PermissionProxyPort
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.RangeConfidence
import com.typeneo.contracts.ReadResult
import com.typeneo.contracts.RuntimePermissionKind
import com.typeneo.contracts.ScopedRead
import com.typeneo.contracts.SubPanelHost
import com.typeneo.contracts.SubPanelId
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.contracts.Utf16Range
import com.typeneo.contracts.WriteOutcome
import com.typeneo.contracts.WriteResult
import com.typeneo.di.InMemoryPrefStore
import com.typeneo.ime.capsule.CapsuleSyncState
import com.typeneo.ime.capsule.FloatCapsuleController
import com.typeneo.ime.capsule.FloatOverlayHostPort
import com.typeneo.ime.guard.EditorGuard
import com.typeneo.ime.host.TypeNeoImeServiceDelegate
import com.typeneo.storage.InMemoryClipboardStore
import com.typeneo.storage.InMemoryPhraseStore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PanelsBigBangAndAskTest {

    // ==================== Fakes ====================

    private class FakeSystemClipboard : SystemClipboardPort {
        var value: String? = null
        override fun setText(text: String) {
            this.value = text
        }

        override fun getText(): String? = value
    }

    private class FakeSubPanelHost : SubPanelHost {
        val openedPanels = mutableListOf<Pair<SubPanelId, Boolean>>()
        val toasts = mutableListOf<String>()
        var closedCount = 0
        var askExpanded = false
        var askDocked = false

        override fun openPanel(panelId: SubPanelId, preserveTarget: Boolean) {
            openedPanels.add(panelId to preserveTarget)
        }

        override fun closeToActiveKeyboard() {
            closedCount++
        }

        override fun setAskPanelExpanded(expanded: Boolean) {
            askExpanded = expanded
        }

        override fun setAskKeyboardDocked(docked: Boolean) {
            askDocked = docked
        }

        override fun showToast(message: String) {
            toasts.add(message)
        }
    }

    private class FakeDispatcher(
        var policy: InputCapabilityPolicy = defaultPolicy(),
        var activeTarget: InputTarget = InputTarget.HOST_EDITOR,
        var hostText: String = "",
        var hostSelection: Utf16Range = Utf16Range(0, 0),
        var hostSessionId: Long = 1L,
        var hostEditVersion: Long = 1L,
        var askSessionId: Long = 10L,
        var askEditVersion: Long = 1L,
        val askBuffer: InMemoryAskBuffer = InMemoryAskBuffer(),
        var hostDraftSnippetMode: Boolean = false,
        var hostSnippetAnchor: Utf16Range = Utf16Range(0, 0),
        var hostContextHashOverride: Long? = null,
    ) : InputActionDispatcher {
        val hostCommits = mutableListOf<String>()
        val askCommits = mutableListOf<String>()
        val crossTargetCommits = mutableListOf<Pair<Long, String>>()
        val manualEdits = mutableListOf<Pair<InputTarget, String>>()
        val cursorMoves = mutableListOf<Triple<InputTarget, Int, Boolean>>()
        var getDraftCalls = 0
        var getSelectedTextCalls = 0

        override fun currentTarget(): InputTarget = activeTarget

        override fun currentPolicy(): InputCapabilityPolicy = policy

        override fun snapshot(target: InputTarget): EditorSnapshot {
            return if (target == InputTarget.ASK_PANEL) {
                EditorSnapshot(
                    target = InputTarget.ASK_PANEL,
                    sessionId = askSessionId,
                    editVersion = askEditVersion,
                    policyRev = policy.policyRev,
                    editorInfo = null,
                    selection = askBuffer.currentSelection(),
                    fullDraftHash = EditorGuard.fnv1a64(askBuffer.currentText()),
                    contextWindowHash = null,
                )
            } else {
                EditorSnapshot(
                    target = InputTarget.HOST_EDITOR,
                    sessionId = hostSessionId,
                    editVersion = hostEditVersion,
                    policyRev = policy.policyRev,
                    editorInfo = null,
                    selection = hostSelection,
                    fullDraftHash = if (hostDraftSnippetMode) null else EditorGuard.fnv1a64(hostText),
                    contextWindowHash = hostContextHashOverride,
                )
            }
        }

        override fun onExternalOrManualEdit(target: InputTarget, reason: String) {
            manualEdits.add(target to reason)
        }

        override fun commitText(target: InputTarget, text: String, newCursorPosition: Int): WriteOutcome {
            if (target == InputTarget.ASK_PANEL) {
                askCommits.add(text)
                askBuffer.commitText(text)
                askEditVersion++
                return WriteOutcome(WriteResult.COMMITTED, askBuffer.currentSelection(), RangeConfidence.VERIFIED, 1L)
            }
            hostCommits.add(text)
            val s = minOf(hostSelection.start, hostSelection.end).coerceIn(0, hostText.length)
            val e = maxOf(hostSelection.start, hostSelection.end).coerceIn(s, hostText.length)
            hostText = hostText.substring(0, s) + text + hostText.substring(e)
            val next = s + text.length
            hostSelection = Utf16Range(next, next)
            hostEditVersion++
            return WriteOutcome(WriteResult.COMMITTED, Utf16Range(s, next), RangeConfidence.OPTIMISTIC, 1L)
        }

        override fun setComposingText(target: InputTarget, text: String): WriteOutcome {
            if (target == InputTarget.ASK_PANEL) askBuffer.setComposing(text)
            return WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.OPTIMISTIC, 1L)
        }

        override fun finishComposingText(target: InputTarget): WriteOutcome {
            if (target == InputTarget.ASK_PANEL) askBuffer.finishComposing()
            return WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.OPTIMISTIC, 1L)
        }

        override fun deleteGraphemesBefore(target: InputTarget, count: GraphemeCount): WriteOutcome {
            if (target == InputTarget.ASK_PANEL) {
                askBuffer.deleteGraphemesBefore(count)
                askEditVersion++
            } else {
                hostEditVersion++
            }
            return WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.OPTIMISTIC, 1L)
        }

        override fun moveCursorByGraphemes(target: InputTarget, delta: Int, extendSelection: Boolean): Boolean {
            cursorMoves.add(Triple(target, delta, extendSelection))
            if (target == InputTarget.ASK_PANEL) {
                askBuffer.moveCursorByGraphemes(delta, extendSelection)
            }
            return true
        }

        override fun getTextBeforeCursor(target: InputTarget, maxChars: Int): ReadResult {
            if (!policy.allowContextRead) return ReadResult.ForbiddenByPolicy
            val txt = if (target == InputTarget.ASK_PANEL) askBuffer.currentText() else hostText
            return ReadResult.Ok(txt.takeLast(maxChars))
        }

        override fun getSelectedText(target: InputTarget): ReadResult {
            getSelectedTextCalls++
            if (target == InputTarget.HOST_EDITOR && !policy.allowContextRead) {
                return ReadResult.ForbiddenByPolicy
            }
            val txt = if (target == InputTarget.ASK_PANEL) askBuffer.currentText() else hostText
            val sel = if (target == InputTarget.ASK_PANEL) askBuffer.currentSelection() else hostSelection
            val s = minOf(sel.start, sel.end).coerceIn(0, txt.length)
            val e = maxOf(sel.start, sel.end).coerceIn(s, txt.length)
            return ReadResult.Ok(txt.substring(s, e))
        }

        override fun getDraftWithScope(target: InputTarget): ScopedRead {
            getDraftCalls++
            if (target == InputTarget.HOST_EDITOR && !policy.allowContextRead) {
                return ScopedRead.Unreadable("forbidden_by_policy")
            }
            if (target == InputTarget.HOST_EDITOR && hostDraftSnippetMode) {
                val s = hostSnippetAnchor.start.coerceIn(0, hostText.length)
                val e = hostSnippetAnchor.end.coerceIn(s, hostText.length)
                val hash = hostContextHashOverride ?: EditorGuard.fnv1a64(hostText)
                return ScopedRead.PartialSnippet(hostText.substring(s, e), Utf16Range(s, e), hash)
            }
            val txt = if (target == InputTarget.ASK_PANEL) askBuffer.currentText() else hostText
            return ScopedRead.FullText(txt, EditorGuard.fnv1a64(txt))
        }

        override fun getCursorCapsMode(target: InputTarget): Int = 0

        override fun performEditorAction(target: InputTarget, imeAction: Int): Boolean =
            target == InputTarget.HOST_EDITOR

        override fun commitCrossTargetToHost(expectedHostSessionId: Long, text: String): WriteOutcome {
            crossTargetCommits.add(expectedHostSessionId to text)
            if (expectedHostSessionId != hostSessionId) {
                return WriteOutcome(WriteResult.CANCELLED, null, RangeConfidence.UNKNOWN, 1L)
            }
            return commitText(InputTarget.HOST_EDITOR, text, 1)
        }
    }

    private class ScriptedAiClient : AiTextClientPort {
        data class PendingCall(
            val txn: AiActionTxn,
            val historyPairs: List<Pair<String, String>>,
            val onDelta: (Long, String) -> Unit,
            val onComplete: (Long, String) -> Unit,
            val onError: (Long, ProbeErrorKind, String) -> Unit,
            val styleId: String? = null,
        )

        val rewriteCalls = mutableListOf<PendingCall>()
        val askCalls = mutableListOf<PendingCall>()
        val cancelledIds = mutableListOf<Long>()

        override fun streamRewrite(
            txn: AiActionTxn,
            styleId: String,
            onDelta: (Long, String) -> Unit,
            onComplete: (Long, String) -> Unit,
            onError: (Long, ProbeErrorKind, String) -> Unit,
        ) {
            rewriteCalls.add(PendingCall(txn, emptyList(), onDelta, onComplete, onError, styleId = styleId))
        }

        override fun streamAsk(
            txn: AiActionTxn,
            historyPairs: List<Pair<String, String>>,
            onDelta: (Long, String) -> Unit,
            onComplete: (Long, String) -> Unit,
            onError: (Long, ProbeErrorKind, String) -> Unit,
        ) {
            askCalls.add(PendingCall(txn, historyPairs, onDelta, onComplete, onError))
        }

        override fun cancelRequest(aiTxnId: Long) {
            cancelledIds.add(aiTxnId)
        }
    }

    private class FakeFrameScheduler : FrameLoopScheduler {
        var scheduledCount = 0
        var cancelledCount = 0
        var isPending = false

        override fun scheduleNext(callback: () -> Unit) {
            scheduledCount++
            isPending = true
        }

        override fun cancel() {
            cancelledCount++
            isPending = false
        }
    }

    // ==================== G-2 & Dual-Target AskAI Tests ====================

    @Test
    fun g2_askPanelExpandedSubPanelsAndCollapseResumeNeverWriteToHost() {
        val dispatcher = FakeDispatcher(hostText = "宿主已有草稿", hostSelection = Utf16Range(6, 6))
        val ai = ScriptedAiClient()
        val sanitizer = PrivacySanitizer()
        val host = FakeSubPanelHost()
        val clipStore = InMemoryClipboardStore()
        val sysClip = FakeSystemClipboard()
        val recomputeEvents = mutableListOf<Pair<InputTarget, Long>>()

        val ask = AskAiPanelController(
            dispatcher = dispatcher,
            askBuffer = dispatcher.askBuffer,
            aiClient = ai,
            contextProvider = ContextProvider(dispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = sysClip,
            clipboardStore = clipStore,
            subPanelHost = host,
            onBatchRecomputeRequested = { t, convId -> recomputeEvents.add(t to convId) },
            onTargetChanged = { dispatcher.activeTarget = it },
        )

        assertEquals(WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE, AskAiPanelController.REQUIRED_WINDOW_FLAGS)
        assertTrue(ask.open())
        ask.setExpanded(true)
        ask.setKeyboardDocked(true)
        assertEquals(InputTarget.ASK_PANEL, dispatcher.activeTarget)

        // Open 123 Numpad, Symbols, Emoji inheriting ASK_PANEL target
        val numpad = Numpad123Controller(dispatcher.activeTarget, dispatcher, host)
        val symbols = SymbolsPanelController(dispatcher.activeTarget, dispatcher, host)
        val emoji = EmojiPanelController(dispatcher.activeTarget, dispatcher, host)
        numpad.pressKey("42")
        symbols.pressSymbol("？")
        emoji.pressEmoji("✨")

        assertTrue(dispatcher.hostCommits.isEmpty())
        assertEquals("42？✨", dispatcher.askBuffer.currentText())

        // Complete first AI turn
        ai.askCalls.last().onComplete(ai.askCalls.last().txn.aiTxnId, "AI回答内容")
        assertEquals(1, ask.uiState.turns.size)

        // Collapse & resume preserves history and fires batch recompute without writing host
        val recomputeBeforeCollapse = recomputeEvents.size
        ask.collapse()
        assertFalse(ask.uiState.isOpen)
        assertEquals(InputTarget.HOST_EDITOR, dispatcher.activeTarget)
        assertTrue(dispatcher.hostCommits.isEmpty())
        assertEquals(1, ask.uiState.turns.size)

        assertTrue(ask.open())
        assertTrue(recomputeEvents.size > recomputeBeforeCollapse)
        assertTrue(dispatcher.hostCommits.isEmpty())
        assertEquals("宿主已有草稿", dispatcher.hostText)

        // Explicit cross-target commit writes to host ONCE
        val out = ask.commitTurnToHost(0)
        assertEquals(WriteResult.COMMITTED, out?.result)
        assertEquals(listOf(1L to "AI回答内容"), dispatcher.crossTargetCommits)
    }

    @Test
    fun askPanelEmailBoxOpensEmptyPromptAndOptInAttachesHostText() {
        val dispatcher = FakeDispatcher(
            policy = defaultPolicy(askDefaultEmptyPrompt = true),
            hostText = "alice@example.com",
            hostSelection = Utf16Range(17, 17),
        )
        val ai = ScriptedAiClient()
        val sanitizer = PrivacySanitizer()
        val ask = AskAiPanelController(
            dispatcher = dispatcher,
            askBuffer = dispatcher.askBuffer,
            aiClient = ai,
            contextProvider = ContextProvider(dispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = FakeSystemClipboard(),
            clipboardStore = InMemoryClipboardStore(),
            subPanelHost = FakeSubPanelHost(),
        )

        assertTrue(ask.open())
        assertTrue(ask.uiState.isEmailOrUriEmptyDefault)
        assertTrue(ask.uiState.turns.isEmpty())
        assertTrue(ai.askCalls.isEmpty())
        assertEquals(0, dispatcher.getDraftCalls)

        // Explicit opt-in attaches host text
        assertTrue(ask.attachHostTextAndSend())
        assertEquals(1, ai.askCalls.size)
        assertEquals(1, dispatcher.getDraftCalls)
    }

    @Test
    fun symbolsAndEmojiCatalogsAreExpandedAndAskAiAutoAnswersChangedHostText() {
        val totalSymbols = SymbolsPanelController.CATEGORIES.values.sumOf { it.size }
        assertTrue("Symbols catalog should hold >= 250 items, got $totalSymbols", totalSymbols >= 250)
        assertEquals(10, SymbolsPanelController.CATEGORIES.size)
        assertEquals("最近", SymbolsPanelController.CATEGORIES.keys.first())

        val totalEmojis = EmojiPanelController.CATEGORIES.values.sumOf { it.size }
        assertTrue("Emoji catalog should hold >= 900 items, got $totalEmojis", totalEmojis >= 900)
        assertEquals(10, EmojiPanelController.CATEGORIES.size)
        val bodyGestures = EmojiPanelController.CATEGORIES["手势身体"].orEmpty()
        assertTrue("Expected ear emoji", bodyGestures.contains("👂"))
        assertTrue("Expected eyes emoji", bodyGestures.contains("👀") && bodyGestures.contains("👁️"))
        assertTrue("Expected nose/mouth emojis", bodyGestures.contains("👃") && bodyGestures.contains("👄"))
        assertTrue("Expected kaomoji category", EmojiPanelController.CATEGORIES["颜文字"].orEmpty().isNotEmpty())

        // Emoji horizontal swipe gesture math + category boundary stepping
        assertEquals(85f, EmojiSwipeMath.computeDragTranslation(100f, canMoveInDirection = true), 0.01f)
        assertEquals(22f, EmojiSwipeMath.computeDragTranslation(100f, canMoveInDirection = false), 0.01f)
        assertEquals(1f, EmojiSwipeMath.computeDragAlpha(120f, 1000f, canMoveInDirection = false), 0.001f)
        assertEquals(1, EmojiSwipeMath.resolveSwipeStep(dxPx = -200f, velocityXPxPerSec = 0f, deckWidthPx = 1000f, density = 3f))
        assertEquals(-1, EmojiSwipeMath.resolveSwipeStep(dxPx = 200f, velocityXPxPerSec = 0f, deckWidthPx = 1000f, density = 3f))
        assertEquals(1, EmojiSwipeMath.resolveSwipeStep(dxPx = -45f, velocityXPxPerSec = -2000f, deckWidthPx = 1000f, density = 3f))
        assertEquals(0, EmojiSwipeMath.resolveSwipeStep(dxPx = -40f, velocityXPxPerSec = -100f, deckWidthPx = 1000f, density = 3f))

        val sharedRecentEmojiStore = com.typeneo.settings.RecentSymbolStore(
            maxCount = 36,
            prefKey = com.typeneo.settings.RecentSymbolStore.KEY_RECENT_EMOJIS,
        )
        val emojiCtrl = EmojiPanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = FakeDispatcher(policy = defaultPolicy()),
            subPanelHost = FakeSubPanelHost(),
            recentEmojiStore = sharedRecentEmojiStore,
        )
        assertNull(emojiCtrl.stepCategory(-1))
        assertEquals("笑脸", emojiCtrl.stepCategory(1))
        assertEquals("手势身体", emojiCtrl.stepCategory(1))
        emojiCtrl.pressEmoji("👂")
        assertEquals("笑脸", emojiCtrl.stepCategory(-1))

        // Reopening Emoji panel preserves recently used emojis at the front of "最近"
        val reopenedEmojiCtrl = EmojiPanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = FakeDispatcher(policy = defaultPolicy()),
            subPanelHost = FakeSubPanelHost(),
            recentEmojiStore = sharedRecentEmojiStore,
        )
        assertEquals("最近", reopenedEmojiCtrl.activeCategory)
        assertEquals("👂", reopenedEmojiCtrl.itemsInActiveCategory().first())

        val dispatcher = FakeDispatcher(
            policy = defaultPolicy(askDefaultEmptyPrompt = false),
            hostText = "第一段待提问文本",
            hostSelection = Utf16Range(8, 8),
        )
        val ai = ScriptedAiClient()
        val sanitizer = PrivacySanitizer()
        val ask = AskAiPanelController(
            dispatcher = dispatcher,
            askBuffer = dispatcher.askBuffer,
            aiClient = ai,
            contextProvider = ContextProvider(dispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = FakeSystemClipboard(),
            clipboardStore = InMemoryClipboardStore(),
            subPanelHost = FakeSubPanelHost(),
        )
        // First open auto-submits host text
        assertTrue(ask.open())
        assertEquals(1, ai.askCalls.size)
        assertEquals("第一段待提问文本", ask.uiState.turns[0].question)
        ai.askCalls[0].onComplete(ai.askCalls[0].txn.aiTxnId, "回答1")
        ask.collapse()

        // Reopen with UNCHANGED host text does NOT duplicate-send
        assertTrue(ask.open())
        assertEquals(1, ai.askCalls.size)
        ask.collapse()

        // Reopen with CHANGED host text immediately auto-submits the new text!
        dispatcher.hostText = "第二段新问题"
        assertTrue(ask.open())
        assertEquals(2, ai.askCalls.size)
        assertEquals("第二段新问题", ask.uiState.turns[1].question)
    }

    @Test
    fun askPanelIncognitoEnforcesSingleTurnZeroHistoryAndNewChatInvalidatesStaleStream() {
        val dispatcher = FakeDispatcher(
            policy = defaultPolicy(askSingleTurnOnly = true, askDefaultEmptyPrompt = true),
        )
        val ai = ScriptedAiClient()
        val sanitizer = PrivacySanitizer()
        val ask = AskAiPanelController(
            dispatcher = dispatcher,
            askBuffer = dispatcher.askBuffer,
            aiClient = ai,
            contextProvider = ContextProvider(dispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = FakeSystemClipboard(),
            clipboardStore = InMemoryClipboardStore(),
            subPanelHost = FakeSubPanelHost(),
        )

        assertTrue(ask.open())
        assertTrue(ask.sendPrompt("第一问"))
        val call1 = ai.askCalls[0]
        call1.onComplete(call1.txn.aiTxnId, "第一答")
        assertEquals(1, ask.uiState.turns.size)

        // Second turn in incognito clears previous turn and sends empty historyPairs
        assertTrue(ask.sendPrompt("第二问"))
        val call2 = ai.askCalls[1]
        assertTrue(call2.historyPairs.isEmpty())
        assertEquals(1, ask.uiState.turns.size)
        assertEquals("第二问", ask.uiState.turns[0].question)

        // Start New Chat mints fresh conversationId and drops stale callbacks from call2
        val oldConvId = ask.uiState.conversationId
        ask.startNewChat()
        assertTrue(ask.uiState.conversationId > oldConvId)
        assertTrue(ai.cancelledIds.contains(call2.txn.aiTxnId))

        call2.onDelta(call2.txn.aiTxnId, "STALE_DELTA")
        call2.onComplete(call2.txn.aiTxnId, "STALE_FULL")
        assertTrue(ask.uiState.turns.isEmpty())

        // Collapse clears incognito history
        ask.sendPrompt("第三问")
        ask.collapse()
        assertTrue(ask.uiState.turns.isEmpty())
    }

    @Test
    fun askPanelSetExpandedFalseWhileDockedUpdatesStateBeforeNotifyingHost() {
        val dispatcher = FakeDispatcher(policy = defaultPolicy(askDefaultEmptyPrompt = true))
        val ai = ScriptedAiClient()
        val sanitizer = PrivacySanitizer()
        val observed = mutableListOf<String>()
        lateinit var ask: AskAiPanelController
        val host = object : SubPanelHost {
            override fun openPanel(panelId: SubPanelId, preserveTarget: Boolean) {}
            override fun closeToActiveKeyboard() {}
            override fun setAskPanelExpanded(expanded: Boolean) {
                observed.add("expanded($expanded):stateExpanded=${ask.uiState.isExpanded},stateDocked=${ask.uiState.isKeyboardDocked}")
            }
            override fun setAskKeyboardDocked(docked: Boolean) {
                observed.add("docked($docked):stateExpanded=${ask.uiState.isExpanded},stateDocked=${ask.uiState.isKeyboardDocked}")
            }
            override fun showToast(message: String) {}
        }
        ask = AskAiPanelController(
            dispatcher = dispatcher,
            askBuffer = dispatcher.askBuffer,
            aiClient = ai,
            contextProvider = ContextProvider(dispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = FakeSystemClipboard(),
            clipboardStore = InMemoryClipboardStore(),
            subPanelHost = host,
            onTargetChanged = { dispatcher.activeTarget = it },
        )

        assertTrue(ask.open())
        ask.setKeyboardDocked(true)
        assertTrue(ask.uiState.isExpanded)
        assertTrue(ask.uiState.isKeyboardDocked)
        observed.clear()

        // Mirrors TypeNeoImeServiceDelegate reading askController.uiState.isExpanded inside setAskKeyboardDocked(false)
        ask.setExpanded(false)

        assertFalse(ask.uiState.isExpanded)
        assertFalse(ask.uiState.isKeyboardDocked)
        assertEquals(InputTarget.HOST_EDITOR, dispatcher.activeTarget)
        assertEquals(
            listOf(
                "docked(false):stateExpanded=false,stateDocked=false",
                "expanded(false):stateExpanded=false,stateDocked=false",
            ),
            observed,
        )

        // Undocking while expanded must preserve isExpanded = true before notifying host
        ask.setKeyboardDocked(true)
        observed.clear()
        ask.setKeyboardDocked(false)
        assertTrue(ask.uiState.isExpanded)
        assertFalse(ask.uiState.isKeyboardDocked)
        assertEquals(
            listOf("docked(false):stateExpanded=true,stateDocked=false"),
            observed,
        )
    }

    @Test
    fun inMemoryAskBufferSupportsComposingGraphemeDeleteAndCursorMove() {
        val buf = InMemoryAskBuffer()
        buf.commitText("Hi👨‍👩‍👧‍👦!")
        assertEquals(Utf16Range(buf.currentText().length, buf.currentText().length), buf.currentSelection())

        // Delete '!'
        buf.deleteGraphemesBefore(GraphemeCount(1))
        assertEquals("Hi👨‍👩‍👧‍👦", buf.currentText())

        // Delete entire ZWJ family emoji as ONE grapheme cluster
        buf.deleteGraphemesBefore(GraphemeCount(1))
        assertEquals("Hi", buf.currentText())

        // Composing lifecycle
        buf.setComposing("ni")
        assertNotNull(buf.composingRange())
        buf.setComposing("nihk")
        assertEquals("Hinihk", buf.currentText())
        buf.commitText("你好")
        assertNull(buf.composingRange())
        assertEquals("Hi你好", buf.currentText())

        // Cursor move + extend selection
        val moved = buf.moveCursorByGraphemes(-2, extendSelection = false)
        assertEquals(Utf16Range(2, 2), moved)
        val extended = buf.moveCursorByGraphemes(1, extendSelection = true)
        assertEquals(Utf16Range(2, 3), extended)
    }

    // ==================== BigBang Tests ====================

    @Test
    fun bigBangPreservesExactNewlinesSpacesAndUtf16OffsetsInBothModes() {
        val sample = "第一行  a\r\n第二行\n  末尾\t! 👨‍👩‍👧‍👦"

        for (mode in BigBangMode.entries) {
            val tokens = BigBangTokenizer.tokenize(sample, mode)
            assertEquals("Round-trip fidelity failed for $mode", sample, tokens.joinToString("") { it.raw })
            for (tok in tokens) {
                assertEquals(tok.raw, sample.substring(tok.startUtf16, tok.endUtf16))
            }

            val ctrl = BigBangSelectionController(InputTarget.HOST_EDITOR, sample, mode)
            ctrl.selectAll()
            assertEquals(sample, ctrl.selectedText())
        }

        // Reading-order contiguous drag selection (backward & forward)
        val lineText = "A  B\nC D"
        val ctrl = BigBangSelectionController(InputTarget.HOST_EDITOR, lineText, BigBangMode.CHAR)
        ctrl.onPointerDown(5) // 'C'
        ctrl.onPointerMove(1) // first space after 'A'
        ctrl.onPointerUp()
        // Indices 1..5 => "  B\nC"
        assertEquals("  B\nC", ctrl.selectedText())
    }

    @Test
    fun bigBangEdgeDwellAutoScrollStartsAfterDwellAndStopsImmediatelyOnLeaveOrCancel() {
        val scheduler = FakeFrameScheduler()
        var totalScroll = 0f
        var resamples = 0
        val scroller = EdgeDwellAutoScroller(
            edgeZonePx = 24f,
            stepPxPerTick = 7f,
            dwellThresholdMs = 100L,
            scheduler = scheduler,
            onScrollDelta = { totalScroll += it },
            onResamplePointer = { resamples++ },
        )

        scroller.onPointerDown()
        // Pointer enters bottom edge at t=0
        scroller.onPointerMove(y = 195f, containerTop = 0f, containerBottom = 200f, nowMs = 0L)
        assertTrue(scheduler.isPending)
        // Before dwell threshold: no scroll yet
        scroller.onFrameTick(nowMs = 50L)
        assertEquals(0f, totalScroll, 0.001f)
        assertFalse(scroller.isScrolling)

        // Past dwell threshold: continuous scrolling begins
        scroller.onFrameTick(nowMs = 120L)
        assertTrue(scroller.isScrolling)
        assertEquals(1, scroller.activeDirection)
        assertEquals(7f, totalScroll, 0.001f)
        assertEquals(1, resamples)

        // Leaving edge zone stops immediately
        scroller.onPointerMove(y = 100f, containerTop = 0f, containerBottom = 200f, nowMs = 140L)
        assertFalse(scroller.isScrolling)
        assertFalse(scheduler.isPending)

        // Top edge scroll & ACTION_CANCEL stops immediately
        scroller.onPointerMove(y = 5f, containerTop = 0f, containerBottom = 200f, nowMs = 200L)
        scroller.onFrameTick(nowMs = 310L)
        assertEquals(-1, scroller.activeDirection)
        assertEquals(0f, totalScroll, 0.001f) // +7 + (-7)

        scroller.onPointerCancel()
        assertFalse(scroller.isScrolling)
        assertFalse(scheduler.isPending)
        val scrollAfterCancel = totalScroll
        scroller.onFrameTick(nowMs = 400L)
        assertEquals(scrollAfterCancel, totalScroll, 0.001f)
    }

    // ==================== Rewrite Anchor & Caret=0 Tests ====================

    @Test
    fun rewriteStaleAnchorBlocksAutoReplaceAndPreservesSelectionStartZero() {
        val dispatcher = FakeDispatcher(
            hostText = "联系我 13800138000",
            hostSelection = Utf16Range(0, 0),
        )
        val ai = ScriptedAiClient()
        val sanitizer = PrivacySanitizer()
        val sysClip = FakeSystemClipboard()
        val clipStore = InMemoryClipboardStore()
        val host = FakeSubPanelHost()

        val rewrite = RewritePanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = dispatcher,
            aiClient = ai,
            contextProvider = ContextProvider(dispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = sysClip,
            clipboardStore = clipStore,
            subPanelHost = host,
        )

        assertTrue(rewrite.open())
        // Sanitized preview hides phone number and includes disclaimer
        assertTrue(rewrite.uiState.sanitizedPreview.contains("[PHONE_1]"))
        assertFalse(rewrite.uiState.sanitizedPreview.contains("13800138000"))
        assertTrue(rewrite.uiState.disclaimer.isNotBlank())

        // Complete streaming rewrite
        val call = ai.rewriteCalls.single()
        call.onComplete(call.txn.aiTxnId, "请致电 [PHONE_1]")
        assertEquals("请致电 13800138000", rewrite.uiState.restoredOutput)

        // Host draft changes while caret is explicitly at offset 0!
        dispatcher.hostText = "新草稿内容"
        dispatcher.hostSelection = Utf16Range(0, 0)
        dispatcher.hostEditVersion++

        val replaceResult = rewrite.applyReplace()
        assertTrue(replaceResult is RewriteApplyOutcome.StaleAnchorBlocked)
        val blocked = replaceResult as RewriteApplyOutcome.StaleAnchorBlocked
        assertEquals(0, blocked.currentCaretOffset)
        assertTrue(blocked.availableActions.contains(StaleAnchorAction.INSERT_AT_CURRENT_CURSOR))
        assertTrue(blocked.availableActions.contains(StaleAnchorAction.COPY_RESULT))
        assertTrue("Stale anchor MUST NOT auto-write host!", dispatcher.hostCommits.isEmpty())

        // Append is also blocked
        val appendResult = rewrite.applyAppend()
        assertTrue(appendResult is RewriteApplyOutcome.StaleAnchorBlocked)
        assertTrue(dispatcher.hostCommits.isEmpty())

        // Explicit user insert at current cursor inserts at offset 0 (NOT at end!)
        val applied = rewrite.confirmInsertAtCurrentCursor()
        assertTrue(applied is RewriteApplyOutcome.Applied)
        assertEquals(0, (applied as RewriteApplyOutcome.Applied).insertedAt)
        assertEquals("请致电 13800138000新草稿内容", dispatcher.hostText)
    }

    @Test
    fun rewriteValidatesPolicyRevAndContextWindowHash() {
        val dispatcher = FakeDispatcher(
            hostText = "hello world snippet",
            hostDraftSnippetMode = true,
            hostSnippetAnchor = Utf16Range(6, 11),
            hostContextHashOverride = 12345L,
        )
        val ai = ScriptedAiClient()
        val sanitizer = PrivacySanitizer()
        val rewrite = RewritePanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = dispatcher,
            aiClient = ai,
            contextProvider = ContextProvider(dispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = FakeSystemClipboard(),
            clipboardStore = InMemoryClipboardStore(),
            subPanelHost = FakeSubPanelHost(),
        )

        assertTrue(rewrite.open())
        assertNull(rewrite.validateAnchor())

        // Context window hash change invalidates anchor
        dispatcher.hostContextHashOverride = 99999L
        assertEquals("context_window_hash_mismatch", rewrite.validateAnchor())

        // Policy revision bump invalidates anchor
        dispatcher.hostContextHashOverride = 12345L
        dispatcher.policy = dispatcher.policy.copy(policyRev = dispatcher.policy.policyRev + 1)
        assertEquals("policy_rev_changed", rewrite.validateAnchor())
    }

    // ==================== Password Cursor & Clipboard Tests ====================

    @Test
    fun passwordCursorCopyNeverWritesClipboardHistoryAndShowsHonestLabels() {
        val clipStore = InMemoryClipboardStore()
        val sysClip = FakeSystemClipboard()
        val host = FakeSubPanelHost()

        // Case 1: Strict password policy (allowContextRead=false, allowClipHistoryWrite=false)
        val pwdPolicy = defaultPolicy(
            isPasswordOrPin = true,
            allowContextRead = false,
            allowClipAutoPresent = false,
            allowClipHistoryWrite = false,
            allowRewrite = false,
            allowAskAi = false,
            allowVoice = false,
        )
        val dispatcher = FakeDispatcher(policy = pwdPolicy, hostText = "s3cr3t!", hostSelection = Utf16Range(0, 7))
        val cursor = CursorPanelController(InputTarget.HOST_EDITOR, dispatcher, clipStore, sysClip, host)

        val states = cursor.buttonStates().associateBy { it.action }
        assertEquals("文首", states.getValue(CursorEditAction.HOME).label)
        assertEquals("文末", states.getValue(CursorEditAction.END).label)
        assertFalse(states.getValue(CursorEditAction.COPY).visible)
        assertFalse(states.getValue(CursorEditAction.COPY).enabled)
        assertFalse(states.getValue(CursorEditAction.CUT).visible)
        assertFalse(states.getValue(CursorEditAction.CUT).enabled)
        assertEquals("系统粘贴", states.getValue(CursorEditAction.PASTE).label)

        val blocked = cursor.perform(CursorEditAction.COPY)
        assertTrue(blocked is CursorActionResult.BlockedByPolicy)
        assertNull(sysClip.value)
        assertTrue(clipStore.listByBucket(ClipboardBucket.RECENT).isEmpty())

        // Case 2: Password local-clipboard policy (isPasswordOrPin=true, allowContextRead=false, allowClipAutoPresent=true, allowClipHistoryWrite=true)
        val pwdLocalClipPolicy = defaultPolicy(
            isPasswordOrPin = true,
            allowContextRead = false,
            allowClipAutoPresent = true,
            allowClipHistoryWrite = true,
            allowRewrite = false,
            allowAskAi = false,
            allowVoice = false,
        )
        val normalPolicy = defaultPolicy()
        clipStore.recordCopy("local-secret-42", isSensitive = true, policy = pwdLocalClipPolicy)
        val pwdDispatcher = FakeDispatcher(
            policy = pwdLocalClipPolicy,
            hostText = "s3cr3t!",
            hostSelection = Utf16Range(0, 7),
        )
        var pwdSelectAllCalls = 0
        var pwdCopyCalls = 0
        var pwdCutCalls = 0
        val pwdCursor = CursorPanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = pwdDispatcher,
            clipboardStore = clipStore,
            systemClipboard = sysClip,
            subPanelHost = host,
            selectAllHandler = {
                pwdSelectAllCalls++
                true
            },
            copyActionHandler = {
                pwdCopyCalls++
                true
            },
            cutActionHandler = {
                pwdCutCalls++
                true
            },
        )
        val pwdStates = pwdCursor.buttonStates().associateBy { it.action }
        assertTrue(pwdStates.getValue(CursorEditAction.SELECT_ALL).visible)
        assertTrue(pwdStates.getValue(CursorEditAction.SELECT_ALL).enabled)
        assertTrue(pwdStates.getValue(CursorEditAction.COPY).visible)
        assertTrue(pwdStates.getValue(CursorEditAction.COPY).enabled)
        assertTrue(pwdStates.getValue(CursorEditAction.CUT).visible)
        assertTrue(pwdStates.getValue(CursorEditAction.CUT).enabled)
        assertEquals("粘贴", pwdStates.getValue(CursorEditAction.PASTE).label)

        val pwdSelectAllRes = pwdCursor.perform(CursorEditAction.SELECT_ALL)
        assertTrue(pwdSelectAllRes is CursorActionResult.Success)
        assertEquals(1, pwdSelectAllCalls)

        val pwdCopyRes = pwdCursor.perform(CursorEditAction.COPY)
        assertTrue(pwdCopyRes is CursorActionResult.Success)
        assertEquals(1, pwdCopyCalls)
        assertTrue(host.toasts.contains("已复制到剪贴板（仅本地）"))

        val pwdCutRes = pwdCursor.perform(CursorEditAction.CUT)
        assertTrue(pwdCutRes is CursorActionResult.Success)
        assertEquals(1, pwdCutCalls)
        assertTrue(host.toasts.contains("已剪切到剪贴板（仅本地）"))
        assertEquals(0, pwdDispatcher.getSelectedTextCalls)

        val pwdPasteRes = pwdCursor.perform(CursorEditAction.PASTE)
        assertTrue(pwdPasteRes is CursorActionResult.Success)
        assertEquals(listOf("local-secret-42"), pwdDispatcher.hostCommits)

        val pwdClipPanel = ClipboardPanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = pwdDispatcher,
            clipboardStore = clipStore,
            subPanelHost = host,
            onLaunchBigBang = { _, _ -> },
        )
        assertEquals(listOf("local-secret-42"), pwdClipPanel.listActiveRecords().map { it.text })

        // When copy/cut context menu handler returns false, report NoSelectionOrEmpty
        val failingPwdCursor = CursorPanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = pwdDispatcher,
            clipboardStore = clipStore,
            systemClipboard = sysClip,
            subPanelHost = host,
        )
        assertTrue(failingPwdCursor.perform(CursorEditAction.COPY) is CursorActionResult.NoSelectionOrEmpty)
        assertTrue(failingPwdCursor.perform(CursorEditAction.CUT) is CursorActionResult.NoSelectionOrEmpty)

        // Case 3: Even if allowContextRead=true while allowClipHistoryWrite=false (incognito), copy/cut MUST NOT write history!
        val incognitoClipStore = InMemoryClipboardStore()
        val incognitoDispatcher = FakeDispatcher(
            policy = defaultPolicy(
                allowContextRead = true,
                allowClipAutoPresent = false,
                allowClipHistoryWrite = false,
            ),
            hostText = "s3cr3t!",
            hostSelection = Utf16Range(0, 7),
        )
        val incognitoCursor = CursorPanelController(
            InputTarget.HOST_EDITOR,
            incognitoDispatcher,
            incognitoClipStore,
            sysClip,
            host,
        )
        val copyRes = incognitoCursor.perform(CursorEditAction.COPY)
        assertTrue(copyRes is CursorActionResult.Success)
        assertEquals("s3cr3t!", sysClip.value)
        assertTrue(incognitoClipStore.listByBucket(ClipboardBucket.RECENT).isEmpty())

        // Clipboard panel returns empty when allowClipAutoPresent == false
        var launchedTarget: InputTarget? = null
        val clipPanel = ClipboardPanelController(
            originatingTarget = InputTarget.ASK_PANEL,
            dispatcher = incognitoDispatcher,
            clipboardStore = incognitoClipStore,
            subPanelHost = host,
            onLaunchBigBang = { _, t -> launchedTarget = t },
        )
        assertTrue(clipPanel.listActiveRecords().isEmpty())

        // Normal policy: 3-bucket operations + BigBang preserves ASK_PANEL target
        incognitoClipStore.recordCopy("第一行\n第二行", isSensitive = false, policy = normalPolicy)
        incognitoDispatcher.policy = normalPolicy
        val record = clipPanel.listActiveRecords().single()
        clipPanel.moveToBucket(record.id, ClipboardBucket.FREQUENT)
        clipPanel.selectBucket(ClipboardBucket.FREQUENT)
        assertEquals(1, clipPanel.listActiveRecords().size)
        clipPanel.launchBigBang(record)
        assertEquals(InputTarget.ASK_PANEL, launchedTarget)

        // Defense-in-depth: controller MUST block launchBigBang for sensitive records
        launchedTarget = null
        incognitoClipStore.recordCopy("pwd-sensitive", isSensitive = true, policy = pwdLocalClipPolicy)
        clipPanel.selectBucket(ClipboardBucket.RECENT)
        val sensitiveRec = clipPanel.listActiveRecords().single()
        assertTrue(sensitiveRec.isSensitive)
        clipPanel.launchBigBang(sensitiveRec)
        assertNull(launchedTarget)
        assertTrue(host.toasts.contains("敏感内容禁止发送至大爆炸"))
    }

    @Test
    fun resolveBigBangFallbackHardensAgainstAllSensitiveClipboardLeaks() {
        val normalPolicy = defaultPolicy()
        val pwdPolicy = defaultPolicy(
            isPasswordOrPin = true,
            allowContextRead = false,
            allowClipAutoPresent = true,
            allowClipHistoryWrite = true,
        )
        val sanitizer = PrivacySanitizer()
        val store = InMemoryClipboardStore()
        var clipValue: String? = null
        var clipSensitive = false
        val sysClip = object : SystemClipboardPort {
            override fun setText(text: String) {
                clipValue = text
            }
            override fun getText(): String? = clipValue
            override fun isCurrentClipSensitive(): Boolean = clipSensitive
        }

        // Non-sensitive normal clip passes through
        clipValue = "今天天气很好"
        clipSensitive = false
        assertEquals(
            "今天天气很好",
            TypeNeoImeServiceDelegate.resolveBigBangFallback(normalPolicy, sysClip, store, sanitizer, emptySet()),
        )

        // Populate store: older normal record + newer sensitive record
        store.recordCopy("普通最近记录", isSensitive = false, policy = normalPolicy)
        Thread.sleep(2)
        store.recordCopy("my-secret-pwd", isSensitive = true, policy = pwdPolicy)

        // 1. OS-flagged sensitive clip skipped -> returns first non-sensitive recent record
        clipValue = "my-secret-pwd"
        clipSensitive = true
        assertEquals(
            "普通最近记录",
            TypeNeoImeServiceDelegate.resolveBigBangFallback(normalPolicy, sysClip, store, sanitizer, emptySet()),
        )

        // 2. Unflagged clip matching a RECENT sensitive record skipped (pre-API-33 / missing EXTRA_IS_SENSITIVE)
        clipValue = "my-secret-pwd"
        clipSensitive = false
        assertEquals(
            "普通最近记录",
            TypeNeoImeServiceDelegate.resolveBigBangFallback(normalPolicy, sysClip, store, sanitizer, emptySet()),
        )

        // 3. Unflagged clip matching a PINNED sensitive record skipped
        val pwdRec = store.listByBucket(ClipboardBucket.RECENT).first { it.isSensitive }
        store.moveBucket(pwdRec.id, ClipboardBucket.PINNED)
        clipValue = "my-secret-pwd"
        clipSensitive = false
        assertEquals(
            "普通最近记录",
            TypeNeoImeServiceDelegate.resolveBigBangFallback(normalPolicy, sysClip, store, sanitizer, emptySet()),
        )

        // 4. Unflagged unsynced API key skipped via PrivacySanitizer
        clipValue = "sk-proj-1234567890abcdefghijklmnop"
        clipSensitive = false
        assertEquals(
            "普通最近记录",
            TypeNeoImeServiceDelegate.resolveBigBangFallback(normalPolicy, sysClip, store, sanitizer, emptySet()),
        )

        // 5. Password box skips unflagged unsynced system clip
        clipValue = "unsynced-password"
        clipSensitive = false
        assertEquals(
            "普通最近记录",
            TypeNeoImeServiceDelegate.resolveBigBangFallback(pwdPolicy, sysClip, store, sanitizer, emptySet()),
        )

        // 6. All sensitive + no non-sensitive recent record -> empty string
        val onlySensitiveStore = InMemoryClipboardStore()
        onlySensitiveStore.recordCopy("secret-only", isSensitive = true, policy = pwdPolicy)
        clipValue = "secret-only"
        clipSensitive = true
        assertEquals(
            "",
            TypeNeoImeServiceDelegate.resolveBigBangFallback(normalPolicy, sysClip, onlySensitiveStore, sanitizer, emptySet()),
        )
    }

    // ==================== QuickMenu & FloatCapsule Tests ====================

    @Test
    fun quickMenu12ItemsAndPhraseStoreAndFeedback() {
        val prefStore = InMemoryPrefStore()
        val phraseStore = InMemoryPhraseStore(listOf("收到，马上处理"))
        val dispatcher = FakeDispatcher(activeTarget = InputTarget.ASK_PANEL)
        val host = FakeSubPanelHost()
        var soundCalls = 0
        var hapticCalls = 0
        val feedback = KeyFeedbackController(
            prefStore = prefStore,
            driver = object : KeyFeedbackDriver {
                override fun playClickSound(kind: KeyFeedbackKind) {
                    soundCalls++
                }

                override fun performClickHaptic(kind: KeyFeedbackKind) {
                    hapticCalls++
                }
            },
        )
        val menu = QuickMenuController(
            originatingTarget = InputTarget.ASK_PANEL,
            prefStore = prefStore,
            phraseStore = phraseStore,
            dispatcher = dispatcher,
            subPanelHost = host,
            feedbackController = feedback,
        )

        assertEquals(12, menu.items().size)
        assertTrue(menu.items().any { it.id == QuickMenuItemId.SKINS && it.label == "皮肤外观" })
        menu.onTileClick(QuickMenuItemId.SKINS)
        assertEquals(SubPanelId.QUICK_SUB, host.openedPanels.last().first)
        assertEquals(1, soundCalls)
        assertEquals(1, hapticCalls)

        menu.updateSoundOn(false)
        menu.onTileClick(QuickMenuItemId.SIZE)
        assertEquals(1, soundCalls)
        assertEquals(2, hapticCalls)

        menu.addPhrase("稍后回复您")
        assertEquals(2, menu.listPhrases().size)
        menu.commitPhrase("稍后回复您")
        assertEquals("稍后回复您", dispatcher.askBuffer.currentText())
        assertTrue(dispatcher.hostCommits.isEmpty())
    }

    @Test
    fun floatCapsuleDefaultOffAndGatedByOverlayPermission() {
        val prefStore = InMemoryPrefStore(TypeNeoPrefs(floatCapsuleOn = false))
        var overlayGranted = false
        var grantOnRequest = false
        var requestedKind: RuntimePermissionKind? = null

        val permissionProxy = object : PermissionProxyPort {
            override fun isGranted(permission: RuntimePermissionKind): Boolean =
                permission == RuntimePermissionKind.SYSTEM_ALERT_WINDOW && overlayGranted

            override fun requestPermission(
                permission: RuntimePermissionKind,
                rationale: String,
                onResult: (Boolean) -> Unit,
            ) {
                requestedKind = permission
                overlayGranted = grantOnRequest
                onResult(grantOnRequest)
            }
        }

        val overlayHost = object : FloatOverlayHostPort {
            override var isShowing: Boolean = false
            var lastX: Int = 0
            var lastY: Int = 0

            override fun show(x: Int, y: Int, onClick: () -> Unit, onDragTo: (Int, Int) -> Unit) {
                isShowing = true
                lastX = x
                lastY = y
            }

            override fun updatePosition(x: Int, y: Int) {
                lastX = x
                lastY = y
            }

            override fun hide() {
                isShowing = false
            }
        }

        val capsule = FloatCapsuleController(prefStore, permissionProxy, overlayHost)
        assertEquals(CapsuleSyncState.HIDDEN_PREF_OFF, capsule.sync())
        assertFalse(overlayHost.isShowing)

        // Enabling without permission requests SYSTEM_ALERT_WINDOW; denial keeps it OFF
        var deniedCalled = false
        capsule.setEnabled(true, onDenied = { deniedCalled = true })
        assertEquals(RuntimePermissionKind.SYSTEM_ALERT_WINDOW, requestedKind)
        assertTrue(deniedCalled)
        assertFalse(prefStore.prefs.value.floatCapsuleOn)
        assertFalse(overlayHost.isShowing)

        // Pref turned on externally without permission still stays hidden
        prefStore.update { it.copy(floatCapsuleOn = true) }
        assertEquals(CapsuleSyncState.HIDDEN_PERMISSION_MISSING, capsule.sync())
        assertFalse(overlayHost.isShowing)

        // Grant permission and enable -> visible & draggable
        grantOnRequest = true
        capsule.setEnabled(true)
        assertEquals(CapsuleSyncState.VISIBLE, capsule.lastState)
        assertTrue(overlayHost.isShowing)

        capsule.onDragTo(120, 340)
        assertEquals(120, overlayHost.lastX)
        assertEquals(340, overlayHost.lastY)
    }

    // ==================== Wave Fix Regression Tests ====================

    @Test
    fun quickMenuRoutesAllSubPanelsAndByokCallback() {
        val prefStore = InMemoryPrefStore()
        val phraseStore = InMemoryPhraseStore()
        val dispatcher = FakeDispatcher()
        val host = FakeSubPanelHost()
        val openedSubs = mutableListOf<Pair<QuickMenuItemId, String>>()
        var byokOpened = false
        var settingsOpened = false
        var dictSettingsOpened = false
        var capsuleToggle: Boolean? = null
        var switchImeCalled = false

        val menu = QuickMenuController(
            originatingTarget = InputTarget.HOST_EDITOR,
            prefStore = prefStore,
            phraseStore = phraseStore,
            dispatcher = dispatcher,
            subPanelHost = host,
            feedbackController = KeyFeedbackController(
                prefStore = prefStore,
                driver = object : KeyFeedbackDriver {
                    override fun playClickSound(kind: KeyFeedbackKind) = Unit
                    override fun performClickHaptic(kind: KeyFeedbackKind) = Unit
                },
            ),
            callbacks = object : QuickMenuCallbacks {
                override fun onOpenSettings() {
                    settingsOpened = true
                }

                override fun onOpenDictSettings() {
                    dictSettingsOpened = true
                }

                override fun onOpenByokSettings() {
                    byokOpened = true
                }

                override fun onOpenQuickSub(itemId: QuickMenuItemId, label: String) {
                    openedSubs.add(itemId to label)
                }

                override fun onToggleFloatCapsule(desiredEnabled: Boolean) {
                    capsuleToggle = desiredEnabled
                }

                override fun onSwitchInputMethod() {
                    switchImeCalled = true
                }
            },
        )

        assertEquals(12, QuickMenuItemId.entries.size)
        assertEquals("音效字体", QuickMenuItemId.SOUND.label)
        assertEquals("词库管理", QuickMenuItemId.DICT.label)
        assertEquals("切换输入法", QuickMenuItemId.SWITCH_IME.label)
        val subItems = listOf(
            QuickMenuItemId.SIZE,
            QuickMenuItemId.SOUND,
            QuickMenuItemId.TOOLBAR,
            QuickMenuItemId.VOICE_CFG,
            QuickMenuItemId.MODE,
            QuickMenuItemId.PHRASES,
        )
        subItems.forEach { menu.onTileClick(it) }
        assertEquals(subItems.map { it to it.label }, openedSubs)
        assertEquals(subItems.size, host.openedPanels.count { it.first == SubPanelId.QUICK_SUB && it.second })

        menu.onTileClick(QuickMenuItemId.DICT)
        assertTrue(dictSettingsOpened)
        menu.onTileClick(QuickMenuItemId.BYOK)
        assertTrue(byokOpened)
        menu.onTileClick(QuickMenuItemId.SETTINGS)
        assertTrue(settingsOpened)
        menu.onTileClick(QuickMenuItemId.CAPSULE)
        assertEquals(true, capsuleToggle)
        menu.onTileClick(QuickMenuItemId.SWITCH_IME)
        assertTrue(switchImeCalled)
        assertEquals(subItems.size, host.openedPanels.count { it.first == SubPanelId.QUICK_SUB && it.second })

        // Verify continuous font scale update, bounds clamping (0.8..1.3), and non-finite fallback
        menu.updateKeyFontScale(1.15f)
        assertEquals(1.15f, prefStore.prefs.value.keyFontScale, 0.0001f)
        menu.updateKeyFontScale(0.50f)
        assertEquals(0.80f, prefStore.prefs.value.keyFontScale, 0.0001f)
        menu.updateKeyFontScale(2.00f)
        assertEquals(1.30f, prefStore.prefs.value.keyFontScale, 0.0001f)
        menu.updateKeyFontScale(Float.NaN)
        assertEquals(1.00f, prefStore.prefs.value.keyFontScale, 0.0001f)
        menu.updateKeyFontScale(Float.POSITIVE_INFINITY)
        assertEquals(1.00f, prefStore.prefs.value.keyFontScale, 0.0001f)

        // Verify slider reuse key ignores non-visual ThemeTokens changes (e.g. font scale drag)
        val lightKey = QuickSubPanelView.SliderThemeKey(
            isDark = false,
            bg = 0xFF111111.toInt(),
            surface = 0xFF222222.toInt(),
            border = 0xFF333333.toInt(),
            text = 0xFF444444.toInt(),
            accent = 0xFF555555.toInt(),
            accentSoft = 0xFF666666.toInt(),
        )
        assertTrue(QuickSubPanelView.shouldReuseSoundSliders(QuickMenuItemId.SOUND, lightKey, lightKey, hasAllSliders = true))
        assertFalse(QuickSubPanelView.shouldReuseSoundSliders(QuickMenuItemId.SOUND, lightKey, lightKey, hasAllSliders = false))
        assertFalse(QuickSubPanelView.shouldReuseSoundSliders(QuickMenuItemId.SOUND, null, lightKey, hasAllSliders = true))
        assertFalse(QuickSubPanelView.shouldReuseSoundSliders(QuickMenuItemId.SOUND, lightKey, lightKey.copy(accent = 0xFF777777.toInt()), hasAllSliders = true))
        assertFalse(QuickSubPanelView.shouldReuseSoundSliders(QuickMenuItemId.SOUND, lightKey, lightKey.copy(isDark = true), hasAllSliders = true))
        assertFalse(QuickSubPanelView.shouldReuseSoundSliders(QuickMenuItemId.SKINS, lightKey, lightKey, hasAllSliders = true))
    }

    @Test
    fun systemClipboardPortSupportsSensitiveFlagAndListenerDefaults() {
        val clip = object : SystemClipboardPort {
            var sensitive = true
            var content: String? = "s3cr3t"
            override fun setText(text: String) {
                content = text
            }

            override fun getText(): String? = content
            override fun isCurrentClipSensitive(): Boolean = sensitive
        }
        assertTrue(clip.isCurrentClipSensitive())
        clip.sensitive = false
        assertFalse(clip.isCurrentClipSensitive())
        // Default no-op listener methods work on plain fakes
        val plain = FakeSystemClipboard()
        assertFalse(plain.isCurrentClipSensitive())
        plain.addOnPrimaryClipChangedListener {}
        plain.removeOnPrimaryClipChangedListener {}
    }

    @Test
    fun askAiExpandedHostNeverRecursesAndEmitsLiveStateUpdates() {
        val dispatcher = FakeDispatcher(hostText = "问题上下文", hostSelection = Utf16Range(5, 5))
        val ai = ScriptedAiClient()
        val sanitizer = PrivacySanitizer()
        val states = mutableListOf<AskUiState>()
        lateinit var ask: AskAiPanelController

        // Host updates ONLY height/visibility and MUST NOT re-enter ask.setExpanded()
        val nonRecursiveHost = object : SubPanelHost {
            var expandCalls = 0
            var lastExpanded = false
            var lastDocked = false
            override fun openPanel(panelId: SubPanelId, preserveTarget: Boolean) = Unit
            override fun closeToActiveKeyboard() = Unit
            override fun setAskPanelExpanded(expanded: Boolean) {
                expandCalls++
                lastExpanded = expanded
            }

            override fun setAskKeyboardDocked(docked: Boolean) {
                lastDocked = docked
            }

            override fun showToast(message: String) = Unit
        }

        ask = AskAiPanelController(
            dispatcher = dispatcher,
            askBuffer = dispatcher.askBuffer,
            aiClient = ai,
            contextProvider = ContextProvider(dispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = FakeSystemClipboard(),
            clipboardStore = InMemoryClipboardStore(),
            subPanelHost = nonRecursiveHost,
            onStateChanged = { states.add(it) },
        )

        assertTrue(ask.open())
        ask.setExpanded(true)
        assertEquals(1, nonRecursiveHost.expandCalls)
        assertTrue(nonRecursiveHost.lastExpanded)
        assertTrue(ask.uiState.isExpanded)

        // Streaming deltas emit live updates through onStateChanged
        val call = ai.askCalls.single()
        call.onDelta(call.txn.aiTxnId, "第一段")
        call.onComplete(call.txn.aiTxnId, "第一段完整回答")
        assertTrue(states.any { it.turns.firstOrNull()?.answerRestored == "第一段" })
        assertTrue(states.any { it.turns.firstOrNull()?.answerRestored == "第一段完整回答" && !it.turns.first().isStreaming })

        // Collapsing while docked resets expanded & docked cleanly
        ask.setKeyboardDocked(true)
        assertTrue(nonRecursiveHost.lastDocked)
        ask.setExpanded(false)
        assertFalse(nonRecursiveHost.lastExpanded)
        assertFalse(nonRecursiveHost.lastDocked)
    }

    @Test
    fun rewriteSkipsEmptyPromptEmitsLiveUpdatesAndReplacesFullDraft() {
        val dispatcher = FakeDispatcher(hostText = "", hostSelection = Utf16Range(0, 0))
        val ai = ScriptedAiClient()
        val sanitizer = PrivacySanitizer()
        val states = mutableListOf<RewriteUiState>()

        val emptyRewrite = RewritePanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = dispatcher,
            aiClient = ai,
            contextProvider = ContextProvider(dispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = FakeSystemClipboard(),
            clipboardStore = InMemoryClipboardStore(),
            subPanelHost = FakeSubPanelHost(),
            onStateChanged = { states.add(it) },
        )
        assertTrue(emptyRewrite.open())
        assertTrue("Empty draft MUST NOT send AI request", ai.rewriteCalls.isEmpty())
        assertEquals("", emptyRewrite.uiState.rawText)

        // Now test full-draft replace (caret at end, no selection!)
        val draftDispatcher = FakeDispatcher(
            hostText = "原稿内容需要润色",
            hostSelection = Utf16Range(8, 8),
        )
        val draftStates = mutableListOf<RewriteUiState>()
        val rewrite = RewritePanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = draftDispatcher,
            aiClient = ai,
            contextProvider = ContextProvider(draftDispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = FakeSystemClipboard(),
            clipboardStore = InMemoryClipboardStore(),
            subPanelHost = FakeSubPanelHost(),
            selectRangeHandler = { target, start, end ->
                if (target == InputTarget.HOST_EDITOR) {
                    draftDispatcher.hostSelection = Utf16Range(start, end)
                    true
                } else {
                    false
                }
            },
            onStateChanged = { draftStates.add(it) },
        )

        assertTrue(rewrite.open())
        val call = ai.rewriteCalls.single()
        call.onDelta(call.txn.aiTxnId, "润色后")
        call.onComplete(call.txn.aiTxnId, "润色后的完整文案")
        assertTrue(draftStates.any { it.restoredOutput == "润色后" })
        assertTrue(draftStates.any { it.restoredOutput == "润色后的完整文案" && !it.isStreaming })

        val applied = rewrite.applyReplace()
        assertTrue(applied is RewriteApplyOutcome.Applied)
        assertEquals("润色后的完整文案", draftDispatcher.hostText)
        assertEquals(0, (applied as RewriteApplyOutcome.Applied).insertedAt)
    }

    @Test
    fun cursorPanelUsesVerticalHandlerAndFallsBackHonestly() {
        val dispatcher = FakeDispatcher(hostText = "line1\nline2", hostSelection = Utf16Range(5, 5))
        val host = FakeSubPanelHost()
        val verticalCalls = mutableListOf<Pair<Boolean, Boolean>>()

        val supported = CursorPanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = dispatcher,
            clipboardStore = InMemoryClipboardStore(),
            systemClipboard = FakeSystemClipboard(),
            subPanelHost = host,
            moveVerticalHandler = { _, down, extend ->
                verticalCalls.add(down to extend)
                true
            },
        )
        supported.perform(CursorEditAction.SELECT_TOGGLE)
        supported.perform(CursorEditAction.UP)
        supported.perform(CursorEditAction.DOWN)
        assertEquals(listOf(false to true, true to true), verticalCalls)
        assertTrue(host.toasts.isEmpty())

        val unsupportedHost = FakeSubPanelHost()
        val unsupported = CursorPanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = dispatcher,
            clipboardStore = InMemoryClipboardStore(),
            systemClipboard = FakeSystemClipboard(),
            subPanelHost = unsupportedHost,
        )
        unsupported.perform(CursorEditAction.UP)
        assertTrue(unsupportedHost.toasts.any { it.contains("文首") })

        // Verify fallback boundary move delta is bounded (never Int.MAX_VALUE / 2 ANR!)
        var maxObservedDelta = 0
        val recordingDispatcher = object : InputActionDispatcher by dispatcher {
            override fun moveCursorByGraphemes(target: InputTarget, delta: Int, extendSelection: Boolean): Boolean {
                maxObservedDelta = maxOf(maxObservedDelta, kotlin.math.abs(delta))
                return true
            }
        }
        val bounded = CursorPanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = recordingDispatcher,
            clipboardStore = InMemoryClipboardStore(),
            systemClipboard = FakeSystemClipboard(),
            subPanelHost = FakeSubPanelHost(),
        )
        bounded.perform(CursorEditAction.END)
        assertTrue("Expected bounded cursor delta <= 256, got $maxObservedDelta", maxObservedDelta in 1..256)
    }

    @Test
    fun askAiResumeDoesNotReAutoAttachAndStaleCallbacksNeverCrash() {
        val dispatcher = FakeDispatcher(hostText = "宿主文本", hostSelection = Utf16Range(4, 4))
        val ai = ScriptedAiClient()
        val sanitizer = PrivacySanitizer()
        val ask = AskAiPanelController(
            dispatcher = dispatcher,
            askBuffer = dispatcher.askBuffer,
            aiClient = ai,
            contextProvider = ContextProvider(dispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = FakeSystemClipboard(),
            clipboardStore = InMemoryClipboardStore(),
            subPanelHost = FakeSubPanelHost(),
        )

        assertTrue(ask.open())
        assertEquals(1, ai.askCalls.size)
        val firstCall = ai.askCalls.single()

        // Start new chat clears turns; late delta from previous stream MUST NOT crash or resurrect turn
        ask.startNewChat()
        firstCall.onDelta(firstCall.txn.aiTxnId, "stale")
        firstCall.onComplete(firstCall.txn.aiTxnId, "stale full")
        assertTrue(ask.uiState.turns.isEmpty())

        // Re-entering open() while already open (e.g. returning from Emoji sub-panel) MUST NOT auto-attach
        assertTrue(ask.open())
        assertEquals(1, ai.askCalls.size)
        assertTrue(ask.uiState.turns.isEmpty())
    }

    @Test
    fun rewriteApplyAppendMovesCaretToEndForFullDraft() {
        val dispatcher = FakeDispatcher(hostText = "开头内容", hostSelection = Utf16Range(0, 0))
        val ai = ScriptedAiClient()
        val sanitizer = PrivacySanitizer()
        var lastSelectedRange: Pair<Int, Int>? = null
        val rewrite = RewritePanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = dispatcher,
            aiClient = ai,
            contextProvider = ContextProvider(dispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = FakeSystemClipboard(),
            clipboardStore = InMemoryClipboardStore(),
            subPanelHost = FakeSubPanelHost(),
            selectRangeHandler = { _, start, end ->
                lastSelectedRange = start to end
                dispatcher.hostSelection = Utf16Range(start, end)
                true
            },
        )
        assertTrue(rewrite.open())
        val call = ai.rewriteCalls.single()
        call.onComplete(call.txn.aiTxnId, "追加尾巴")
        val applied = rewrite.applyAppend()
        assertTrue(applied is RewriteApplyOutcome.Applied)
        assertEquals(4 to 4, lastSelectedRange)
        assertEquals("开头内容追加尾巴", dispatcher.hostText)
    }

    private companion object {
        fun defaultPolicy(
            policyRev: Long = 1L,
            isPasswordOrPin: Boolean = false,
            allowContextRead: Boolean = true,
            allowRewrite: Boolean = true,
            allowAskAi: Boolean = true,
            allowVoice: Boolean = true,
            askDefaultEmptyPrompt: Boolean = false,
            askSingleTurnOnly: Boolean = false,
            allowClipAutoPresent: Boolean = true,
            allowClipHistoryWrite: Boolean = true,
        ) = InputCapabilityPolicy(
            policyRev = policyRev,
            isPasswordOrPin = isPasswordOrPin,
            isIncognito = askSingleTurnOnly,
            defaultKeyboard = DefaultKeyboardKind.RESTORE_LAST,
            allowAutoCaps = true,
            allowSuffixSuggest = true,
            allowContextRead = allowContextRead,
            readableSourceMask = 1,
            allowLearn = !isPasswordOrPin && !askSingleTurnOnly,
            allowPersonalRank = !isPasswordOrPin && !askSingleTurnOnly,
            allowTouchCalib = !isPasswordOrPin && !askSingleTurnOnly,
            allowEnWhitelist = true,
            allowVoice = allowVoice,
            allowRewrite = allowRewrite,
            allowAskAi = allowAskAi,
            askDefaultEmptyPrompt = askDefaultEmptyPrompt,
            askSingleTurnOnly = askSingleTurnOnly,
            allowClipAutoPresent = allowClipAutoPresent,
            allowClipHistoryWrite = allowClipHistoryWrite,
            hostSupportsComposing = true,
        )
    }

    @Test
    fun symbolsPanelRecentCategoryPlacedAboveCommonAndSortedByFrequencyThenRecency() {
        val store = com.typeneo.settings.RecentSymbolStore()
        val dispatcher = FakeDispatcher(policy = defaultPolicy())
        val host = FakeSubPanelHost()

        // Empty store defaults to "常用"
        val ctrlEmpty = SymbolsPanelController(dispatcher.activeTarget, dispatcher, host, store)
        assertEquals("最近", ctrlEmpty.categoryNames()[0])
        assertEquals("常用", ctrlEmpty.categoryNames()[1])
        assertEquals("常用", ctrlEmpty.activeCategory)

        // Record uses with explicit timestamps for deterministic tie-breaking
        store.recordUse("€", nowMs = 100L)
        store.recordUse("→", nowMs = 200L)
        store.recordUse("★", nowMs = 300L)
        store.recordUse("€", nowMs = 400L) // count 2, ts 400
        store.recordUse("★", nowMs = 500L) // count 2, ts 500 (beats € on recency)
        store.recordUse("→", nowMs = 600L)
        store.recordUse("→", nowMs = 700L) // count 3 (beats all on count)

        val ctrlWithHistory = SymbolsPanelController(dispatcher.activeTarget, dispatcher, host, store)
        assertEquals("最近", ctrlWithHistory.activeCategory)
        assertEquals(listOf("→", "★", "€"), ctrlWithHistory.symbolsInActiveCategory())

        // Pressing a symbol via controller increments its count immediately
        ctrlWithHistory.pressSymbol("€")
        ctrlWithHistory.pressSymbol("€")
        val updated = ctrlWithHistory.symbolsInActiveCategory()
        assertEquals("€", updated.first())
    }

    @Test
    fun recentSymbolStorePersistsAcrossReloadAndPrunesLeastUsedOrOldest() {
        val backing = mutableMapOf<String, String>()
        val fakePrefs = object : android.content.SharedPreferences {
            override fun getAll(): MutableMap<String, *> = backing.toMutableMap()
            override fun getString(key: String?, defValue: String?): String? = backing[key] ?: defValue
            override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? = defValues
            override fun getInt(key: String?, defValue: Int): Int = defValue
            override fun getLong(key: String?, defValue: Long): Long = defValue
            override fun getFloat(key: String?, defValue: Float): Float = defValue
            override fun getBoolean(key: String?, defValue: Boolean): Boolean = defValue
            override fun contains(key: String?): Boolean = backing.containsKey(key)
            override fun edit(): android.content.SharedPreferences.Editor = object : android.content.SharedPreferences.Editor {
                private val pending = mutableMapOf<String, String?>()
                override fun putString(key: String?, value: String?) = apply { if (key != null) pending[key] = value }
                override fun putStringSet(key: String?, values: MutableSet<String>?) = this
                override fun putInt(key: String?, value: Int) = this
                override fun putLong(key: String?, value: Long) = this
                override fun putFloat(key: String?, value: Float) = this
                override fun putBoolean(key: String?, value: Boolean) = this
                override fun remove(key: String?) = apply { if (key != null) pending[key] = null }
                override fun clear() = apply { backing.clear() }
                override fun commit(): Boolean { apply(); return true }
                override fun apply() {
                    for ((k, v) in pending) {
                        if (v == null) backing.remove(k) else backing[k] = v
                    }
                }
            }
            override fun registerOnSharedPreferenceChangeListener(listener: android.content.SharedPreferences.OnSharedPreferenceChangeListener?) {}
            override fun unregisterOnSharedPreferenceChangeListener(listener: android.content.SharedPreferences.OnSharedPreferenceChangeListener?) {}
        }

        val store1 = com.typeneo.settings.RecentSymbolStore(prefs = fakePrefs, maxCount = 3)
        store1.recordUse("α", nowMs = 10L)
        store1.recordUse("β", nowMs = 20L)
        store1.recordUse("γ", nowMs = 30L)
        store1.recordUse("δ", nowMs = 40L) // evicts oldest tied count=1 ("α")
        assertEquals(listOf("δ", "γ", "β"), store1.orderedSymbols())

        // Reload from SharedPreferences JSON
        val store2 = com.typeneo.settings.RecentSymbolStore(prefs = fakePrefs, maxCount = 3)
        assertEquals(listOf("δ", "γ", "β"), store2.orderedSymbols())
    }

    @Test
    fun rewriteControllerDefaultsToFirstEnabledCustomStyleWhenMovedToTop() {
        val styleStore = com.typeneo.settings.InMemoryRewriteStyleStore()
        val custom = styleStore.addCustom("我的专属风", "用第一人称简洁明了地改写")!!
        assertTrue(styleStore.moveToTop(custom.id))

        val dispatcher = FakeDispatcher(hostText = "", hostSelection = Utf16Range(0, 0))
        val ai = ScriptedAiClient()
        val sanitizer = PrivacySanitizer()
        val ctrl = RewritePanelController(
            originatingTarget = InputTarget.HOST_EDITOR,
            dispatcher = dispatcher,
            aiClient = ai,
            contextProvider = ContextProvider(dispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = FakeSystemClipboard(),
            clipboardStore = InMemoryClipboardStore(),
            subPanelHost = FakeSubPanelHost(),
            styleStore = styleStore,
        )

        assertTrue(ctrl.open())
        assertEquals(custom.id, ctrl.uiState.activeStyleId)
        assertEquals("我的专属风", ctrl.uiState.activeStyleLabel)
        assertEquals(custom.id, ctrl.uiState.availableStyles.first().id)

        // Importing external clipboard text without explicit style preserves custom activeStyleId
        assertTrue(ctrl.rewriteExternalText("请帮我润色这句话"))
        assertEquals(custom.id, ctrl.uiState.activeStyleId)
        assertEquals(custom.id, ai.rewriteCalls.last().styleId)
    }
}
