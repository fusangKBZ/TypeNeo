package com.typeneo.ime.panels

import android.view.inputmethod.EditorInfo
import com.typeneo.ai.ContextProvider
import com.typeneo.ai.PrivacySanitizer
import com.typeneo.contracts.AiActionTxn
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AiTextClientPort
import com.typeneo.contracts.AsrRouterPort
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.AsrSessionHandle
import com.typeneo.contracts.AsrStreamListener
import com.typeneo.contracts.AudioCaptureMode
import com.typeneo.contracts.DefaultKeyboardKind
import com.typeneo.contracts.EditorSnapshot
import com.typeneo.contracts.EffectiveRouteInfo
import com.typeneo.contracts.GraphemeCount
import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.RangeConfidence
import com.typeneo.contracts.ReadResult
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.ScopedRead
import com.typeneo.contracts.SubPanelHost
import com.typeneo.contracts.SubPanelId
import com.typeneo.contracts.Utf16Range
import com.typeneo.contracts.VoicePostAction
import com.typeneo.contracts.VoiceTerminalState
import com.typeneo.contracts.WriteOutcome
import com.typeneo.contracts.WriteResult
import com.typeneo.ime.guard.EditorGuard
import com.typeneo.ime.host.TypeNeoImeServiceDelegate
import com.typeneo.ime.topbar.TopBarActionCallbacks
import com.typeneo.ime.topbar.TopBarStateMachine
import com.typeneo.ime.voice.VoiceCancellable
import com.typeneo.ime.voice.VoiceScheduler
import com.typeneo.ime.voice.VoiceSessionController
import com.typeneo.ime.voice.VoiceSessionObserver
import com.typeneo.ime.voice.VoiceTerminalEvent
import com.typeneo.storage.InMemoryClipboardStore
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * End-to-end Ask AI dual-input routing tests verifying:
 * - Auto-dock & target switch to `ASK_PANEL` when opening with empty host / email / history
 * - Auto-submitted host text stays non-docked until user explicitly docks or taps follow-up
 * - Typing (Chinese composing + commit + English + punctuation + backspace) writes 100% to askBuffer, 0 to HOST_EDITOR
 * - Voice input (both spacebar-initiated while Ask AI is open and Ask AI mic button) writes 100% to askBuffer, 0 to HOST_EDITOR
 * - Send button while composing flushes composing text via `onBeforeSendFlushComposing` before dispatching
 * - OEM `onStartInputView(restarting = true)` helper preserves Ask AI only for the same host editor
 * - Horizontal scroll calculation keeps caret & tail visible
 */
class AskAiRoutingE2ETest {

    private fun policy(
        askDefaultEmptyPrompt: Boolean = false,
        allowVoice: Boolean = true,
    ): InputCapabilityPolicy = InputCapabilityPolicy(
        policyRev = 1L,
        isPasswordOrPin = false,
        isIncognito = false,
        defaultKeyboard = DefaultKeyboardKind.RESTORE_LAST,
        allowAutoCaps = false,
        allowSuffixSuggest = true,
        allowContextRead = true,
        readableSourceMask = 1,
        allowLearn = true,
        allowPersonalRank = true,
        allowTouchCalib = true,
        allowEnWhitelist = true,
        allowVoice = allowVoice,
        allowRewrite = true,
        allowAskAi = true,
        askDefaultEmptyPrompt = askDefaultEmptyPrompt,
        askSingleTurnOnly = false,
        allowClipAutoPresent = true,
        allowClipHistoryWrite = true,
        hostSupportsComposing = true,
    )

    private class DualTargetDispatcher(
        var hostText: String = "",
        val policy: InputCapabilityPolicy,
    ) : InputActionDispatcher {
        val askBuffer = InMemoryAskBuffer()
        var activeTarget: InputTarget = InputTarget.HOST_EDITOR
        var hostSessionId: Long = 10L
        var askSessionId: Long = 20L
        val hostCommits = mutableListOf<String>()
        val askCommits = mutableListOf<String>()
        var hostEditVersion: Long = 0L
        var askEditVersion: Long = 0L
        var onExternalEdit: ((InputTarget, String) -> Unit)? = null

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
                    selection = Utf16Range(hostText.length, hostText.length),
                    fullDraftHash = EditorGuard.fnv1a64(hostText),
                    contextWindowHash = null,
                )
            }
        }

        override fun onExternalOrManualEdit(target: InputTarget, reason: String) {
            if (target == InputTarget.ASK_PANEL) askEditVersion++ else hostEditVersion++
            onExternalEdit?.invoke(target, reason)
        }

        override fun setComposingText(target: InputTarget, text: String): WriteOutcome {
            if (target == InputTarget.ASK_PANEL) {
                askBuffer.setComposing(text)
                askEditVersion++
                return WriteOutcome(WriteResult.COMMITTED, askBuffer.composingRange(), RangeConfidence.VERIFIED, askEditVersion)
            }
            hostCommits.add("composing:$text")
            hostEditVersion++
            return WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.VERIFIED, hostEditVersion)
        }

        override fun finishComposingText(target: InputTarget): WriteOutcome {
            if (target == InputTarget.ASK_PANEL) {
                askBuffer.finishComposing()
                askEditVersion++
                return WriteOutcome(WriteResult.COMMITTED, askBuffer.currentSelection(), RangeConfidence.VERIFIED, askEditVersion)
            }
            hostEditVersion++
            return WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.VERIFIED, hostEditVersion)
        }

        override fun commitText(target: InputTarget, text: String, newCursorPosition: Int): WriteOutcome {
            if (target == InputTarget.ASK_PANEL) {
                askBuffer.commitText(text)
                askCommits.add(text)
                askEditVersion++
                return WriteOutcome(WriteResult.COMMITTED, askBuffer.currentSelection(), RangeConfidence.VERIFIED, askEditVersion)
            }
            hostText += text
            hostCommits.add(text)
            hostEditVersion++
            return WriteOutcome(WriteResult.COMMITTED, Utf16Range(hostText.length - text.length, hostText.length), RangeConfidence.VERIFIED, hostEditVersion)
        }

        override fun deleteGraphemesBefore(target: InputTarget, count: GraphemeCount): WriteOutcome {
            if (target == InputTarget.ASK_PANEL) {
                askEditVersion++
                askBuffer.deleteGraphemesBefore(count)
            } else {
                hostCommits.add("delete:${count.value}")
                hostEditVersion++
            }
            return WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.VERIFIED, if (target == InputTarget.ASK_PANEL) askEditVersion else hostEditVersion)
        }

        override fun moveCursorByGraphemes(target: InputTarget, delta: Int, extendSelection: Boolean): Boolean {
            if (target == InputTarget.ASK_PANEL) {
                askBuffer.moveCursorByGraphemes(delta, extendSelection)
            }
            return true
        }

        override fun getTextBeforeCursor(target: InputTarget, maxChars: Int): ReadResult {
            val txt = if (target == InputTarget.ASK_PANEL) askBuffer.currentText() else hostText
            return ReadResult.Ok(txt.takeLast(maxChars))
        }

        override fun getSelectedText(target: InputTarget): ReadResult = ReadResult.Ok("")

        override fun getDraftWithScope(target: InputTarget): ScopedRead {
            val txt = if (target == InputTarget.ASK_PANEL) askBuffer.currentText() else hostText
            return ScopedRead.FullText(txt, EditorGuard.fnv1a64(txt))
        }

        override fun getCursorCapsMode(target: InputTarget): Int = 0

        override fun performEditorAction(target: InputTarget, imeAction: Int): Boolean =
            target == InputTarget.HOST_EDITOR

        override fun commitCrossTargetToHost(expectedHostSessionId: Long, text: String): WriteOutcome {
            if (expectedHostSessionId != hostSessionId) {
                return WriteOutcome(WriteResult.CANCELLED, null, RangeConfidence.UNKNOWN, hostEditVersion)
            }
            return commitText(InputTarget.HOST_EDITOR, text, 1)
        }
    }

    private class RecordingAiClient : AiTextClientPort {
        val dispatchedQuestions = mutableListOf<String>()
        val pendingComplete = mutableListOf<Pair<Long, (Long, String) -> Unit>>()

        override fun streamRewrite(
            txn: AiActionTxn,
            styleId: String,
            onDelta: (Long, String) -> Unit,
            onComplete: (Long, String) -> Unit,
            onError: (Long, ProbeErrorKind, String) -> Unit,
        ) = Unit

        override fun streamAsk(
            txn: AiActionTxn,
            historyPairs: List<Pair<String, String>>,
            onDelta: (Long, String) -> Unit,
            onComplete: (Long, String) -> Unit,
            onError: (Long, ProbeErrorKind, String) -> Unit,
        ) {
            dispatchedQuestions.add(txn.sanitizedRequest.sanitizedText)
            pendingComplete.add(txn.aiTxnId to onComplete)
        }

        override fun cancelRequest(aiTxnId: Long) = Unit
    }

    private class NoOpSubPanelHost : SubPanelHost {
        var expanded = false
        var docked = false
        var toast: String? = null
        override fun openPanel(panelId: SubPanelId, preserveTarget: Boolean) = Unit
        override fun closeToActiveKeyboard() = Unit
        override fun setAskPanelExpanded(expanded: Boolean) { this.expanded = expanded }
        override fun setAskKeyboardDocked(docked: Boolean) { this.docked = docked }
        override fun showToast(message: String) { this.toast = message }
    }

    private class NoOpScheduler : VoiceScheduler {
        override fun schedule(delayMs: Long, task: Runnable): VoiceCancellable =
            object : VoiceCancellable { override fun cancel() = Unit }
    }

    private class FakeAsrRouter : AsrRouterPort {
        val listeners = mutableListOf<Triple<Long, Long, AsrStreamListener>>()

        override fun startSession(
            sessionId: Long,
            voiceTxnId: Long,
            captureId: Long,
            hotwordProvider: (scope: AsrScopeTag) -> List<String>,
            listener: AsrStreamListener,
        ): AsrSessionHandle {
            listeners.add(Triple(voiceTxnId, captureId, listener))
            return AsrSessionHandle(
                route = EffectiveRouteInfo(
                    scene = AiScene.ONLINE_ASR,
                    selected = RouteBinding.OfflineOnly,
                    actualLabel = "SenseVoice",
                    actualScope = AsrScopeTag.OFFLINE_SENSEVOICE,
                    reason = "test",
                    isAvailable = true,
                ),
                captureMode = AudioCaptureMode.IME_PIPE_PCM,
                pcmSinkPipe = null,
                supportsPostReleaseBatchFallback = true,
            )
        }

        override fun reportDroppedFrames(voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long) = Unit
        override fun finishAudio(voiceTxnId: Long, captureId: Long, deadlineMs: Long) = Unit
        override fun cancelSession(voiceTxnId: Long, captureId: Long) = Unit
        override fun runVoicePostProcess(
            sessionId: Long,
            voiceTxnId: Long,
            action: VoicePostAction,
            targetLangCode: String?,
            finalAsrText: String,
            timeoutMs: Long,
            onSuccess: (voiceTxnId: Long, finalText: String, usedRouteLabel: String) -> Unit,
            onTimeoutOrFail: (voiceTxnId: Long, reason: String) -> Unit,
        ) = onSuccess(voiceTxnId, finalAsrText, "mock")
        override fun cancelVoicePostProcess(voiceTxnId: Long) = Unit
    }

    @Test
    fun emptyHostOpenAutoDocksAndRoutesTypingAndVoice100PercentToAskBuffer() {
        val dispatcher = DualTargetDispatcher(hostText = "", policy = policy())
        val topBar = TopBarStateMachine(
            dispatcher = dispatcher,
            editorGuard = null,
            callbacks = object : TopBarActionCallbacks {},
            clockMs = { 0L },
        )
        val ai = RecordingAiClient()
        val host = NoOpSubPanelHost()
        val sanitizer = PrivacySanitizer()
        var syncedCount = 0

        val ask = AskAiPanelController(
            dispatcher = dispatcher,
            askBuffer = dispatcher.askBuffer,
            aiClient = ai,
            contextProvider = ContextProvider(dispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = object : SystemClipboardPort {
                override fun getText(): String? = null
                override fun setText(text: String) = Unit
            },
            clipboardStore = InMemoryClipboardStore(),
            subPanelHost = host,
            onTargetChanged = { next ->
                dispatcher.activeTarget = next
                topBar.switchTarget(next)
            },
            onStateChanged = { syncedCount++ },
        )

        // 1. Opening on empty host editor auto-docks keyboard and switches both guard & topBar to ASK_PANEL
        assertTrue(ask.open())
        assertTrue("Empty host open must auto-dock keyboard", ask.uiState.isKeyboardDocked)
        assertTrue(host.docked)
        assertTrue(host.expanded)
        assertEquals(InputTarget.ASK_PANEL, dispatcher.activeTarget)
        assertEquals(InputTarget.ASK_PANEL, topBar.uiState.value.target)
        assertTrue(dispatcher.hostCommits.isEmpty())

        // 2. Typing (Chinese composing + candidate commit + English + punctuation + backspace)
        dispatcher.setComposingText(dispatcher.activeTarget, "ni'hao")
        assertEquals("ni'hao", dispatcher.askBuffer.currentText())
        dispatcher.commitText(dispatcher.activeTarget, "你好", 1)
        dispatcher.commitText(dispatcher.activeTarget, " AIx", 1)
        dispatcher.deleteGraphemesBefore(dispatcher.activeTarget, GraphemeCount(1))
        dispatcher.commitText(dispatcher.activeTarget, "？", 1)
        assertEquals("你好 AI？", dispatcher.askBuffer.currentText())
        assertTrue("HOST_EDITOR must receive ZERO writes during Ask AI typing", dispatcher.hostCommits.isEmpty())
        assertEquals("", dispatcher.hostText)

        // 3. Voice input (spacebar hold while Ask AI open + Ask AI mic button)
        val router = FakeAsrRouter()
        val terminals = mutableListOf<VoiceTerminalEvent>()
        val voice = VoiceSessionController(
            dispatcher = dispatcher,
            asrRouter = router,
            observer = object : VoiceSessionObserver {
                override fun onTerminal(event: VoiceTerminalEvent) {
                    terminals.add(event)
                    ask.syncBufferSnapshot()
                }
            },
            scheduler = NoOpScheduler(),
        )
        dispatcher.onExternalEdit = { t, r -> voice.onExternalOrManualEdit(t, r) }

        // First voice utterance (simulating spacebar hold while Ask AI is active)
        val txn1 = voice.startVoiceSession(hotwordProvider = { emptyList() })
        val (v1, c1, l1) = router.listeners.last()
        l1.onFinal(v1, c1, "帮我总结", 10L)
        voice.finishRecording(null)
        assertEquals(VoiceTerminalState.COMMITTED, terminals.last().terminalState)
        assertEquals("你好 AI？帮我总结", dispatcher.askBuffer.currentText())
        assertTrue("HOST_EDITOR must receive ZERO writes from Ask AI spacebar voice", dispatcher.hostCommits.isEmpty())

        // Second voice utterance (simulating Ask AI mic button tap)
        val txn2 = voice.startVoiceSession(hotwordProvider = { emptyList() })
        assertTrue(txn2.voiceTxnId != txn1.voiceTxnId)
        val (v2, c2, l2) = router.listeners.last()
        l2.onFinal(v2, c2, "一下要点", 20L)
        voice.finishRecording(null)
        assertEquals("你好 AI？帮我总结一下要点", dispatcher.askBuffer.currentText())
        assertTrue("HOST_EDITOR must receive ZERO writes from Ask AI mic voice", dispatcher.hostCommits.isEmpty())
        assertTrue(syncedCount > 0)
    }

    @Test
    fun sendWhileComposingFlushesComposingBeforeDispatchingToAiClient() {
        val dispatcher = DualTargetDispatcher(hostText = "", policy = policy())
        val ai = RecordingAiClient()
        val sanitizer = PrivacySanitizer()
        var flushed = false
        val ask = AskAiPanelController(
            dispatcher = dispatcher,
            askBuffer = dispatcher.askBuffer,
            aiClient = ai,
            contextProvider = ContextProvider(dispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = object : SystemClipboardPort {
                override fun getText(): String? = null
                override fun setText(text: String) = Unit
            },
            clipboardStore = InMemoryClipboardStore(),
            subPanelHost = NoOpSubPanelHost(),
            onTargetChanged = { dispatcher.activeTarget = it },
            onBeforeSendFlushComposing = {
                flushed = true
                dispatcher.commitText(InputTarget.ASK_PANEL, "你好世界", 1)
            },
        )

        assertTrue(ask.open())
        assertTrue(ask.uiState.isKeyboardDocked)
        dispatcher.setComposingText(InputTarget.ASK_PANEL, "ni'hao'shi'jie")

        assertTrue(ask.sendPrompt())
        assertTrue("onBeforeSendFlushComposing must run before sendPrompt reads askBuffer", flushed)
        assertEquals(listOf("你好世界"), ai.dispatchedQuestions)
        assertEquals("", dispatcher.askBuffer.currentText())
        assertTrue(dispatcher.hostCommits.isEmpty())
    }

    @Test
    fun autoSubmittedHostPromptStaysNonDockedAndReopenWithHistoryAutoDocks() {
        val dispatcher = DualTargetDispatcher(hostText = "帮我解释量子纠缠", policy = policy())
        val ai = RecordingAiClient()
        val sanitizer = PrivacySanitizer()
        val host = NoOpSubPanelHost()
        val recomputeTargets = mutableListOf<InputTarget>()
        val ask = AskAiPanelController(
            dispatcher = dispatcher,
            askBuffer = dispatcher.askBuffer,
            aiClient = ai,
            contextProvider = ContextProvider(dispatcher, sanitizer),
            sanitizer = sanitizer,
            systemClipboard = object : SystemClipboardPort {
                override fun getText(): String? = null
                override fun setText(text: String) = Unit
            },
            clipboardStore = InMemoryClipboardStore(),
            subPanelHost = host,
            onBatchRecomputeRequested = { target, _ -> recomputeTargets.add(target) },
            onTargetChanged = { dispatcher.activeTarget = it },
        )

        // First open auto-submits host text -> stays non-docked until user explicitly docks
        assertTrue(ask.open())
        assertEquals(1, ai.dispatchedQuestions.size)
        assertFalse("Auto-submitted Ask AI open should stay non-docked", ask.uiState.isKeyboardDocked)
        ai.pendingComplete.single().let { (id, done) -> done(id, "回答内容") }

        // Collapse and reopen with same host text (history present, no new auto-submit) -> auto-docks!
        recomputeTargets.clear()
        ask.collapse()
        assertFalse(ask.uiState.isOpen)
        assertTrue(ask.open())
        assertEquals("Should not re-submit unchanged host text", 1, ai.dispatchedQuestions.size)
        assertTrue("Reopening with existing history must auto-dock immediately", ask.uiState.isKeyboardDocked)
        assertEquals(InputTarget.ASK_PANEL, dispatcher.activeTarget)
        assertEquals(
            "Reopening with history must NOT emit redundant HOST_EDITOR recompute before ASK_PANEL",
            listOf(InputTarget.ASK_PANEL),
            recomputeTargets,
        )
    }

    @Test
    fun isSameHostEditorDistinguishesOemRestartFromRealBoxSwitch() {
        fun info(pkg: String, fieldId: Int, inputType: Int): EditorInfo = EditorInfo().apply {
            packageName = pkg
            this.fieldId = fieldId
            this.inputType = inputType
        }

        val a = info("com.example.chat", 101, 1)
        val aRestart = info("com.example.chat", 101, 1)
        val diffPkg = info("com.other.app", 101, 1)
        val diffField = info("com.example.chat", 202, 1)
        val diffType = info("com.example.chat", 101, 2)

        assertTrue(TypeNeoImeServiceDelegate.isSameHostEditor(a, aRestart))
        assertFalse(TypeNeoImeServiceDelegate.isSameHostEditor(a, diffPkg))
        assertFalse(TypeNeoImeServiceDelegate.isSameHostEditor(a, diffField))
        assertFalse(TypeNeoImeServiceDelegate.isSameHostEditor(a, diffType))
        assertFalse(TypeNeoImeServiceDelegate.isSameHostEditor(null, a))
        assertFalse(TypeNeoImeServiceDelegate.isSameHostEditor(a, null))
    }

    @Test
    fun promptCanvasHorizontalScrollKeepsCaretAndTailVisible() {
        assertEquals(0f, AskPromptCanvasView.computeHorizontalScroll(80f, 80f, 200f, 4f), 0.001f)
        assertEquals(104f, AskPromptCanvasView.computeHorizontalScroll(300f, 300f, 200f, 4f), 0.001f)
        assertEquals(0f, AskPromptCanvasView.computeHorizontalScroll(300f, 120f, 200f, 4f), 0.001f)
        assertEquals(44f, AskPromptCanvasView.computeHorizontalScroll(300f, 240f, 200f, 4f), 0.001f)
        assertEquals(0f, AskPromptCanvasView.computeHorizontalScroll(300f, 300f, 0f, 4f), 0.001f)
    }
}
