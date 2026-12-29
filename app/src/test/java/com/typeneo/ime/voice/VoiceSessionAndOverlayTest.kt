package com.typeneo.ime.voice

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
import com.typeneo.contracts.RangeConfidence
import com.typeneo.contracts.ReadResult
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.ScopedRead
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.contracts.Utf16Range
import com.typeneo.contracts.VoicePostAction
import com.typeneo.contracts.VoiceTerminalState
import com.typeneo.contracts.WriteOutcome
import com.typeneo.contracts.WriteResult
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.IOException
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger

class VoiceSessionAndOverlayTest {

    // ==================== Test Doubles ====================

    private class FakeScheduler : VoiceScheduler {
        data class Entry(val delayMs: Long, val task: Runnable, var cancelled: Boolean = false)

        val entries = mutableListOf<Entry>()

        override fun schedule(delayMs: Long, task: Runnable): VoiceCancellable {
            val e = Entry(delayMs, task)
            entries.add(e)
            return object : VoiceCancellable {
                override fun cancel() {
                    e.cancelled = true
                }
            }
        }

        fun fireNext(expectedDelayMs: Long? = null): Boolean {
            val e = entries.firstOrNull { !it.cancelled && (expectedDelayMs == null || it.delayMs == expectedDelayMs) }
                ?: return false
            e.cancelled = true
            e.task.run()
            return true
        }
    }

    private class FakeDispatcher(
        var target: InputTarget = InputTarget.HOST_EDITOR,
        var sessionId: Long = 100L,
        var editVersion: Long = 1L,
        var supportsComposing: Boolean = true,
        var initialText: String = "",
        var selection: Utf16Range = Utf16Range(0, 0),
    ) : InputActionDispatcher {
        val committedTexts = mutableListOf<String>()
        val composingHistory = mutableListOf<String>()
        var finishComposingCalls = 0
        var totalWriteCalls = 0
        var buffer = StringBuilder(initialText)

        private var composingStart: Int? = null
        private var composingEnd: Int? = null

        override fun currentTarget(): InputTarget = target

        override fun currentPolicy(): InputCapabilityPolicy = InputCapabilityPolicy(
            policyRev = 1L,
            isPasswordOrPin = false,
            isIncognito = false,
            defaultKeyboard = DefaultKeyboardKind.RESTORE_LAST,
            allowAutoCaps = true,
            allowSuffixSuggest = true,
            allowContextRead = true,
            readableSourceMask = 0x1F,
            allowLearn = true,
            allowPersonalRank = true,
            allowTouchCalib = true,
            allowEnWhitelist = true,
            allowVoice = true,
            allowRewrite = true,
            allowAskAi = true,
            askDefaultEmptyPrompt = false,
            askSingleTurnOnly = false,
            allowClipAutoPresent = true,
            allowClipHistoryWrite = true,
            hostSupportsComposing = supportsComposing,
        )

        override fun snapshot(target: InputTarget): EditorSnapshot = EditorSnapshot(
            target = target,
            sessionId = sessionId,
            editVersion = editVersion,
            policyRev = 1L,
            editorInfo = null,
            selection = selection,
            fullDraftHash = null,
            contextWindowHash = null,
        )

        override fun onExternalOrManualEdit(target: InputTarget, reason: String) {
            editVersion++
        }

        override fun commitText(target: InputTarget, text: String, newCursorPosition: Int): WriteOutcome {
            totalWriteCalls++
            committedTexts.add(text)
            val s = minOf(selection.start, selection.end)
            val e = maxOf(selection.start, selection.end)
            buffer.replace(s, e, text)
            val after = s + text.length
            selection = Utf16Range(after, after)
            editVersion++
            return WriteOutcome(WriteResult.COMMITTED, Utf16Range(s, after), RangeConfidence.VERIFIED, 0L)
        }

        override fun setComposingText(target: InputTarget, text: String): WriteOutcome {
            if (!supportsComposing) {
                return WriteOutcome(WriteResult.CANCELLED, null, RangeConfidence.UNKNOWN, 0L)
            }
            totalWriteCalls++
            composingHistory.add(text)
            val s = composingStart ?: minOf(selection.start, selection.end)
            val e = composingEnd ?: maxOf(selection.start, selection.end)
            buffer.replace(s, e, text)
            composingStart = s
            composingEnd = s + text.length
            selection = Utf16Range(s + text.length, s + text.length)
            editVersion++
            return WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.UNKNOWN, 0L)
        }

        override fun finishComposingText(target: InputTarget): WriteOutcome {
            finishComposingCalls++
            composingStart = null
            composingEnd = null
            return WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.UNKNOWN, 0L)
        }

        override fun deleteGraphemesBefore(target: InputTarget, count: GraphemeCount): WriteOutcome =
            WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.UNKNOWN, 0L)

        override fun moveCursorByGraphemes(target: InputTarget, delta: Int, extendSelection: Boolean): Boolean = true

        override fun getTextBeforeCursor(target: InputTarget, maxChars: Int): ReadResult = ReadResult.Ok(buffer.toString())

        override fun getSelectedText(target: InputTarget): ReadResult {
            val s = minOf(selection.start, selection.end)
            val e = maxOf(selection.start, selection.end)
            return ReadResult.Ok(if (e > s) buffer.substring(s, e) else "")
        }

        override fun getDraftWithScope(target: InputTarget): ScopedRead = ScopedRead.Unreadable("unused")

        override fun getCursorCapsMode(target: InputTarget): Int = 0

        override fun performEditorAction(target: InputTarget, imeAction: Int): Boolean = true

        override fun commitCrossTargetToHost(expectedHostSessionId: Long, text: String): WriteOutcome =
            commitText(InputTarget.HOST_EDITOR, text, 1)
    }

    private class FakeAsrRouter : AsrRouterPort {
        var lastListener: AsrStreamListener? = null
        var lastSessionId: Long = -1L
        var lastVoiceTxnId: Long = -1L
        var lastCaptureId: Long = -1L
        var finishAudioCalls = 0
        var cancelledSessions = mutableListOf<Pair<Long, Long>>()
        var cancelledPostProcesses = mutableListOf<Long>()
        val reportedDrops = CopyOnWriteArrayList<Triple<Long, Long, Long>>()

        var lastPostSuccess: ((Long, String, String) -> Unit)? = null
        var lastPostFail: ((Long, String) -> Unit)? = null
        var lastPostAction: VoicePostAction? = null
        var lastPostLang: String? = null
        var lastPostRawText: String? = null

        override fun startSession(
            sessionId: Long,
            voiceTxnId: Long,
            captureId: Long,
            hotwordProvider: (scope: AsrScopeTag) -> List<String>,
            listener: AsrStreamListener,
        ): AsrSessionHandle {
            lastSessionId = sessionId
            lastVoiceTxnId = voiceTxnId
            lastCaptureId = captureId
            lastListener = listener
            return AsrSessionHandle(
                route = EffectiveRouteInfo(
                    scene = com.typeneo.contracts.AiScene.ONLINE_ASR,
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

        override fun reportDroppedFrames(voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long) {
            reportedDrops.add(Triple(voiceTxnId, captureId, droppedFramesTotal))
        }

        override fun finishAudio(voiceTxnId: Long, captureId: Long, deadlineMs: Long) {
            finishAudioCalls++
        }

        override fun cancelSession(voiceTxnId: Long, captureId: Long) {
            cancelledSessions.add(voiceTxnId to captureId)
        }

        override fun runVoicePostProcess(
            sessionId: Long,
            voiceTxnId: Long,
            action: VoicePostAction,
            targetLangCode: String?,
            finalAsrText: String,
            timeoutMs: Long,
            onSuccess: (voiceTxnId: Long, finalText: String, usedRouteLabel: String) -> Unit,
            onTimeoutOrFail: (voiceTxnId: Long, reason: String) -> Unit,
        ) {
            lastPostAction = action
            lastPostLang = targetLangCode
            lastPostRawText = finalAsrText
            lastPostSuccess = onSuccess
            lastPostFail = onTimeoutOrFail
        }

        override fun cancelVoicePostProcess(voiceTxnId: Long) {
            cancelledPostProcesses.add(voiceTxnId)
        }
    }

    private class RecordingObserver : VoiceSessionObserver {
        val partials = mutableListOf<String>()
        val askAiHandoffs = mutableListOf<Triple<Long, Long, String>>()
        val terminals = mutableListOf<VoiceTerminalEvent>()

        override fun onPartialPreview(voiceTxnId: Long, captureId: Long, text: String, hostSupportsComposing: Boolean) {
            partials.add(text)
        }

        override fun onAskAiHandoff(sessionId: Long, voiceTxnId: Long, transcript: String) {
            askAiHandoffs.add(Triple(sessionId, voiceTxnId, transcript))
        }

        override fun onTerminal(event: VoiceTerminalEvent) {
            terminals.add(event)
        }
    }

    // ==================== 1. ID Separation & 5 Terminal States ====================

    @Test
    fun strictIdSeparation_ignoresStaleCallbacks() {
        val dispatcher = FakeDispatcher(sessionId = 42L)
        val router = FakeAsrRouter()
        val observer = RecordingObserver()
        val controller = VoiceSessionController(dispatcher, router, observer, FakeScheduler())

        val txn1 = controller.startVoiceSession()
        val listener1 = router.lastListener!!
        assertEquals(42L, txn1.sessionId)
        assertNotEquals(txn1.sessionId, txn1.voiceTxnId)
        assertNotEquals(txn1.voiceTxnId, txn1.captureId)

        // Start a second session; first becomes INTERRUPTED.
        val txn2 = controller.startVoiceSession()
        assertNotEquals(txn1.voiceTxnId, txn2.voiceTxnId)
        assertNotEquals(txn1.captureId, txn2.captureId)
        assertEquals(VoiceTerminalState.INTERRUPTED, observer.terminals.single().terminalState)

        // Stale callbacks for txn1 MUST be ignored completely.
        listener1.onPartial(txn1.voiceTxnId, txn1.captureId, "旧片段")
        listener1.onFinal(txn1.voiceTxnId, txn1.captureId, "旧终稿", 99L)
        assertTrue(observer.partials.isEmpty())
        assertEquals(1, observer.terminals.size)
        assertEquals("", dispatcher.buffer.toString())
    }

    @Test
    fun terminalCancelled_withoutComposing_zeroHostWrites() {
        val dispatcher = FakeDispatcher(initialText = "hello", selection = Utf16Range(5, 5))
        val router = FakeAsrRouter()
        val observer = RecordingObserver()
        val controller = VoiceSessionController(dispatcher, router, observer, FakeScheduler())

        controller.startVoiceSession()
        controller.cancel("POINTER_CANCEL")

        val ev = observer.terminals.single()
        assertEquals(VoiceTerminalState.CANCELLED, ev.terminalState)
        assertFalse(ev.restoredComposing)
        assertEquals(0, dispatcher.totalWriteCalls)
        assertEquals("hello", dispatcher.buffer.toString())
    }

    @Test
    fun terminalCancelled_withComposingAndOwnedRange_restoresOriginalSelection() {
        val dispatcher = FakeDispatcher(initialText = "A[selected]B", selection = Utf16Range(2, 10))
        val router = FakeAsrRouter()
        val observer = RecordingObserver()
        val controller = VoiceSessionController(dispatcher, router, observer, FakeScheduler())

        val txn = controller.startVoiceSession()
        router.lastListener!!.onPartial(txn.voiceTxnId, txn.captureId, "临时语音")
        assertEquals("A[临时语音]B", dispatcher.buffer.toString())

        controller.cancel("LEAVE_ZONE")

        val ev = observer.terminals.single()
        assertEquals(VoiceTerminalState.CANCELLED, ev.terminalState)
        assertTrue(ev.restoredComposing)
        assertEquals("A[selected]B", dispatcher.buffer.toString())
        assertEquals(1, dispatcher.finishComposingCalls)
    }

    @Test
    fun terminalCancelled_whenOwnershipLost_doesNotOverwriteHost() {
        val dispatcher = FakeDispatcher(initialText = "orig", selection = Utf16Range(4, 4))
        val router = FakeAsrRouter()
        val observer = RecordingObserver()
        val controller = VoiceSessionController(dispatcher, router, observer, FakeScheduler())

        val txn = controller.startVoiceSession()
        router.lastListener!!.onPartial(txn.voiceTxnId, txn.captureId, "临时")
        // Simulate external mutation advancing editVersion behind our back
        dispatcher.editVersion += 5

        controller.cancel("EXPLICIT_CANCEL")

        val ev = observer.terminals.single()
        assertEquals(VoiceTerminalState.CANCELLED, ev.terminalState)
        assertFalse(ev.restoredComposing)
        assertEquals("orig临时", dispatcher.buffer.toString())
    }

    @Test
    fun terminalAsrIncomplete_3sDeadline_neverAutoCommitsPartialAndOffersManualKeep() {
        val dispatcher = FakeDispatcher(initialText = "前缀", selection = Utf16Range(2, 2))
        val router = FakeAsrRouter()
        val observer = RecordingObserver()
        val scheduler = FakeScheduler()
        val controller = VoiceSessionController(dispatcher, router, observer, scheduler)

        val txn = controller.startVoiceSession()
        router.lastListener!!.onPartial(txn.voiceTxnId, txn.captureId, "没说完的话")
        assertEquals("前缀没说完的话", dispatcher.buffer.toString())

        controller.finishRecording(VoicePostAction.DIRECT_RAW)
        assertEquals(1, router.finishAudioCalls)

        // Trigger 3s ASR finish deadline.
        assertTrue(scheduler.fireNext(VoiceSessionController.DEFAULT_ASR_FINISH_DEADLINE_MS))

        val ev = observer.terminals.single()
        assertEquals(VoiceTerminalState.ASR_INCOMPLETE_NO_AUTO_COMMIT, ev.terminalState)
        assertNull(ev.committedText)
        assertEquals("没说完的话", ev.manualKeepCandidate)
        // Composing cleared back to original text — NO auto-commit!
        assertEquals("前缀", dispatcher.buffer.toString())
        assertTrue(dispatcher.committedTexts.isEmpty())

        // Late onFinal must be ignored.
        router.lastListener!!.onFinal(txn.voiceTxnId, txn.captureId, "迟到的终稿", 100L)
        assertEquals("前缀", dispatcher.buffer.toString())
        assertEquals(1, observer.terminals.size)

        // Explicit user-initiated manual keep commits ONCE.
        val kept = controller.manualKeepLastPartial()
        assertNotNull(kept)
        assertEquals(WriteResult.COMMITTED, kept!!.result)
        assertEquals("前缀没说完的话", dispatcher.buffer.toString())
        assertNull(controller.manualKeepLastPartial())
    }

    @Test
    fun terminalPostProcessFallbackRaw_4sTimeout_commitsOnceAndDropsLateResponse() {
        val dispatcher = FakeDispatcher(initialText = "", selection = Utf16Range(0, 0))
        val router = FakeAsrRouter()
        val observer = RecordingObserver()
        val scheduler = FakeScheduler()
        val controller = VoiceSessionController(dispatcher, router, observer, scheduler)

        val txn = controller.startVoiceSession()
        router.lastListener!!.onPartial(txn.voiceTxnId, txn.captureId, "嗯明天")
        controller.finishRecording(VoicePostAction.POLISH)
        router.lastListener!!.onFinal(txn.voiceTxnId, txn.captureId, "嗯，明天开会", 200L)

        // Fire 4s post-process timeout.
        assertTrue(scheduler.fireNext(VoiceSessionController.DEFAULT_POST_PROCESS_TIMEOUT_MS))

        val ev = observer.terminals.single()
        assertEquals(VoiceTerminalState.POST_PROCESS_FALLBACK_RAW, ev.terminalState)
        assertEquals("嗯，明天开会", ev.committedText)
        assertNotNull(ev.notice)
        assertEquals("嗯，明天开会", dispatcher.buffer.toString())
        val writeCountAfterFallback = dispatcher.totalWriteCalls

        // Late post-process success MUST be discarded cleanly!
        router.lastPostSuccess!!.invoke(txn.voiceTxnId, "明天开会。", "doubao")
        assertEquals("嗯，明天开会", dispatcher.buffer.toString())
        assertEquals(writeCountAfterFallback, dispatcher.totalWriteCalls)
        assertEquals(1, observer.terminals.size)
    }

    @Test
    fun terminalPostProcessFallbackRaw_onExplicitFailure_commitsRawOnce() {
        val dispatcher = FakeDispatcher(supportsComposing = false)
        val router = FakeAsrRouter()
        val observer = RecordingObserver()
        val controller = VoiceSessionController(dispatcher, router, observer, FakeScheduler())

        val txn = controller.startVoiceSession()
        router.lastListener!!.onPartial(txn.voiceTxnId, txn.captureId, "部分")
        controller.finishRecording(VoicePostAction.TRANSLATE_LEFT, targetLangCode = "EN")
        router.lastListener!!.onFinal(txn.voiceTxnId, txn.captureId, "你好世界", 50L)

        router.lastPostFail!!.invoke(txn.voiceTxnId, "AUTH_FAILED")

        val ev = observer.terminals.single()
        assertEquals(VoiceTerminalState.POST_PROCESS_FALLBACK_RAW, ev.terminalState)
        assertEquals("你好世界", ev.committedText)
        assertEquals(1, dispatcher.totalWriteCalls)
        assertEquals(listOf("你好世界"), dispatcher.committedTexts)
    }

    @Test
    fun askAiHandoff_waitsForFinal_restoresHostComposingAndCallsCallback() {
        val dispatcher = FakeDispatcher(initialText = "草稿", selection = Utf16Range(2, 2))
        val router = FakeAsrRouter()
        val observer = RecordingObserver()
        val controller = VoiceSessionController(dispatcher, router, observer, FakeScheduler())

        val txn = controller.startVoiceSession()
        router.lastListener!!.onPartial(txn.voiceTxnId, txn.captureId, "帮我写")
        assertEquals("草稿帮我写", dispatcher.buffer.toString())

        controller.finishRecording(VoicePostAction.ASK_AI)
        assertTrue(observer.askAiHandoffs.isEmpty()) // must wait for ASR final!

        router.lastListener!!.onFinal(txn.voiceTxnId, txn.captureId, "帮我写一封请假条", 300L)

        val ev = observer.terminals.single()
        assertEquals(VoiceTerminalState.COMMITTED, ev.terminalState)
        assertTrue(ev.handedOffToAskAi)
        assertTrue(ev.restoredComposing)
        assertEquals("草稿", dispatcher.buffer.toString())
        assertEquals(listOf(Triple(txn.sessionId, txn.voiceTxnId, "帮我写一封请假条")), observer.askAiHandoffs)
    }

    @Test
    fun askAiHandoff_whenAsrFails_noHandoffAndIncompleteTerminal() {
        val dispatcher = FakeDispatcher()
        val router = FakeAsrRouter()
        val observer = RecordingObserver()
        val controller = VoiceSessionController(dispatcher, router, observer, FakeScheduler())

        val txn = controller.startVoiceSession()
        controller.finishRecording(VoicePostAction.ASK_AI)
        router.lastListener!!.onIncompleteOrFailed(txn.voiceTxnId, txn.captureId, "半截", "PIPE_EPIPE")

        assertTrue(observer.askAiHandoffs.isEmpty())
        assertEquals(VoiceTerminalState.ASR_INCOMPLETE_NO_AUTO_COMMIT, observer.terminals.single().terminalState)
        assertEquals("半截", observer.terminals.single().manualKeepCandidate)
    }

    @Test
    fun terminalInterrupted_firstChineseKeyDuringLlmWait_stopsWaitAndNeverWritesOrRestores() {
        val dispatcher = FakeDispatcher(initialText = "旧", selection = Utf16Range(1, 1))
        val router = FakeAsrRouter()
        val observer = RecordingObserver()
        val controller = VoiceSessionController(dispatcher, router, observer, FakeScheduler())

        val txn = controller.startVoiceSession()
        router.lastListener!!.onPartial(txn.voiceTxnId, txn.captureId, "临时")
        controller.finishRecording(VoicePostAction.POLISH)
        router.lastListener!!.onFinal(txn.voiceTxnId, txn.captureId, "最终原文", 10L)

        val writesBeforeInterrupt = dispatcher.totalWriteCalls
        // First Chinese soft-key push triggers INTERRUPTED.
        controller.onExternalOrManualEdit(InputTarget.HOST_EDITOR, "zh_first_key")

        val ev = observer.terminals.single()
        assertEquals(VoiceTerminalState.INTERRUPTED, ev.terminalState)
        assertFalse(ev.restoredComposing)
        assertNull(ev.committedText)
        assertEquals(writesBeforeInterrupt, dispatcher.totalWriteCalls)
        assertEquals(listOf(txn.voiceTxnId), router.cancelledPostProcesses)

        // Late post-process success MUST be completely ignored.
        router.lastPostSuccess!!.invoke(txn.voiceTxnId, "迟到的润色结果", "doubao")
        assertEquals(writesBeforeInterrupt, dispatcher.totalWriteCalls)
        assertEquals("旧临时", dispatcher.buffer.toString())
        assertEquals(1, observer.terminals.size)
    }

    @Test
    fun nonComposingHost_writesExactlyOnceOnlyAfterFinalSettled() {
        val dispatcher = FakeDispatcher(supportsComposing = false)
        val router = FakeAsrRouter()
        val observer = RecordingObserver()
        val controller = VoiceSessionController(dispatcher, router, observer, FakeScheduler())

        val txn = controller.startVoiceSession()
        router.lastListener!!.onPartial(txn.voiceTxnId, txn.captureId, "第一段")
        router.lastListener!!.onPartial(txn.voiceTxnId, txn.captureId, "第一段第二段")
        assertEquals(0, dispatcher.totalWriteCalls)
        assertTrue(dispatcher.composingHistory.isEmpty())

        controller.finishRecording(VoicePostAction.POLISH)
        assertEquals(0, dispatcher.totalWriteCalls)

        router.lastListener!!.onFinal(txn.voiceTxnId, txn.captureId, "第一段第二段终稿", 50L)
        assertEquals(0, dispatcher.totalWriteCalls) // still waiting on polish

        router.lastPostSuccess!!.invoke(txn.voiceTxnId, "润色后终稿。", "doubao")
        assertEquals(1, dispatcher.totalWriteCalls)
        assertEquals(listOf("润色后终稿。"), dispatcher.committedTexts)
        assertEquals(VoiceTerminalState.COMMITTED, observer.terminals.single().terminalState)
    }

    @Test
    fun mutualExclusivity_secondTerminalAttemptIsNoOp() {
        val dispatcher = FakeDispatcher(supportsComposing = false)
        val router = FakeAsrRouter()
        val observer = RecordingObserver()
        val controller = VoiceSessionController(dispatcher, router, observer, FakeScheduler())

        val txn = controller.startVoiceSession()
        controller.cancel("CANCEL_FIRST")
        controller.onExternalOrManualEdit(InputTarget.HOST_EDITOR, "LATE_EDIT")
        controller.onPipeError(txn.voiceTxnId, txn.captureId, "LATE_EPIPE")
        router.lastListener!!.onFinal(txn.voiceTxnId, txn.captureId, "LATE_FINAL", 99L)

        assertEquals(1, observer.terminals.size)
        assertEquals(VoiceTerminalState.CANCELLED, observer.terminals.single().terminalState)
        assertEquals(0, dispatcher.totalWriteCalls)
    }

    // ==================== 2. ImePcmRecorder & Ring Buffer ====================

    @Test
    fun pcmRecorder_systemOwnedMic_neverOpensAudioSource() {
        val router = FakeAsrRouter()
        val openCount = AtomicInteger(0)
        val recorder = ImePcmRecorder(
            asrRouter = router,
            audioSourceFactory = {
                openCount.incrementAndGet()
                error("AudioRecord / PcmAudioSource MUST NOT open under SYSTEM_OWNED_MIC")
            },
        )
        val systemHandle = AsrSessionHandle(
            route = EffectiveRouteInfo(
                scene = com.typeneo.contracts.AiScene.ONLINE_ASR,
                selected = RouteBinding.SystemNativeAsr,
                actualLabel = "SystemASR",
                actualScope = AsrScopeTag.SYSTEM_ASR,
                reason = "system",
                isAvailable = true,
            ),
            captureMode = AudioCaptureMode.SYSTEM_OWNED_MIC,
            pcmSinkPipe = null,
            supportsPostReleaseBatchFallback = false,
        )

        val started = recorder.start(voiceTxnId = 1L, captureId = 1L, handle = systemHandle)
        assertFalse(started)
        assertEquals(0, openCount.get())
        assertFalse(recorder.isRecording)
        recorder.stop()
        assertEquals(0, openCount.get())
    }

    @Test
    fun pcmRingBuffer_2sCapacityOverflow_dropsOldestFramesAndKeepsNewest() {
        assertEquals(64_000, ImePcmRecorder.RING_BUFFER_CAPACITY_BYTES)
        val ring = PcmRingBuffer(capacityBytes = 8, bytesPerFrame = 2)

        val d1 = ring.write(byteArrayOf(1, 2, 3, 4, 5, 6))
        assertEquals(0L, d1)
        // Write 4 more bytes (2 frames) -> total 10 > 8 -> drops oldest 2 bytes (1 frame: [1, 2])
        val d2 = ring.write(byteArrayOf(7, 8, 9, 10))
        assertEquals(1L, d2)
        assertEquals(1L, ring.droppedFramesTotal)

        val out = ByteArray(8)
        val read = ring.readBlocking(out, 0, 8, timeoutMs = 10L)
        assertEquals(8, read)
        assertArrayEquals(byteArrayOf(3, 4, 5, 6, 7, 8, 9, 10), out)
    }

    @Test
    fun pcmRecorder_imePipePcm_closesLocalReadFd_emitsEof_andReportsDrops() {
        val router = FakeAsrRouter()
        val localReadClosed = AtomicInteger(0)
        val fakeReadFd = Closeable { localReadClosed.incrementAndGet() }

        val writtenBytes = ByteArrayOutputStream()
        val pipeClosed = AtomicInteger(0)
        val fakePipe = object : PcmSinkPipe {
            override fun write(buffer: ByteArray, offset: Int, length: Int) {
                synchronized(writtenBytes) {
                    writtenBytes.write(buffer, offset, length)
                }
                // Slight stall to guarantee ring overflow with small buffer
                Thread.sleep(25L)
            }

            override fun flush() {}

            override fun close() {
                pipeClosed.incrementAndGet()
            }
        }

        val chunksRemaining = AtomicInteger(6)
        val fakeSource = object : PcmAudioSource {
            override fun startRecording() {}
            override fun read(buffer: ByteArray, offset: Int, length: Int): Int {
                if (chunksRemaining.getAndDecrement() <= 0) return -1
                for (i in 0 until 8) buffer[offset + i] = i.toByte()
                return 8
            }

            override fun stopRecording() {}
            override fun close() {}
        }

        val recorder = ImePcmRecorder(
            asrRouter = router,
            audioSourceFactory = { fakeSource },
            ringBufferCapacityBytes = 8,
            readChunkBytes = 8,
        )
        val handle = AsrSessionHandle(
            route = EffectiveRouteInfo(
                scene = com.typeneo.contracts.AiScene.ONLINE_ASR,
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

        val started = recorder.start(
            voiceTxnId = 7L,
            captureId = 9L,
            handle = handle,
            sinkPipeOverride = fakePipe,
            localReadPipeFd = fakeReadFd,
        )
        assertTrue(started)
        assertEquals(1, localReadClosed.get())

        Thread.sleep(200L)
        recorder.stop(joinTimeoutMs = 1_000L)

        assertTrue("write pipe must be closed to emit EOF", pipeClosed.get() >= 1)
        assertTrue("overflow must report droppedFrames", router.reportedDrops.isNotEmpty())
        assertTrue(recorder.totalDroppedFrames > 0L)
    }

    @Test
    fun pcmRecorder_epipeHandledCleanlyWithoutBlocking() {
        val router = FakeAsrRouter()
        val pipeErrors = CopyOnWriteArrayList<Triple<Long, Long, String>>()
        val pipeClosed = AtomicInteger(0)

        val brokenPipe = object : PcmSinkPipe {
            override fun write(buffer: ByteArray, offset: Int, length: Int) {
                throw IOException("write failed: EPIPE (Broken pipe)")
            }

            override fun flush() {}

            override fun close() {
                pipeClosed.incrementAndGet()
            }
        }

        val fakeSource = object : PcmAudioSource {
            override fun startRecording() {}
            override fun read(buffer: ByteArray, offset: Int, length: Int): Int {
                Thread.sleep(5L)
                buffer[offset] = 1
                buffer[offset + 1] = 2
                return 2
            }

            override fun stopRecording() {}
            override fun close() {}
        }

        val recorder = ImePcmRecorder(
            asrRouter = router,
            audioSourceFactory = { fakeSource },
            onPipeError = { vId, cId, reason -> pipeErrors.add(Triple(vId, cId, reason)) },
        )
        val handle = AsrSessionHandle(
            route = EffectiveRouteInfo(
                scene = com.typeneo.contracts.AiScene.ONLINE_ASR,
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

        recorder.start(voiceTxnId = 11L, captureId = 22L, handle = handle, sinkPipeOverride = brokenPipe)
        Thread.sleep(100L)
        recorder.stop(joinTimeoutMs = 500L)

        assertTrue(pipeErrors.isNotEmpty())
        assertEquals("PIPE_EPIPE", pipeErrors.first().third)
        assertTrue(pipeClosed.get() >= 1)
    }

    // ==================== 3. VoiceOrbGeometry, Language Sync, Compact Fallback & Insets ====================

    @Test
    fun voiceOrbGeometry_closestCenter_cancelPriority_andLeaveZone() {
        val geom = VoiceOrbGeometry.buildLayout(
            widthPx = 360f,
            heightPx = 640f,
            density = 1f,
            leftLang = "EN",
            rightLang = "JA",
        )
        assertFalse(geom.layout.isCompactBar)
        assertEquals(3, geom.layout.orbs.size)
        assertTrue(geom.layout.orbs.none { it.action == VoiceOrbAction.CANCEL })

        // Exact center of every orb selects that exact orb.
        for (orb in geom.layout.orbs) {
            assertEquals(orb.action, geom.hitTestAction(orb.cx, orb.cy))
        }

        // Leaving active zone always selects CANCEL with leftZone = true.
        val outside = geom.hitTest(180f, 10f)
        assertEquals(VoiceOrbAction.CANCEL, outside.action)
        assertTrue(outside.leftZone)
    }

    @Test
    fun voiceOrbGeometry_dynamicLanguageLabelsAndHints_fromPrefs() {
        val prefs = TypeNeoPrefs(voiceLeftLang = "KR", voiceRightLang = "FR")
        val geom = VoiceOrbGeometry.buildLayout(
            widthPx = 360f,
            heightPx = 640f,
            density = 1f,
            leftLang = prefs.voiceLeftLang,
            rightLang = prefs.voiceRightLang,
        )
        val leftOrb = geom.layout.orbs.first { it.action == VoiceOrbAction.TRANSLATE_LEFT }
        val rightOrb = geom.layout.orbs.first { it.action == VoiceOrbAction.TRANSLATE_RIGHT }
        assertEquals("KR", leftOrb.mainLabel)
        assertEquals("译韩语", leftOrb.subLabel)
        assertEquals("FR", rightOrb.mainLabel)
        assertEquals("译法语", rightOrb.subLabel)

        val defaultRight = VoiceLanguageMeta.resolve(TypeNeoPrefs().voiceRightLang)
        assertEquals("日", defaultRight.mainLabel)
        assertEquals("译日语", defaultRight.subLabel)

        val hint = VoiceLanguageMeta.hintFor(
            action = VoiceOrbAction.TRANSLATE_LEFT,
            leftZone = false,
            partialCharCount = 5,
            leftLang = prefs.voiceLeftLang,
            rightLang = prefs.voiceRightLang,
        )
        assertTrue(hint.contains("韩语"))
    }

    @Test
    fun voiceOrbGeometry_splitScreenShortHeight_usesCompactBarFallback() {
        val geom = VoiceOrbGeometry.buildLayout(
            widthPx = 500f,
            heightPx = 200f,
            density = 1f,
            leftLang = "EN",
            rightLang = "JA",
        )
        assertTrue(geom.layout.isCompactBar)
        assertEquals(3, geom.layout.orbs.size)
        assertTrue(geom.layout.orbs.none { it.action == VoiceOrbAction.CANCEL })
        // All 3 compact orbs share the exact horizontal midline and remain hittable.
        for (orb in geom.layout.orbs) {
            assertEquals(100f, orb.cy, 0.01f)
            assertEquals(orb.action, geom.hitTestAction(orb.cx, orb.cy))
        }
    }

    @Test
    fun voiceInsetsHelper_fixesTopInsetsAndTogglesTouchableRegion() {
        val closed = VoiceInsetsHelper.compute(
            windowWidth = 1080,
            windowHeight = 2400,
            keyboardHeight = 800,
            overlayOpen = false,
        )
        val open = VoiceInsetsHelper.compute(
            windowWidth = 1080,
            windowHeight = 2400,
            keyboardHeight = 800,
            overlayOpen = true,
        )

        // contentTopInsets / visibleTopInsets stay fixed at keyboard top (1600) to prevent resize jitter.
        assertEquals(1600, closed.contentTopInsets)
        assertEquals(1600, closed.visibleTopInsets)
        assertEquals(1600, open.contentTopInsets)
        assertEquals(1600, open.visibleTopInsets)

        // touchableRegion toggles between keyboard bounds and full overlay bounds.
        assertEquals(VoiceRect(0, 1600, 1080, 2400), closed.touchableBounds)
        assertEquals(VoiceRect(0, 0, 1080, 2400), open.touchableBounds)
    }

    @Test
    fun voiceInsetsHelper_fullImeColumnHeightPreventsHostEditorDropUnderOverlay() {
        // When onComputeInsets passes the FULL IME panel height (columnView = pySlot + topBar + keys),
        // top insets stay strictly at 0 (top edge of IME window), leaving 0px overlap with live text!
        val fullIme = VoiceInsetsHelper.compute(
            windowWidth = 1080,
            windowHeight = 960,
            keyboardHeight = 960,
            overlayOpen = true,
        )
        assertEquals(0, fullIme.contentTopInsets)
        assertEquals(0, fullIme.visibleTopInsets)
        assertEquals(VoiceRect(0, 0, 1080, 960), fullIme.touchableBounds)
    }

    @Test
    fun voiceOrbGeometry_bubbleBottomMarginClearsArcAndCompactBarAt340dp() {
        val fullMargin = VoiceOrbGeometry.bubbleBottomMarginDp(isCompact = false)
        assertEquals(
            VoiceOrbGeometry.DEFAULT_ARC_HEIGHT_DP + VoiceOrbGeometry.DEFAULT_RELEASE_PAD_HEIGHT_DP,
            fullMargin,
            0.01f,
        )
        // At minimum expanded overlay height (340dp), bubble sits strictly above all 3 orbs.
        val overlayHeightDp = 340f
        val bubbleBottomY = overlayHeightDp - fullMargin
        val geom = VoiceOrbGeometry.buildLayout(
            widthPx = 360f,
            heightPx = overlayHeightDp,
            density = 1f,
        )
        assertFalse(geom.layout.isCompactBar)
        assertTrue("expected >= 100dp headroom for bubble + hint above arc", bubbleBottomY >= 100f)
        for (orb in geom.layout.orbs) {
            assertTrue("orb ${orb.action} top overlaps bubble region", orb.cy - 36f >= bubbleBottomY)
        }
        assertTrue(VoiceOrbGeometry.bubbleBottomMarginDp(isCompact = true) >= 64f)
    }

    @Test
    fun interruptingPriorSession_staleOnTerminalDoesNotStopOrHideNewSession() {
        val dispatcher = FakeDispatcher(sessionId = 77L)
        val router = FakeAsrRouter()
        val observedTerminals = mutableListOf<VoiceTerminalEvent>()
        val observedCurrentTxnIds = mutableListOf<Long?>()
        var stopCalls = 0
        var hideCalls = 0
        lateinit var controller: VoiceSessionController

        // Execute the exact guard from TypeNeoImeServiceDelegate synchronously inside onTerminal
        // (matching Dispatchers.Main.immediate on Android's main thread).
        val observer = object : VoiceSessionObserver {
            override fun onTerminal(event: VoiceTerminalEvent) {
                observedTerminals.add(event)
                val activeTxn = controller.currentTxn
                observedCurrentTxnIds.add(activeTxn?.voiceTxnId)
                if (activeTxn == null || activeTxn.voiceTxnId == event.voiceTxnId) {
                    stopCalls++
                    hideCalls++
                }
            }
        }
        controller = VoiceSessionController(dispatcher, router, observer, FakeScheduler())

        val txn1 = controller.startVoiceSession()
        val txn2 = controller.startVoiceSession()

        assertFalse(txn2.isTerminated)
        assertNotEquals(txn1.voiceTxnId, txn2.voiceTxnId)
        assertEquals(txn2.voiceTxnId, controller.currentTxn?.voiceTxnId)
        assertEquals(1, observedTerminals.size)

        val staleEvent = observedTerminals.single()
        assertEquals(VoiceTerminalState.INTERRUPTED, staleEvent.terminalState)
        assertEquals(txn1.voiceTxnId, staleEvent.voiceTxnId)
        // At the exact instant onTerminal(txn1) fired synchronously, currentTxn was ALREADY txn2.
        assertEquals(txn2.voiceTxnId, observedCurrentTxnIds.single())
        assertNotEquals(observedCurrentTxnIds.single(), staleEvent.voiceTxnId)

        // Prior interrupted event MUST NOT stop/hide txn2, whether handled synchronously or deferred.
        assertEquals(0, stopCalls)
        assertEquals(0, hideCalls)

        // Cancelling the active txn2 MUST stop/hide txn2.
        controller.cancel("USER_CANCEL")
        assertEquals(2, observedTerminals.size)
        assertEquals(txn2.voiceTxnId, observedTerminals.last().voiceTxnId)
        assertEquals(txn2.voiceTxnId, observedCurrentTxnIds.last())
        assertEquals(1, stopCalls)
        assertEquals(1, hideCalls)
    }

    @Test
    fun nonComposingCommit_survivesBenignEditVersionDrift_butInterruptsOnManualEdit() {
        val dispatcher = FakeDispatcher(sessionId = 50L, editVersion = 1L, supportsComposing = false)
        val router = FakeAsrRouter()
        val observer = RecordingObserver()
        val controller = VoiceSessionController(dispatcher, router, observer, FakeScheduler())

        // Case 1: benign editVersion drift in same target & session still commits once.
        val txn1 = controller.startVoiceSession()
        controller.finishRecording(VoicePostAction.DIRECT_RAW)
        dispatcher.editVersion += 2 // benign echo drift, no manual edit callback
        router.lastListener!!.onFinal(txn1.voiceTxnId, txn1.captureId, "测试语音上屏", 100L)

        val ev1 = observer.terminals.last()
        assertEquals(VoiceTerminalState.COMMITTED, ev1.terminalState)
        assertEquals("测试语音上屏", ev1.committedText)
        assertEquals(listOf("测试语音上屏"), dispatcher.committedTexts)

        // Case 2: real manual edit immediately interrupts and never commits.
        val txn2 = controller.startVoiceSession()
        controller.finishRecording(VoicePostAction.DIRECT_RAW)
        controller.onExternalOrManualEdit(InputTarget.HOST_EDITOR, "manual_key")
        router.lastListener!!.onFinal(txn2.voiceTxnId, txn2.captureId, "不应写入", 200L)

        val ev2 = observer.terminals.last()
        assertEquals(VoiceTerminalState.INTERRUPTED, ev2.terminalState)
        assertNull(ev2.committedText)
        assertEquals(listOf("测试语音上屏"), dispatcher.committedTexts)
    }

    @Test
    fun voiceOrbGeometry_rendersArcAt260dp_andCompactBarAt200dp() {
        val arcGeom = VoiceOrbGeometry.buildLayout(
            widthPx = 360f,
            heightPx = 260f,
            density = 1f,
            leftLang = "EN",
            rightLang = "JA",
        )
        assertFalse("260dp overlay must render 3-orb arc", arcGeom.layout.isCompactBar)
        assertEquals(3, arcGeom.layout.orbs.size)
        assertTrue(arcGeom.layout.orbs.none { it.action == VoiceOrbAction.CANCEL })
        for (orb in arcGeom.layout.orbs) {
            assertEquals(orb.action, arcGeom.hitTestAction(orb.cx, orb.cy))
        }

        val compactGeom = VoiceOrbGeometry.buildLayout(
            widthPx = 360f,
            heightPx = 200f,
            density = 1f,
            leftLang = "EN",
            rightLang = "JA",
        )
        assertTrue("200dp overlay must fall back to compact bar", compactGeom.layout.isCompactBar)
        assertEquals(3, compactGeom.layout.orbs.size)
        assertTrue(compactGeom.layout.orbs.none { it.action == VoiceOrbAction.CANCEL })
    }

    @Test
    fun voiceOrbGeometry_dockedKeyboardHeightsStayWithinBoundsAndCompactInLandscape() {
        val densities = listOf(1f, 3f)
        val orbHalfDp = VoiceOrbGeometry.ORB_DIAMETER_DP / 2f
        val compactHalfDp = VoiceOrbGeometry.COMPACT_ORB_HEIGHT_DP / 2f

        for (density in densities) {
            val widthPx = 393f * density
            for (heightDp in listOf(250f, 253f, 260f, 268f, 280f)) {
                val heightPx = heightDp * density
                val geom = VoiceOrbGeometry.buildLayout(
                    widthPx = widthPx,
                    heightPx = heightPx,
                    density = density,
                    leftLang = "EN",
                    rightLang = "JA",
                )
                assertFalse("${heightDp}dp should use 3-orb arc layout", geom.layout.isCompactBar)
                assertEquals(3, geom.layout.orbs.size)
                val releasePadTop = heightPx - VoiceOrbGeometry.DEFAULT_RELEASE_PAD_HEIGHT_DP * density
                for (orb in geom.layout.orbs) {
                    val topEdge = orb.cy - orbHalfDp * density
                    val bottomEdge = orb.cy + orbHalfDp * density
                    assertTrue(
                        "Orb ${orb.action} top edge ($topEdge) must be >= 0 at ${heightDp}dp (d=$density)",
                        topEdge >= 0f,
                    )
                    assertTrue(
                        "Orb ${orb.action} bottom edge ($bottomEdge) must be <= $heightPx at ${heightDp}dp (d=$density)",
                        bottomEdge <= heightPx,
                    )
                    assertTrue(
                        "Orb ${orb.action} bottom edge ($bottomEdge) must clear release pad ($releasePadTop) at ${heightDp}dp (d=$density)",
                        bottomEdge <= releasePadTop,
                    )
                    assertEquals(orb.action, geom.hitTestAction(orb.cx, orb.cy))
                }
            }

            for (shortHeightDp in listOf(110f, 160f, 197f, 200f, 225f, 229f)) {
                val heightPx = shortHeightDp * density
                val geom = VoiceOrbGeometry.buildLayout(
                    widthPx = widthPx,
                    heightPx = heightPx,
                    density = density,
                    leftLang = "EN",
                    rightLang = "JA",
                )
                assertTrue("${shortHeightDp}dp (<230dp) must switch to compact bar", geom.layout.isCompactBar)
                assertEquals(3, geom.layout.orbs.size)
                for (orb in geom.layout.orbs) {
                    val topEdge = orb.cy - compactHalfDp * density
                    val bottomEdge = orb.cy + compactHalfDp * density
                    assertEquals(heightPx * 0.5f, orb.cy, 0.01f)
                    assertTrue(
                        "Compact orb ${orb.action} top edge ($topEdge) must be >= 0 at ${shortHeightDp}dp (d=$density)",
                        topEdge >= 0f,
                    )
                    assertTrue(
                        "Compact orb ${orb.action} bottom edge ($bottomEdge) must be <= $heightPx at ${shortHeightDp}dp (d=$density)",
                        bottomEdge <= heightPx,
                    )
                    assertEquals(orb.action, geom.hitTestAction(orb.cx, orb.cy))
                }
            }
        }
    }

    @Test
    fun voiceOrbGeometry_orbHitTakesPriorityOverTopActiveZoneBoundary() {
        val geom = VoiceOrbGeometry.buildLayout(
            widthPx = 360f,
            heightPx = 260f,
            density = 1f,
            leftLang = "EN",
            rightLang = "JA",
            arcTopPx = 30f,
            arcHeightPx = 120f,
            activeZoneTopPx = 60f, // Intentionally BELOW top edge of POLISH orb!
        )
        val polishOrb = geom.layout.orbs.first { it.action == VoiceOrbAction.POLISH }
        // Point slightly above activeZone.top (y = 50f < 60f) yet still inside POLISH hitRadius
        val hitY = 50f
        assertTrue("hitY must be outside activeZone.top for this regression test", hitY < geom.layout.activeZone.top)
        val res = geom.hitTest(polishOrb.cx, hitY)
        assertEquals(VoiceOrbAction.POLISH, res.action)
        assertFalse("Hitting an orb near top must NOT trigger leftZone CANCEL", res.leftZone)
    }

    @Test
    fun pcmRecorder_skipsStartupFramesAndBoostsQuietSpeechInWhisperMode() {
        val router = FakeAsrRouter()
        val captured = ByteArrayOutputStream()
        val fakePipe = object : PcmSinkPipe {
            override fun write(buffer: ByteArray, offset: Int, length: Int) {
                synchronized(captured) { captured.write(buffer, offset, length) }
            }
            override fun flush() {}
            override fun close() {}
        }

        // First two reads happen at t=0ms and t=30ms (dropped by skipStartupMs=60ms);
        // third read happens at t=80ms (kept and boosted 3.8x: 1000 -> 3800).
        val timestamps = longArrayOf(0L, 0L, 30L, 80L)
        val tsIndex = AtomicInteger(0)
        val readIndex = AtomicInteger(0)
        val fakeSource = object : PcmAudioSource {
            override fun startRecording() {}
            override fun read(buffer: ByteArray, offset: Int, length: Int): Int {
                val idx = readIndex.getAndIncrement()
                if (idx >= 3) return -1
                val amp = if (idx < 2) 20_000 else 1_000
                var pos = offset
                while (pos + 1 < offset + 4) {
                    buffer[pos] = (amp and 0xFF).toByte()
                    buffer[pos + 1] = ((amp shr 8) and 0xFF).toByte()
                    pos += 2
                }
                return 4
            }
            override fun stopRecording() {}
            override fun close() {}
        }

        val recorder = ImePcmRecorder(
            asrRouter = router,
            audioSourceFactory = { fakeSource },
            readChunkBytes = 4,
            skipStartupMs = 60L,
            whisperModeProvider = { true },
            monotonicClockMs = {
                val i = tsIndex.getAndIncrement().coerceAtMost(timestamps.lastIndex)
                timestamps[i]
            },
        )
        val handle = AsrSessionHandle(
            route = EffectiveRouteInfo(
                scene = com.typeneo.contracts.AiScene.ONLINE_ASR,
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

        assertTrue(recorder.start(voiceTxnId = 99L, captureId = 88L, handle = handle, sinkPipeOverride = fakePipe))
        Thread.sleep(150L)
        recorder.stop(joinTimeoutMs = 1_000L)

        val out = synchronized(captured) { captured.toByteArray() }
        assertEquals("Only the post-startup frame should remain", 4, out.size)
        val s0 = ((out[1].toInt() shl 8) or (out[0].toInt() and 0xFF)).toShort().toInt()
        assertEquals("Quiet frame must be boosted by 3.8x in whisper mode", 3_800, s0)
    }
}
