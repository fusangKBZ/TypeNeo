package com.typeneo.ime

import android.text.InputType
import android.view.inputmethod.EditorInfo
import com.typeneo.contracts.GraphemeCount
import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.RangeConfidence
import com.typeneo.contracts.ScopedRead
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.contracts.Utf16Range
import com.typeneo.contracts.WriteResult
import com.typeneo.di.PolicySynthesizer
import com.typeneo.ime.guard.EditorConnectionPort
import com.typeneo.ime.guard.EditorGuard
import com.typeneo.ime.guard.GraphemeStepper
import com.typeneo.ime.guard.ReconciledCommitEvent
import com.typeneo.ime.keyboard.BackspaceGestureController
import com.typeneo.ime.keyboard.EnShiftState
import com.typeneo.ime.keyboard.ShiftStateController
import com.typeneo.ime.keyboard.SpaceGestureController
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class EditorGuardAndShiftTest {

    private val policySynth = PolicySynthesizer()

    private class FakeConnection(initialText: String = "") : EditorConnectionPort {
        var buffer: StringBuilder = StringBuilder(initialText)
        var selStart: Int = buffer.length
        var selEnd: Int = buffer.length
        var getTextBeforeCalls = 0
        var getSelectedTextCalls = 0
        var sendBackspaceCalls = 0
        var lastDeletedSurroundingBefore = 0

        override fun commitText(text: CharSequence, newCursorPosition: Int): Boolean {
            val s = minOf(selStart, selEnd).coerceIn(0, buffer.length)
            val e = maxOf(selStart, selEnd).coerceIn(s, buffer.length)
            buffer.replace(s, e, text.toString())
            val pos = s + text.length
            selStart = pos
            selEnd = pos
            return true
        }

        override fun setComposingText(text: CharSequence, newCursorPosition: Int): Boolean = true
        override fun finishComposingText(): Boolean = true

        override fun deleteSurroundingText(beforeLength: Int, afterLength: Int): Boolean {
            lastDeletedSurroundingBefore = beforeLength
            val start = (selStart - beforeLength).coerceAtLeast(0)
            buffer.delete(start, selStart)
            selStart = start
            selEnd = start
            return true
        }

        override fun sendBackspaceKeyEvent(): Boolean {
            sendBackspaceCalls++
            return true
        }

        override fun sendMoveCursorKeyEvent(delta: Int, extendSelection: Boolean): Boolean = true

        override fun setSelection(start: Int, end: Int): Boolean {
            selStart = start.coerceIn(0, buffer.length)
            selEnd = end.coerceIn(0, buffer.length)
            return true
        }

        override fun getTextBeforeCursor(maxChars: Int, flags: Int): CharSequence {
            getTextBeforeCalls++
            val end = minOf(selStart, selEnd).coerceIn(0, buffer.length)
            val start = (end - maxChars).coerceAtLeast(0)
            return buffer.substring(start, end)
        }

        override fun getTextAfterCursor(maxChars: Int, flags: Int): CharSequence {
            val start = maxOf(selStart, selEnd).coerceIn(0, buffer.length)
            val end = (start + maxChars).coerceAtMost(buffer.length)
            return buffer.substring(start, end)
        }

        override fun getSelectedText(flags: Int): CharSequence {
            getSelectedTextCalls++
            val s = minOf(selStart, selEnd).coerceIn(0, buffer.length)
            val e = maxOf(selStart, selEnd).coerceIn(s, buffer.length)
            return buffer.substring(s, e)
        }

        override fun getCursorCapsMode(reqModes: Int): Int = InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
        override fun performEditorAction(editorAction: Int): Boolean = true
    }

    @Test
    fun graphemeDeletionHandlesZwjEmojiAndFlag() {
        val family = "👨\u200D👩\u200D👧\u200D👦"
        val flag = "\uD83C\uDDFA\uD83C\uDDF8" // US flag
        assertEquals(1, GraphemeStepper.countGraphemes(family))
        assertEquals(1, GraphemeStepper.countGraphemes(flag))

        val normalPolicy = policySynth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        val conn = FakeConnection("hi$flag$family")
        val guard = EditorGuard(normalPolicy, clockMs = { 10L })
        guard.attachHost(
            sessionId = 1L,
            editorInfo = null,
            connection = conn,
            policy = normalPolicy,
            initialSelection = Utf16Range(conn.buffer.length, conn.buffer.length),
        )

        // Delete ZWJ family emoji in a single Grapheme delete!
        val out1 = guard.deleteGraphemesBefore(InputTarget.HOST_EDITOR, GraphemeCount(1))
        assertEquals(WriteResult.COMMITTED, out1.result)
        assertEquals(family.length, conn.lastDeletedSurroundingBefore)
        assertEquals("hi$flag", conn.buffer.toString())

        // Delete flag emoji in a single Grapheme delete!
        val out2 = guard.deleteGraphemesBefore(InputTarget.HOST_EDITOR, GraphemeCount(1))
        assertEquals(WriteResult.COMMITTED, out2.result)
        assertEquals(flag.length, conn.lastDeletedSurroundingBefore)
        assertEquals("hi", conn.buffer.toString())
    }

    @Test
    fun passwordBoxZeroContextReadOnBackspace() {
        val pwPolicy = policySynth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        assertFalse(pwPolicy.allowContextRead)

        val conn = FakeConnection("secret123")
        val guard = EditorGuard(pwPolicy, clockMs = { 20L })
        guard.attachHost(1L, null, conn, pwPolicy, Utf16Range(9, 9))

        val out = guard.deleteGraphemesBefore(InputTarget.HOST_EDITOR, GraphemeCount(1))
        assertEquals(WriteResult.COMMITTED, out.result)
        assertEquals("Password box MUST use safe KEYCODE_DEL", 1, conn.sendBackspaceCalls)
        assertEquals("Password box MUST NEVER call getTextBeforeCursor!", 0, conn.getTextBeforeCalls)
        assertEquals("Password box MUST NEVER call getSelectedText!", 0, conn.getSelectedTextCalls)
    }

    @Test
    fun reversedSelectionReplaceUsesMinSelStartSelEnd() {
        val normalPolicy = policySynth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        val conn = FakeConnection("0123456789")
        // Reversed selection [8, 3) -> normalized start = 3
        conn.selStart = 8
        conn.selEnd = 3
        val guard = EditorGuard(normalPolicy, clockMs = { 30L })
        guard.attachHost(1L, null, conn, normalPolicy, EditorGuard.normalizeRange(8, 3))

        val out = guard.commitText(InputTarget.HOST_EDITOR, "你好", 1)
        assertEquals(WriteResult.COMMITTED, out.result)
        assertEquals(RangeConfidence.OPTIMISTIC, out.rangeConfidence)
        assertEquals(Utf16Range(3, 5), out.writtenRange)
        assertEquals("012你好89", conn.buffer.toString())
    }

    @Test
    fun coalescedOnUpdateSelectionReconcilesPriorOptimisticCommitsAndHandlesMismatch() {
        val normalPolicy = policySynth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        val events = mutableListOf<ReconciledCommitEvent>()
        val conn = FakeConnection("")
        val guard = EditorGuard(normalPolicy, clockMs = { 100L }, onReconciledListener = { events.add(it) })
        guard.attachHost(1L, null, conn, normalPolicy, Utf16Range(0, 0))

        // Commit 1: "你好" [0, 2)
        val o1 = guard.commitText(InputTarget.HOST_EDITOR, "你好", 1)
        guard.registerOptimisticCommit(commitId = 10L, InputTarget.HOST_EDITOR, o1)
        // Commit 2: "世界" [2, 4)
        val o2 = guard.commitText(InputTarget.HOST_EDITOR, "世界", 1)
        guard.registerOptimisticCommit(commitId = 11L, InputTarget.HOST_EDITOR, o2)
        assertEquals(2, guard.pendingOptimisticCount())

        // Host coalesces both callbacks into one onUpdateSelection(..., 4, 4)!
        guard.onUpdateSelection(0, 0, 4, 4)
        assertEquals(0, guard.pendingOptimisticCount())
        assertEquals(1, events.size)
        assertEquals(11L, events[0].upToCommitId)
        assertEquals(RangeConfidence.VERIFIED, events[0].confidence)
        assertTrue(events[0].upgradePriorOptimistic)
        assertEquals(Utf16Range(2, 4), events[0].verifiedRange)

        // Commit 3: "!" [4, 5), then host jumps to invalid -1 -> UNKNOWN!
        val o3 = guard.commitText(InputTarget.HOST_EDITOR, "!", 1)
        guard.registerOptimisticCommit(commitId = 12L, InputTarget.HOST_EDITOR, o3)
        guard.onUpdateSelection(4, 4, -1, -1)
        assertEquals(RangeConfidence.UNKNOWN, events.last().confidence)
        assertEquals(12L, events.last().upToCommitId)
    }

    @Test
    fun getDraftWithScopeEnforcesMaxDraftReadCharsCap() {
        val normalPolicy = policySynth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        val bigText = "a".repeat(InputActionDispatcher.MAX_DRAFT_READ_CHARS + 500)
        val conn = FakeConnection(bigText)
        val guard = EditorGuard(normalPolicy)
        guard.attachHost(1L, null, conn, normalPolicy, Utf16Range(bigText.length, bigText.length))

        val read = guard.getDraftWithScope(InputTarget.HOST_EDITOR)
        assertTrue("Over-limit draft must return PartialSnippet", read is ScopedRead.PartialSnippet)
    }

    @Test
    fun shiftStateMachineDoubleTapLongPressResetAndAutoCaps() {
        var now = 1000L
        val shift = ShiftStateController(clockMs = { now })

        // Single tap -> SHIFT_ONCE
        shift.onShiftDown()
        assertEquals(EnShiftState.SHIFT_ONCE, shift.onShiftUp())

        // Double tap within < 380 ms -> CAPS_LOCK
        now = 1250L
        shift.onShiftDown()
        assertEquals(EnShiftState.CAPS_LOCK, shift.onShiftUp())
        assertEquals(0L, shift.lastShiftTapMs)

        // Release CAPS_LOCK -> LOWER and reset lastShiftTapMs = 0
        now = 1400L
        shift.onShiftDown()
        assertEquals(EnShiftState.LOWER, shift.onShiftUp())
        assertEquals(0L, shift.lastShiftTapMs)

        // Slow second tap (>= 380 ms) stays LOWER (not CAPS_LOCK)
        now = 1500L
        shift.onShiftDown()
        assertEquals(EnShiftState.SHIFT_ONCE, shift.onShiftUp())
        now = 1900L
        shift.onShiftDown()
        assertEquals(EnShiftState.LOWER, shift.onShiftUp())

        // Non-Shift key resets lastShiftTapMs = 0
        shift.onNonShiftKeyPressed()
        assertEquals(0L, shift.lastShiftTapMs)

        // Long press (>= 350 ms) -> CAPS_LOCK
        shift.onShiftDown()
        assertEquals(EnShiftState.CAPS_LOCK, shift.onShiftLongPress())
        assertEquals(EnShiftState.CAPS_LOCK, shift.onShiftUp())

        // Box switch resets everything
        shift.onBoxSwitched()
        assertEquals(EnShiftState.LOWER, shift.state)
        assertEquals(0L, shift.lastShiftTapMs)

        // Auto-caps honors policy.allowAutoCaps
        val pwPolicy = policySynth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD },
            TypeNeoPrefs(autoCapsOn = true),
            hostSupportsComposing = true,
        )
        shift.applyAutoCaps(pwPolicy, InputType.TYPE_TEXT_FLAG_CAP_SENTENCES)
        assertEquals(EnShiftState.LOWER, shift.state)

        val normalPolicy = policySynth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT },
            TypeNeoPrefs(autoCapsOn = true),
            hostSupportsComposing = true,
        )
        shift.applyAutoCaps(normalPolicy, InputType.TYPE_TEXT_FLAG_CAP_SENTENCES)
        assertEquals(EnShiftState.SHIFT_ONCE, shift.state)
    }

    @Test
    fun backspaceSingleTerminalAndSpaceMutualExclusion() {
        var composing = true
        var taps = 0
        var clears = 0
        var undos = 0
        var blocked = 0
        val bs = BackspaceGestureController(
            leftClearPx = 28f,
            rightCancelPx = 10f,
            isComposingProvider = { composing },
            onBackspaceTap = { taps++ },
            onClearComposing = { clears++ },
            onUndoClear = { undos++ },
            onIdleLeftSwipeBlocked = { blocked++ },
        )

        // Left swipe clears composing, right swipe cancels & restores, release does NOT single-tap!
        bs.onDown(100f)
        bs.onMove(60f)
        bs.onMove(120f)
        bs.onUp()
        assertEquals(1, clears)
        assertEquals(1, undos)
        assertEquals(0, taps)

        // Idle left swipe MUST be blocked and NEVER trigger bulk draft deletion
        composing = false
        bs.onDown(100f)
        bs.onMove(50f)
        bs.onUp()
        assertEquals(1, blocked)
        assertEquals(0, taps)

        // Space gesture mutual exclusion
        var spaceTaps = 0
        var cursorSteps = 0
        var voiceStarts = 0
        val space = SpaceGestureController(
            swipeSlopPx = 12f,
            cursorStepPx = 12f,
            allowVoiceProvider = { true },
            isComposingProvider = { false },
            onSpaceTap = { spaceTaps++ },
            onCursorSwipe = { cursorSteps += it },
            onVoiceStart = { voiceStarts++ },
            onVoiceMove = { _, _ -> },
            onVoiceEnd = {},
        )
        space.onDown(100f)
        space.onMove(136f, 136f, 0f)
        assertFalse("Long-press voice must not fire while swiping", space.onLongPressTimeout())
        space.onUp()
        assertEquals(3, cursorSteps)
        assertEquals(0, spaceTaps)
        assertEquals(0, voiceStarts)

        // Swipe-up clear-all preview arms & commits on release without single tap; drag-back cancels!
        var previewStates = mutableListOf<Boolean>()
        var clearAllCalls = 0
        var bsTaps2 = 0
        val bs2 = BackspaceGestureController(
            leftClearPx = 28f,
            rightCancelPx = 10f,
            upClearAllPx = 40f,
            isComposingProvider = { false },
            onBackspaceTap = { bsTaps2++ },
            onClearComposing = {},
            onUndoClear = {},
            onIdleLeftSwipeBlocked = {},
            onClearAllPreviewChanged = { previewStates.add(it) },
            onClearAllHostText = { clearAllCalls++ },
        )
        bs2.onDown(100f, 100f)
        bs2.onMove(100f, 40f) // dy = -60 -> armed
        bs2.onUp()
        assertEquals(1, clearAllCalls)
        assertEquals(0, bsTaps2)
        assertEquals(listOf(true, false), previewStates)

        // Dragging back down disarms and fires single tap? Wait: returns to NONE so drag back cancels clear-all!
        previewStates.clear()
        bs2.onDown(100f, 100f)
        bs2.onMove(100f, 40f)
        bs2.onMove(100f, 95f)
        bs2.onCancel()
        assertEquals(1, clearAllCalls)
        assertEquals(0, bsTaps2)

        // Long-press repeat tick suppresses extra tap on ACTION_UP
        bs2.onDown(100f, 100f)
        assertTrue(bs2.onRepeatTick())
        assertTrue(bs2.onRepeatTick())
        bs2.onUp()
        assertEquals(2, bsTaps2)
    }

    @Test
    fun editorGuardSetSelectionReplaceFullTextSelectAllAndCursorHelpers() {
        val normalPolicy = policySynth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        val pwPolicy = policySynth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        val conn = FakeConnection("旧文本草稿")
        var verticalCalls = mutableListOf<Pair<Boolean, Boolean>>()
        var boundaryCalls = mutableListOf<Pair<Boolean, Boolean>>()
        var contextActions = mutableListOf<Int>()
        var contextReadCalls = 0
        val wrapped = object : EditorConnectionPort by conn {
            override fun getTextBeforeCursor(n: Int, flags: Int): CharSequence? {
                contextReadCalls++
                return conn.getTextBeforeCursor(n, flags)
            }

            override fun getTextAfterCursor(n: Int, flags: Int): CharSequence? {
                contextReadCalls++
                return conn.getTextAfterCursor(n, flags)
            }

            override fun getSelectedText(flags: Int): CharSequence? {
                contextReadCalls++
                return conn.getSelectedText(flags)
            }

            override fun sendVerticalCursorKeyEvent(down: Boolean, extendSelection: Boolean): Boolean {
                verticalCalls.add(down to extendSelection)
                return true
            }

            override fun sendBoundaryCursorKeyEvent(toEnd: Boolean, extendSelection: Boolean): Boolean {
                boundaryCalls.add(toEnd to extendSelection)
                return true
            }

            override fun performContextMenuAction(actionId: Int): Boolean {
                contextActions.add(actionId)
                return actionId == android.R.id.selectAll ||
                    actionId == android.R.id.copy ||
                    actionId == android.R.id.cut
            }
        }
        val askBuf = com.typeneo.ime.panels.InMemoryAskBuffer()
        askBuf.commitText("问AI草稿")
        var editEvents = 0
        val guard = EditorGuard(
            initialPolicy = normalPolicy,
            onExternalEditListener = { _, _ -> editEvents++ },
        )
        guard.attachHost(sessionId = 1L, editorInfo = null, connection = wrapped, policy = normalPolicy)
        guard.attachAsk(sessionId = 2L, buffer = askBuf, policy = normalPolicy)

        // ASK_PANEL setSelection(0, len) MUST actually select 0..len (not collapse to end!)
        assertTrue(guard.setSelection(InputTarget.ASK_PANEL, 0, 5))
        assertEquals(Utf16Range(0, 5), askBuf.currentSelection())
        assertEquals(WriteResult.COMMITTED, guard.commitText(InputTarget.ASK_PANEL, "替换成功", 1).result)
        assertEquals("替换成功", askBuf.currentText())

        // ASK_PANEL setSelection collapsed to offset 0 inserts at start
        assertTrue(guard.setSelection(InputTarget.ASK_PANEL, 0, 0))
        assertEquals(Utf16Range(0, 0), askBuf.currentSelection())

        // HOST_EDITOR replaceFullText replaces entire draft rather than appending
        val outcome = guard.replaceFullText(InputTarget.HOST_EDITOR, "新全文内容")
        assertEquals(WriteResult.COMMITTED, outcome.result)
        assertEquals("新全文内容", conn.buffer.toString())

        // HOST_EDITOR selectAll updates hostSelection when performContextMenuAction succeeds
        assertTrue(guard.selectAll(InputTarget.HOST_EDITOR))
        assertEquals(listOf(android.R.id.selectAll), contextActions)
        assertEquals(Utf16Range(0, 5), guard.snapshot(InputTarget.HOST_EDITOR).selection)

        // Vertical & boundary cursor helpers forward extendSelection cleanly
        assertTrue(guard.moveCursorVertically(InputTarget.HOST_EDITOR, down = false, extendSelection = true))
        assertTrue(guard.moveCursorToBoundary(InputTarget.HOST_EDITOR, toEnd = true, extendSelection = false))
        assertEquals(listOf(false to true), verticalCalls)
        assertEquals(listOf(true to false), boundaryCalls)

        // Password box allows context-menu selectAll/copy/cut without reading password text
        guard.updatePolicy(InputTarget.HOST_EDITOR, pwPolicy)
        contextActions.clear()
        val readsBefore = contextReadCalls
        assertTrue(guard.selectAll(InputTarget.HOST_EDITOR))
        assertTrue(guard.performContextCopy(InputTarget.HOST_EDITOR))
        assertTrue(guard.performContextCut(InputTarget.HOST_EDITOR))
        assertEquals(listOf(android.R.id.selectAll, android.R.id.copy, android.R.id.cut), contextActions)
        assertEquals(readsBefore, contextReadCalls)
        assertFalse(guard.performContextCopy(InputTarget.ASK_PANEL))
        assertFalse(guard.performContextCut(InputTarget.ASK_PANEL))
    }

    @Test
    fun setComposingText_followedByMatchingOnUpdateSelectionEcho_doesNotBumpEditVersion() {
        val normalPolicy = policySynth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        val conn = FakeConnection("abc")
        val guard = EditorGuard(normalPolicy, clockMs = { 50L })
        guard.attachHost(
            sessionId = 7L,
            editorInfo = null,
            connection = conn,
            policy = normalPolicy,
            initialSelection = Utf16Range(0, 0),
        )

        val out = guard.setComposingText(InputTarget.HOST_EDITOR, "你好")
        assertEquals(WriteResult.COMMITTED, out.result)
        val versionAfterSet = guard.snapshot(InputTarget.HOST_EDITOR).editVersion

        // Host echoes composing range update -> must NOT bump editVersion.
        guard.onUpdateSelection(
            oldSelStart = 0,
            oldSelEnd = 0,
            newSelStart = 2,
            newSelEnd = 2,
            candidatesStart = 0,
            candidatesEnd = 2,
        )
        assertEquals(versionAfterSet, guard.snapshot(InputTarget.HOST_EDITOR).editVersion)

        // Subsequent manual selection change (echo flag consumed) MUST bump editVersion.
        guard.onUpdateSelection(
            oldSelStart = 2,
            oldSelEnd = 2,
            newSelStart = 1,
            newSelEnd = 1,
            candidatesStart = 0,
            candidatesEnd = 2,
        )
        assertEquals(versionAfterSet + 1, guard.snapshot(InputTarget.HOST_EDITOR).editVersion)

        // finishComposingText also clears pending echo flag.
        guard.setComposingText(InputTarget.HOST_EDITOR, "世界")
        val versionAfterSecondSet = guard.snapshot(InputTarget.HOST_EDITOR).editVersion
        guard.finishComposingText(InputTarget.HOST_EDITOR)
        guard.onUpdateSelection(
            oldSelStart = 1,
            oldSelEnd = 1,
            newSelStart = 3,
            newSelEnd = 3,
            candidatesStart = 0,
            candidatesEnd = 3,
        )
        assertEquals(versionAfterSecondSet + 1, guard.snapshot(InputTarget.HOST_EDITOR).editVersion)

        // Non-composing selection change clears stale selfComposingPending so a later selection move is NOT swallowed.
        guard.setComposingText(InputTarget.HOST_EDITOR, "测试")
        val versionAfterThirdSet = guard.snapshot(InputTarget.HOST_EDITOR).editVersion
        guard.onUpdateSelection(
            oldSelStart = 3,
            oldSelEnd = 3,
            newSelStart = 0,
            newSelEnd = 0,
            candidatesStart = -1,
            candidatesEnd = -1,
        )
        assertEquals(versionAfterThirdSet + 1, guard.snapshot(InputTarget.HOST_EDITOR).editVersion)
        guard.onUpdateSelection(
            oldSelStart = 0,
            oldSelEnd = 0,
            newSelStart = 2,
            newSelEnd = 2,
            candidatesStart = 0,
            candidatesEnd = 2,
        )
        assertEquals(versionAfterThirdSet + 2, guard.snapshot(InputTarget.HOST_EDITOR).editVersion)
    }

    @Test
    fun multiTouchRolloverAndComposingSpaceNeverDropOrSwapKeys() {
        val tracker = com.typeneo.ime.keyboard.MultiTouchPointerTracker<String>()

        // 1. Cross-key rollover: left thumb on QW (0.18), right thumb on CV (0.18), left lifts first.
        tracker.onDown(pointerId = 0, x = 18f, y = 50f, hitKey = "QW")
        val pDown = tracker.onPointerDown(
            pointerId = 1,
            x = 218f,
            y = 150f,
            hitKey = "CV",
            canInterruptActive = { true },
        )
        assertTrue(pDown.secondAccepted)
        assertEquals("QW", pDown.committedPrior?.key)
        assertEquals(18f, pDown.committedPrior?.downX) // Keeps QW's landing x, NOT CV's!

        // Non-active pointer 0 lifting must be ignored (must NOT steal or drop CV).
        assertNull(tracker.onPointerUp(pointerId = 0))
        assertEquals("CV", tracker.activeKey)

        // Active pointer 1 lifting commits CV with its own landing coordinates.
        val cvCommit = tracker.onPointerUp(pointerId = 1)
        assertEquals("CV", cvCommit?.key)
        assertEquals(218f, cvCommit?.downX)
        assertNull(tracker.activeKey)

        // 2. Nested rollover: A down -> B down -> B up -> A up emits A then B with zero drop.
        tracker.onDown(0, 10f, 10f, "A")
        val bDown = tracker.onPointerDown(1, 20f, 20f, "B") { true }
        assertEquals("A", bDown.committedPrior?.key)
        val bUp = tracker.onPointerUp(1)
        assertEquals("B", bUp?.key)
        assertNull(tracker.onPointerUp(0))

        // 3. Protected hold (e.g. Space in voice mode) rejects secondary pointer cleanly.
        tracker.onDown(0, 100f, 200f, "SPACE_VOICE")
        val blocked = tracker.onPointerDown(1, 50f, 50f, "DF") { it != "SPACE_VOICE" }
        assertFalse(blocked.secondAccepted)
        assertNull(blocked.committedPrior)
        assertEquals("SPACE_VOICE", tracker.activeKey)

        // 4. SpaceGestureController while composing MUST NOT swallow Space on slight horizontal slide.
        var spaceTaps = 0
        var cursorSwipes = 0
        val composingSpace = SpaceGestureController(
            swipeSlopPx = 16f,
            cursorStepPx = 12f,
            allowVoiceProvider = { true },
            isComposingProvider = { true },
            onSpaceTap = { spaceTaps++ },
            onCursorSwipe = { cursorSwipes += it },
            onVoiceStart = {},
            onVoiceMove = { _, _ -> },
            onVoiceEnd = {},
        )
        composingSpace.onDown(100f)
        assertFalse(composingSpace.onMove(180f, 180f, 0f))
        assertFalse(composingSpace.isSwiping)
        composingSpace.onUp()
        assertEquals(1, spaceTaps)
        assertEquals(0, cursorSwipes)
    }

    @Test
    fun clearAllTextWithSnapshot_normalCapturesFullTextAndCursorOffset_includingSelectionAndFallback() {
        val normalPolicy = policySynth.synthesize(
            EditorInfo().apply { inputType = InputType.TYPE_CLASS_TEXT },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        val conn = object : EditorConnectionPort {
            var buffer = StringBuilder("你好世界！")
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
                val start = (minOf(selStart, selEnd) - beforeLength).coerceAtLeast(0)
                val end = (maxOf(selStart, selEnd) + afterLength).coerceAtMost(buffer.length)
                buffer.delete(start, end)
                selStart = start
                selEnd = start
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
        val guard = EditorGuard(normalPolicy, clockMs = { 10L })
        guard.attachHost(1L, null, conn, normalPolicy, Utf16Range(2, 2))

        val snap = guard.clearAllTextWithSnapshot(InputTarget.HOST_EDITOR)
        assertEquals("你好世界！", snap?.text)
        assertEquals(2, snap?.cursorOffset)
        assertEquals("", conn.buffer.toString())

        // Selected + surrounding text fallback path (selectAll returns false)
        conn.buffer = StringBuilder("abcdef")
        conn.selStart = 2
        conn.selEnd = 4
        val snapSel = guard.clearAllTextWithSnapshot(InputTarget.HOST_EDITOR)
        assertEquals("abcdef", snapSel?.text)
        assertEquals(4, snapSel?.cursorOffset)
        assertEquals("", conn.buffer.toString())

        // Empty editor returns null
        assertNull(guard.clearAllTextWithSnapshot(InputTarget.HOST_EDITOR))

        // Primary selectAll path (performContextMenuAction returns true)
        val selectAllConn = object : EditorConnectionPort {
            var buffer = StringBuilder("abcde")
            var selStart = 3
            var selEnd = 3
            var selectAllCalls = 0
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
            override fun performContextMenuAction(actionId: Int): Boolean {
                if (actionId == android.R.id.selectAll) {
                    selectAllCalls++
                    selStart = 0
                    selEnd = buffer.length
                    return true
                }
                return false
            }
            override fun setSelection(start: Int, end: Int): Boolean {
                selStart = start.coerceIn(0, buffer.length)
                selEnd = end.coerceIn(0, buffer.length)
                return true
            }
            override fun getTextBeforeCursor(maxChars: Int, flags: Int): CharSequence =
                buffer.substring(0, minOf(selStart, selEnd))
            override fun getTextAfterCursor(maxChars: Int, flags: Int): CharSequence =
                buffer.substring(maxOf(selStart, selEnd), buffer.length)
            override fun getSelectedText(flags: Int): CharSequence =
                buffer.substring(minOf(selStart, selEnd), maxOf(selStart, selEnd))
            override fun getCursorCapsMode(reqModes: Int) = 0
            override fun performEditorAction(editorAction: Int) = true
        }
        guard.attachHost(2L, null, selectAllConn, normalPolicy, Utf16Range(3, 3))
        val snapPrimary = guard.clearAllTextWithSnapshot(InputTarget.HOST_EDITOR)
        assertEquals(1, selectAllConn.selectAllCalls)
        assertEquals("abcde", snapPrimary?.text)
        assertEquals(3, snapPrimary?.cursorOffset)
        assertEquals("", selectAllConn.buffer.toString())
    }

    @Test
    fun clearAllTextWithSnapshot_privacyGuard_neverReadsOrCachesOnPasswordPinOrIncognito() {
        val pwdPolicy = policySynth.synthesize(
            EditorInfo().apply {
                inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
            },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        val connPwd = FakeConnection("s3cr3t!")
        val guardPwd = EditorGuard(pwdPolicy, clockMs = { 10L })
        guardPwd.attachHost(1L, null, connPwd, pwdPolicy, Utf16Range(7, 7))
        assertNull(guardPwd.clearAllTextWithSnapshot(InputTarget.HOST_EDITOR))
        assertEquals(0, connPwd.getTextBeforeCalls)
        assertEquals(0, connPwd.getSelectedTextCalls)
        assertEquals(1000, connPwd.lastDeletedSurroundingBefore)

        val pinPolicy = policySynth.synthesize(
            EditorInfo().apply {
                inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_VARIATION_PASSWORD
            },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        val connPin = FakeConnection("123456")
        val guardPin = EditorGuard(pinPolicy, clockMs = { 10L })
        guardPin.attachHost(2L, null, connPin, pinPolicy, Utf16Range(6, 6))
        assertNull(guardPin.clearAllTextWithSnapshot(InputTarget.HOST_EDITOR))
        assertEquals(0, connPin.getTextBeforeCalls)
        assertEquals(0, connPin.getSelectedTextCalls)

        val incognitoPolicy = policySynth.synthesize(
            EditorInfo().apply {
                inputType = InputType.TYPE_CLASS_TEXT
                imeOptions = EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING
            },
            TypeNeoPrefs(),
            hostSupportsComposing = true,
        )
        val connInc = FakeConnection("private draft")
        val guardInc = EditorGuard(incognitoPolicy, clockMs = { 10L })
        guardInc.attachHost(3L, null, connInc, incognitoPolicy, Utf16Range(13, 13))
        assertNull(guardInc.clearAllTextWithSnapshot(InputTarget.HOST_EDITOR))
        assertEquals(0, connInc.getTextBeforeCalls)
        assertEquals(0, connInc.getSelectedTextCalls)
    }
}
