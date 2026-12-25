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
    }
}
