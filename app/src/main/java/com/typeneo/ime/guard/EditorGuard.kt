package com.typeneo.ime.guard

import android.icu.text.BreakIterator
import android.os.SystemClock
import android.text.InputType
import android.view.KeyEvent
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputConnection
import com.typeneo.contracts.AskBufferPort
import com.typeneo.contracts.EditorSnapshot
import com.typeneo.contracts.GraphemeCount
import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.RangeConfidence
import com.typeneo.contracts.ReadResult
import com.typeneo.contracts.ScopedRead
import com.typeneo.contracts.Utf16Range
import com.typeneo.contracts.WriteOutcome
import com.typeneo.contracts.WriteResult
import java.util.ArrayDeque

/**
 * Grapheme-cluster boundary helper.
 * Uses [android.icu.text.BreakIterator] on Android devices and falls back to a
 * pure-JVM UAX #29 subset when Android framework stubs return null in unit tests.
 */
object GraphemeStepper {

    fun countGraphemes(text: CharSequence): Int {
        if (text.isEmpty()) return 0
        val boundaries = computeBoundaries(text)
        return (boundaries.size - 1).coerceAtLeast(0)
    }

    fun previousBoundary(text: CharSequence, offset: Int): Int {
        if (text.isEmpty() || offset <= 0) return 0
        val clamped = offset.coerceIn(0, text.length)
        val boundaries = computeBoundaries(text)
        for (i in boundaries.size - 1 downTo 0) {
            if (boundaries[i] < clamped) return boundaries[i]
        }
        return 0
    }

    fun nextBoundary(text: CharSequence, offset: Int): Int {
        if (text.isEmpty() || offset >= text.length) return text.length
        val clamped = offset.coerceIn(0, text.length)
        val boundaries = computeBoundaries(text)
        for (b in boundaries) {
            if (b > clamped) return b
        }
        return text.length
    }

    fun utf16LengthOfLastGraphemes(text: CharSequence, count: Int): Int {
        if (text.isEmpty() || count <= 0) return 0
        val boundaries = computeBoundaries(text)
        val targetIdx = (boundaries.size - 1 - count).coerceAtLeast(0)
        return text.length - boundaries[targetIdx]
    }

    private fun computeBoundaries(text: CharSequence): IntArray {
        val icu = try {
            val iter = BreakIterator.getCharacterInstance()
            if (iter != null) {
                iter.setText(text.toString())
                val list = ArrayList<Int>(text.length + 1)
                var pos = iter.first()
                while (pos != BreakIterator.DONE) {
                    list.add(pos)
                    pos = iter.next()
                }
                if (list.size >= 2) list.toIntArray() else null
            } else {
                null
            }
        } catch (_: Throwable) {
            null
        }
        return icu ?: computeJvmFallbackBoundaries(text)
    }

    private fun computeJvmFallbackBoundaries(text: CharSequence): IntArray {
        val s = text.toString()
        val len = s.length
        if (len == 0) return intArrayOf(0)

        val boundaries = ArrayList<Int>(len + 1)
        boundaries.add(0)

        var i = 0
        var prevCp = -1
        var prevRiCount = 0
        var sawZwj = false
        var prevIsExtPictBase = false

        while (i < len) {
            val cp = s.codePointAt(i)
            val charCount = Character.charCount(cp)
            if (i > 0) {
                val join = shouldJoin(
                    prevCp = prevCp,
                    currCp = cp,
                    prevRiCount = prevRiCount,
                    sawZwj = sawZwj,
                    prevIsExtPictBase = prevIsExtPictBase,
                )
                if (!join) {
                    boundaries.add(i)
                    prevRiCount = 0
                    sawZwj = false
                    prevIsExtPictBase = false
                }
            }

            if (isRegionalIndicator(cp)) {
                prevRiCount = if (i > 0 && isRegionalIndicator(prevCp) && prevRiCount % 2 == 1) {
                    prevRiCount + 1
                } else {
                    1
                }
                sawZwj = false
                prevIsExtPictBase = false
            } else if (cp == ZWJ) {
                sawZwj = true
                prevRiCount = 0
            } else if (isExtendOrModifier(cp)) {
                // Keep sawZwj false after ZWJ+extend, preserve prevIsExtPictBase
                prevRiCount = 0
            } else {
                prevRiCount = 0
                prevIsExtPictBase = isExtendedPictographic(cp)
                sawZwj = false
            }

            prevCp = cp
            i += charCount
        }
        boundaries.add(len)
        return boundaries.toIntArray()
    }

    private fun shouldJoin(
        prevCp: Int,
        currCp: Int,
        prevRiCount: Int,
        sawZwj: Boolean,
        prevIsExtPictBase: Boolean,
    ): Boolean {
        // CR + LF
        if (prevCp == '\r'.code && currCp == '\n'.code) return true
        if (prevCp == '\r'.code || prevCp == '\n'.code || currCp == '\r'.code || currCp == '\n'.code) return false

        // ZWJ sequences (emoji family, profession, rainbow flag, etc.)
        if (currCp == ZWJ) return true
        if (sawZwj && prevIsExtPictBase && isExtendedPictographic(currCp)) return true

        // Extend / Variation selectors / Skin tone modifiers / Keycap
        if (isExtendOrModifier(currCp)) return true

        // Regional Indicator pairs (flags)
        if (isRegionalIndicator(prevCp) && isRegionalIndicator(currCp) && prevRiCount % 2 == 1) {
            return true
        }

        return false
    }

    private const val ZWJ = 0x200D

    private fun isRegionalIndicator(cp: Int): Boolean = cp in 0x1F1E6..0x1F1FF

    private fun isSkinToneModifier(cp: Int): Boolean = cp in 0x1F3FB..0x1F3FF

    private fun isVariationSelector(cp: Int): Boolean =
        cp == 0xFE0E || cp == 0xFE0F || cp in 0xE0100..0xE01EF

    private fun isExtendOrModifier(cp: Int): Boolean {
        if (isVariationSelector(cp) || isSkinToneModifier(cp) || cp == 0x20E3) return true
        val type = Character.getType(cp)
        return type == Character.NON_SPACING_MARK.toInt() ||
            type == Character.ENCLOSING_MARK.toInt() ||
            type == Character.COMBINING_SPACING_MARK.toInt()
    }

    private fun isExtendedPictographic(cp: Int): Boolean {
        return cp in 0x1F000..0x1FAFF ||
            cp in 0x2600..0x27BF ||
            cp in 0x2300..0x23FF ||
            cp == 0x203C || cp == 0x2049 || cp == 0x2122 || cp == 0x2139 ||
            cp == 0x2B50 || cp == 0x2B55 || cp == 0x3030 || cp == 0x303D ||
            cp == 0x3297 || cp == 0x3299
    }
}

/**
 * Abstraction over Android [InputConnection] so [EditorGuard] is 100% JVM-testable.
 */
interface EditorConnectionPort {
    fun commitText(text: CharSequence, newCursorPosition: Int): Boolean
    fun setComposingText(text: CharSequence, newCursorPosition: Int): Boolean
    fun finishComposingText(): Boolean
    fun deleteSurroundingText(beforeLength: Int, afterLength: Int): Boolean
    fun sendBackspaceKeyEvent(): Boolean
    fun sendEnterKeyEvent(): Boolean = false
    fun sendMoveCursorKeyEvent(delta: Int, extendSelection: Boolean): Boolean
    fun sendVerticalCursorKeyEvent(down: Boolean, extendSelection: Boolean): Boolean = false
    fun sendBoundaryCursorKeyEvent(toEnd: Boolean, extendSelection: Boolean): Boolean = false
    fun performContextMenuAction(actionId: Int): Boolean = false
    fun setSelection(start: Int, end: Int): Boolean
    fun getTextBeforeCursor(maxChars: Int, flags: Int): CharSequence?
    fun getTextAfterCursor(maxChars: Int, flags: Int): CharSequence?
    fun getSelectedText(flags: Int): CharSequence?
    fun getCursorCapsMode(reqModes: Int): Int
    fun performEditorAction(editorAction: Int): Boolean
}

class AndroidInputConnectionPort(
    private val inputConnectionProvider: () -> InputConnection?,
) : EditorConnectionPort {

    private inline fun <T> withIc(default: T, block: (InputConnection) -> T): T {
        val ic = inputConnectionProvider() ?: return default
        return block(ic)
    }

    override fun commitText(text: CharSequence, newCursorPosition: Int): Boolean =
        withIc(false) { it.commitText(text, newCursorPosition) }

    override fun setComposingText(text: CharSequence, newCursorPosition: Int): Boolean =
        withIc(false) { it.setComposingText(text, newCursorPosition) }

    override fun finishComposingText(): Boolean =
        withIc(false) { it.finishComposingText() }

    override fun deleteSurroundingText(beforeLength: Int, afterLength: Int): Boolean =
        withIc(false) { it.deleteSurroundingText(beforeLength, afterLength) }

    override fun sendBackspaceKeyEvent(): Boolean = withIc(false) { ic ->
        val down = ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_DEL))
        val up = ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_DEL))
        down && up
    }

    override fun sendEnterKeyEvent(): Boolean = withIc(false) { ic ->
        val down = ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_DOWN, KeyEvent.KEYCODE_ENTER))
        val up = ic.sendKeyEvent(KeyEvent(KeyEvent.ACTION_UP, KeyEvent.KEYCODE_ENTER))
        down && up
    }

    override fun sendMoveCursorKeyEvent(delta: Int, extendSelection: Boolean): Boolean = withIc(false) { ic ->
        if (delta == 0) return@withIc true
        val keyCode = if (delta > 0) KeyEvent.KEYCODE_DPAD_RIGHT else KeyEvent.KEYCODE_DPAD_LEFT
        val meta = if (extendSelection) KeyEvent.META_SHIFT_ON else 0
        val steps = kotlin.math.abs(delta).coerceAtMost(EditorGuard.MAX_CURSOR_STEP_EVENTS)
        var ok = true
        repeat(steps) {
            val down = KeyEvent(0L, 0L, KeyEvent.ACTION_DOWN, keyCode, 0, meta)
            val up = KeyEvent(0L, 0L, KeyEvent.ACTION_UP, keyCode, 0, meta)
            ok = ic.sendKeyEvent(down) && ic.sendKeyEvent(up) && ok
        }
        ok
    }

    override fun sendVerticalCursorKeyEvent(down: Boolean, extendSelection: Boolean): Boolean = withIc(false) { ic ->
        val keyCode = if (down) KeyEvent.KEYCODE_DPAD_DOWN else KeyEvent.KEYCODE_DPAD_UP
        val meta = if (extendSelection) KeyEvent.META_SHIFT_ON else 0
        val evDown = KeyEvent(0L, 0L, KeyEvent.ACTION_DOWN, keyCode, 0, meta)
        val evUp = KeyEvent(0L, 0L, KeyEvent.ACTION_UP, keyCode, 0, meta)
        ic.sendKeyEvent(evDown) && ic.sendKeyEvent(evUp)
    }

    override fun sendBoundaryCursorKeyEvent(toEnd: Boolean, extendSelection: Boolean): Boolean = withIc(false) { ic ->
        val keyCode = if (toEnd) KeyEvent.KEYCODE_MOVE_END else KeyEvent.KEYCODE_MOVE_HOME
        val meta = if (extendSelection) KeyEvent.META_SHIFT_ON else 0
        val evDown = KeyEvent(0L, 0L, KeyEvent.ACTION_DOWN, keyCode, 0, meta)
        val evUp = KeyEvent(0L, 0L, KeyEvent.ACTION_UP, keyCode, 0, meta)
        ic.sendKeyEvent(evDown) && ic.sendKeyEvent(evUp)
    }

    override fun performContextMenuAction(actionId: Int): Boolean =
        withIc(false) { it.performContextMenuAction(actionId) }

    override fun setSelection(start: Int, end: Int): Boolean =
        withIc(false) { it.setSelection(start, end) }

    override fun getTextBeforeCursor(maxChars: Int, flags: Int): CharSequence? =
        withIc(null) { it.getTextBeforeCursor(maxChars, flags) }

    override fun getTextAfterCursor(maxChars: Int, flags: Int): CharSequence? =
        withIc(null) { it.getTextAfterCursor(maxChars, flags) }

    override fun getSelectedText(flags: Int): CharSequence? =
        withIc(null) { it.getSelectedText(flags) }

    override fun getCursorCapsMode(reqModes: Int): Int =
        withIc(0) { it.getCursorCapsMode(reqModes) }

    override fun performEditorAction(editorAction: Int): Boolean =
        withIc(false) { it.performEditorAction(editorAction) }
}

data class ClearedTextSnapshot(
    val text: String,
    val cursorOffset: Int,
    val postClearBefore: String? = null,
    val postClearAfter: String? = null,
)

data class PendingOptimisticCommit(
    val commitId: Long,
    val target: InputTarget,
    val sessionId: Long,
    val optimisticRange: Utf16Range,
    val createdMonotonicMs: Long,
    var confidence: RangeConfidence = RangeConfidence.OPTIMISTIC,
)

data class ReconciledCommitEvent(
    val target: InputTarget,
    val sessionId: Long,
    val upToCommitId: Long,
    val verifiedRange: Utf16Range?,
    val upgradePriorOptimistic: Boolean,
    val confidence: RangeConfidence,
    val monotonicTsMs: Long,
)

/**
 * Contract C-2 [InputActionDispatcher] implementation guarding host context reads,
 * Grapheme-cluster deletion/cursor navigation, optimistic commit range calculation,
 * coalesced `onUpdateSelection` reconciliation, and capped draft reads.
 */
class EditorGuard(
    initialPolicy: InputCapabilityPolicy,
    private val clockMs: () -> Long = { SystemClock.elapsedRealtime() },
    private val onExternalEditListener: ((target: InputTarget, reason: String) -> Unit)? = null,
    private val onReconciledListener: ((ReconciledCommitEvent) -> Unit)? = null,
) : InputActionDispatcher {

    private var activeTarget: InputTarget = InputTarget.HOST_EDITOR
    private var hostPolicy: InputCapabilityPolicy = initialPolicy
    private var askPolicy: InputCapabilityPolicy = initialPolicy

    private var hostSessionId: Long = 0L
    private var askSessionId: Long = 0L
    private var hostEditVersion: Long = 0L
    private var askEditVersion: Long = 0L

    private var hostEditorInfo: EditorInfo? = null
    private var hostConnection: EditorConnectionPort? = null
    private var hostSelection: Utf16Range? = null
    private var askBuffer: AskBufferPort? = null
    private var selfComposingPending: Boolean = false

    private val pendingOptimisticCommits = ArrayDeque<PendingOptimisticCommit>()

    fun attachHost(
        sessionId: Long,
        editorInfo: EditorInfo?,
        connection: EditorConnectionPort?,
        policy: InputCapabilityPolicy,
        initialSelection: Utf16Range? = null,
    ) {
        hostSessionId = sessionId
        hostEditorInfo = editorInfo
        hostConnection = connection
        hostPolicy = policy
        hostSelection = initialSelection ?: extractInitialSelection(editorInfo)
        hostEditVersion = 0L
        selfComposingPending = false
        pendingOptimisticCommits.removeAll { it.target == InputTarget.HOST_EDITOR }
    }

    fun attachAsk(
        sessionId: Long,
        buffer: AskBufferPort,
        policy: InputCapabilityPolicy,
    ) {
        askSessionId = sessionId
        askBuffer = buffer
        askPolicy = policy
        askEditVersion = 0L
        pendingOptimisticCommits.removeAll { it.target == InputTarget.ASK_PANEL }
    }

    fun detachHost() {
        hostConnection = null
        hostEditorInfo = null
        hostSelection = null
        selfComposingPending = false
        pendingOptimisticCommits.removeAll { it.target == InputTarget.HOST_EDITOR }
    }

    fun switchTarget(target: InputTarget) {
        activeTarget = target
    }

    fun updatePolicy(target: InputTarget, policy: InputCapabilityPolicy) {
        if (target == InputTarget.HOST_EDITOR) {
            hostPolicy = policy
        } else {
            askPolicy = policy
        }
    }

    fun setExternalEditListener(listener: ((InputTarget, String) -> Unit)?) {
        // Note: prefer constructor injection; exposed via registerPendingCommit below
    }

    fun registerOptimisticCommit(commitId: Long, target: InputTarget, outcome: WriteOutcome) {
        if (outcome.result != WriteResult.COMMITTED) return
        if (outcome.rangeConfidence != RangeConfidence.OPTIMISTIC) return
        val range = outcome.writtenRange ?: return
        val sid = sessionIdFor(target)
        pendingOptimisticCommits.addLast(
            PendingOptimisticCommit(
                commitId = commitId,
                target = target,
                sessionId = sid,
                optimisticRange = range,
                createdMonotonicMs = outcome.monotonicTsMs,
                confidence = RangeConfidence.OPTIMISTIC,
            ),
        )
    }

    fun pendingOptimisticCount(): Int = pendingOptimisticCommits.size

    /**
     * Reconciles queued OPTIMISTIC host commits against host `onUpdateSelection`.
     * Supports coalesced callbacks where multiple contiguous optimistic commits are
     * confirmed together when cumulative end offset strictly matches `(newSelStart, newSelEnd)`.
     */
    fun onUpdateSelection(
        oldSelStart: Int,
        oldSelEnd: Int,
        newSelStart: Int,
        newSelEnd: Int,
        candidatesStart: Int = -1,
        candidatesEnd: Int = -1,
    ): List<ReconciledCommitEvent> {
        val now = clockMs()
        val events = ArrayList<ReconciledCommitEvent>()

        if (newSelStart < 0 || newSelEnd < 0) {
            hostSelection = null
            if (pendingOptimisticCommits.isNotEmpty()) {
                val iter = pendingOptimisticCommits.iterator()
                while (iter.hasNext()) {
                    val pending = iter.next()
                    if (pending.target == InputTarget.HOST_EDITOR) {
                        iter.remove()
                        val ev = ReconciledCommitEvent(
                            target = pending.target,
                            sessionId = pending.sessionId,
                            upToCommitId = pending.commitId,
                            verifiedRange = null,
                            upgradePriorOptimistic = false,
                            confidence = RangeConfidence.UNKNOWN,
                            monotonicTsMs = now,
                        )
                        events.add(ev)
                        onReconciledListener?.invoke(ev)
                    }
                }
            }
            return events
        }

        val normalized = normalizeRange(newSelStart, newSelEnd)
        hostSelection = normalized

        val hostQueue = pendingOptimisticCommits.filter { it.target == InputTarget.HOST_EDITOR && it.sessionId == hostSessionId }
        if (hostQueue.isEmpty()) {
            if (selfComposingPending && candidatesStart >= 0 && candidatesEnd >= 0) {
                selfComposingPending = false
                return events
            }
            if (oldSelStart != newSelStart || oldSelEnd != newSelEnd) {
                selfComposingPending = false
                hostEditVersion++
            }
            return events
        }

        // Only match when caret is collapsed at the end of a strictly contiguous optimistic prefix.
        val matchedIndex = if (newSelStart == newSelEnd) {
            var idx = -1
            var expectedPrevEnd = hostQueue[0].optimisticRange.start
            for (i in hostQueue.indices) {
                val p = hostQueue[i]
                if (p.optimisticRange.start != expectedPrevEnd) {
                    break
                }
                if (p.optimisticRange.end == newSelEnd) {
                    idx = i
                    break
                }
                expectedPrevEnd = p.optimisticRange.end
            }
            idx
        } else {
            -1
        }

        if (matchedIndex >= 0) {
            val matched = hostQueue[matchedIndex]
            val toRemove = hostQueue.subList(0, matchedIndex + 1).map { it.commitId }.toSet()
            pendingOptimisticCommits.removeAll { it.target == InputTarget.HOST_EDITOR && it.commitId in toRemove }

            val ev = ReconciledCommitEvent(
                target = InputTarget.HOST_EDITOR,
                sessionId = hostSessionId,
                upToCommitId = matched.commitId,
                verifiedRange = matched.optimisticRange,
                upgradePriorOptimistic = matchedIndex > 0,
                confidence = RangeConfidence.VERIFIED,
                monotonicTsMs = now,
            )
            events.add(ev)
            onReconciledListener?.invoke(ev)
        } else {
            // Coordinate jump or mismatch -> downgrade unverified host commits to UNKNOWN.
            hostEditVersion++
            val lastUnverified = hostQueue.last()
            val toRemove = hostQueue.map { it.commitId }.toSet()
            pendingOptimisticCommits.removeAll { it.target == InputTarget.HOST_EDITOR && it.commitId in toRemove }

            val ev = ReconciledCommitEvent(
                target = InputTarget.HOST_EDITOR,
                sessionId = hostSessionId,
                upToCommitId = lastUnverified.commitId,
                verifiedRange = null,
                upgradePriorOptimistic = false,
                confidence = RangeConfidence.UNKNOWN,
                monotonicTsMs = now,
            )
            events.add(ev)
            onReconciledListener?.invoke(ev)
        }

        return events
    }

    override fun currentTarget(): InputTarget = activeTarget

    override fun currentPolicy(): InputCapabilityPolicy = policyFor(activeTarget)

    override fun snapshot(target: InputTarget): EditorSnapshot {
        val sel = selectionFor(target)
        return EditorSnapshot(
            target = target,
            sessionId = sessionIdFor(target),
            editVersion = editVersionFor(target),
            policyRev = policyFor(target).policyRev,
            editorInfo = if (target == InputTarget.HOST_EDITOR) hostEditorInfo else null,
            selection = sel,
            fullDraftHash = null,
            contextWindowHash = null,
        )
    }

    override fun onExternalOrManualEdit(target: InputTarget, reason: String) {
        bumpEditVersion(target)
        onExternalEditListener?.invoke(target, reason)
    }

    override fun commitText(target: InputTarget, text: String, newCursorPosition: Int): WriteOutcome {
        val now = clockMs()
        if (target == InputTarget.ASK_PANEL) {
            val buf = askBuffer
                ?: return WriteOutcome(WriteResult.FAILED, null, RangeConfidence.UNKNOWN, now)
            val prevSel = buf.currentSelection()
            val start = minOf(prevSel.start, prevSel.end)
            buf.commitText(text)
            val range = Utf16Range(start, start + text.length)
            askEditVersion++
            return WriteOutcome(WriteResult.COMMITTED, range, RangeConfidence.VERIFIED, now)
        }

        val conn = hostConnection
            ?: return WriteOutcome(WriteResult.FAILED, null, RangeConfidence.UNKNOWN, now)
        selfComposingPending = false
        val prevSel = hostSelection
        return try {
            val ok = conn.commitText(text, newCursorPosition)
            if (!ok) {
                WriteOutcome(WriteResult.FAILED, null, RangeConfidence.UNKNOWN, now)
            } else {
                hostEditVersion++
                if (prevSel != null && prevSel.start >= 0 && prevSel.end >= 0) {
                    val start = minOf(prevSel.start, prevSel.end)
                    val end = start + text.length
                    val range = Utf16Range(start, end)
                    hostSelection = Utf16Range(end, end)
                    WriteOutcome(WriteResult.COMMITTED, range, RangeConfidence.OPTIMISTIC, now)
                } else {
                    WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.UNKNOWN, now)
                }
            }
        } catch (_: Throwable) {
            WriteOutcome(WriteResult.UNCERTAIN, null, RangeConfidence.UNKNOWN, now)
        }
    }

    override fun setComposingText(target: InputTarget, text: String): WriteOutcome {
        val now = clockMs()
        if (target == InputTarget.ASK_PANEL) {
            val buf = askBuffer
                ?: return WriteOutcome(WriteResult.FAILED, null, RangeConfidence.UNKNOWN, now)
            buf.setComposing(text)
            askEditVersion++
            return WriteOutcome(WriteResult.COMMITTED, buf.composingRange(), RangeConfidence.VERIFIED, now)
        }
        if (!hostPolicy.hostSupportsComposing) {
            return WriteOutcome(WriteResult.CANCELLED, null, RangeConfidence.UNKNOWN, now)
        }
        val conn = hostConnection
            ?: return WriteOutcome(WriteResult.FAILED, null, RangeConfidence.UNKNOWN, now)
        return try {
            if (conn.setComposingText(text, 1)) {
                selfComposingPending = true
                hostEditVersion++
                WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.UNKNOWN, now)
            } else {
                WriteOutcome(WriteResult.FAILED, null, RangeConfidence.UNKNOWN, now)
            }
        } catch (_: Throwable) {
            WriteOutcome(WriteResult.UNCERTAIN, null, RangeConfidence.UNKNOWN, now)
        }
    }

    override fun finishComposingText(target: InputTarget): WriteOutcome {
        val now = clockMs()
        if (target == InputTarget.ASK_PANEL) {
            val buf = askBuffer
                ?: return WriteOutcome(WriteResult.FAILED, null, RangeConfidence.UNKNOWN, now)
            buf.finishComposing()
            return WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.VERIFIED, now)
        }
        val conn = hostConnection
            ?: return WriteOutcome(WriteResult.FAILED, null, RangeConfidence.UNKNOWN, now)
        selfComposingPending = false
        return try {
            if (conn.finishComposingText()) {
                WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.UNKNOWN, now)
            } else {
                WriteOutcome(WriteResult.FAILED, null, RangeConfidence.UNKNOWN, now)
            }
        } catch (_: Throwable) {
            WriteOutcome(WriteResult.UNCERTAIN, null, RangeConfidence.UNKNOWN, now)
        }
    }

    override fun deleteGraphemesBefore(target: InputTarget, count: GraphemeCount): WriteOutcome {
        val now = clockMs()
        onExternalOrManualEdit(target, "backspace")
        if (count.value == 0) {
            return WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.UNKNOWN, now)
        }

        if (target == InputTarget.ASK_PANEL) {
            val buf = askBuffer
                ?: return WriteOutcome(WriteResult.FAILED, null, RangeConfidence.UNKNOWN, now)
            val prevSel = buf.currentSelection()
            val deleted = buf.deleteGraphemesBefore(count)
            val end = maxOf(prevSel.start, prevSel.end)
            val start = (end - deleted).coerceAtLeast(0)
            return WriteOutcome(WriteResult.COMMITTED, Utf16Range(start, end), RangeConfidence.VERIFIED, now)
        }

        val conn = hostConnection
            ?: return WriteOutcome(WriteResult.FAILED, null, RangeConfidence.UNKNOWN, now)

        // HARD PRIVACY INVARIANT: in no-read boxes (password / PIN), NEVER call getTextBeforeCursor!
        if (!hostPolicy.allowContextRead) {
            var ok = true
            repeat(count.value) {
                ok = conn.sendBackspaceKeyEvent() && ok
            }
            return WriteOutcome(
                result = if (ok) WriteResult.COMMITTED else WriteResult.FAILED,
                writtenRange = null,
                rangeConfidence = RangeConfidence.UNKNOWN,
                monotonicTsMs = now,
            )
        }

        val sel = hostSelection
        if (sel != null && sel.start != sel.end) {
            val range = normalizeRange(sel.start, sel.end)
            return try {
                val ok = conn.commitText("", 1)
                if (ok) {
                    hostSelection = Utf16Range(range.start, range.start)
                    WriteOutcome(WriteResult.COMMITTED, range, RangeConfidence.OPTIMISTIC, now)
                } else {
                    WriteOutcome(WriteResult.FAILED, null, RangeConfidence.UNKNOWN, now)
                }
            } catch (_: Throwable) {
                WriteOutcome(WriteResult.UNCERTAIN, null, RangeConfidence.UNKNOWN, now)
            }
        }

        val probeLen = (count.value * 32).coerceIn(32, 256)
        val before = conn.getTextBeforeCursor(probeLen, 0)
        if (before.isNullOrEmpty()) {
            var ok = true
            repeat(count.value) {
                ok = conn.sendBackspaceKeyEvent() && ok
            }
            return WriteOutcome(
                result = if (ok) WriteResult.COMMITTED else WriteResult.FAILED,
                writtenRange = null,
                rangeConfidence = RangeConfidence.UNKNOWN,
                monotonicTsMs = now,
            )
        }

        val utf16ToDelete = GraphemeStepper.utf16LengthOfLastGraphemes(before, count.value)
        if (utf16ToDelete <= 0) {
            return WriteOutcome(WriteResult.COMMITTED, null, RangeConfidence.UNKNOWN, now)
        }

        return try {
            val ok = conn.deleteSurroundingText(utf16ToDelete, 0)
            if (!ok) {
                WriteOutcome(WriteResult.FAILED, null, RangeConfidence.UNKNOWN, now)
            } else {
                val delRange = if (sel != null && sel.end >= utf16ToDelete) {
                    val start = sel.end - utf16ToDelete
                    hostSelection = Utf16Range(start, start)
                    Utf16Range(start, sel.end)
                } else {
                    null
                }
                val conf = if (delRange != null) RangeConfidence.OPTIMISTIC else RangeConfidence.UNKNOWN
                WriteOutcome(WriteResult.COMMITTED, delRange, conf, now)
            }
        } catch (_: Throwable) {
            WriteOutcome(WriteResult.UNCERTAIN, null, RangeConfidence.UNKNOWN, now)
        }
    }

    override fun moveCursorByGraphemes(target: InputTarget, delta: Int, extendSelection: Boolean): Boolean {
        onExternalOrManualEdit(target, "cursor_move")
        if (delta == 0) return true

        if (target == InputTarget.ASK_PANEL) {
            val buf = askBuffer ?: return false
            buf.moveCursorByGraphemes(delta, extendSelection)
            return true
        }

        val conn = hostConnection ?: return false
        if (!hostPolicy.allowContextRead) {
            return conn.sendMoveCursorKeyEvent(delta, extendSelection)
        }

        val sel = hostSelection ?: return conn.sendMoveCursorKeyEvent(delta, extendSelection)
        val clampedSteps = kotlin.math.abs(delta).coerceAtMost(MAX_CURSOR_STEP_EVENTS)
        val probe = (clampedSteps * 32).coerceIn(32, 256)
        return if (delta < 0) {
            val before = conn.getTextBeforeCursor(probe, 0) ?: return conn.sendMoveCursorKeyEvent(delta, extendSelection)
            var pos = before.length
            repeat(clampedSteps) {
                val prev = GraphemeStepper.previousBoundary(before, pos)
                if (prev == pos) return@repeat
                pos = prev
            }
            val shiftUtf16 = before.length - pos
            val newActive = (sel.end - shiftUtf16).coerceAtLeast(0)
            val newStart = if (extendSelection) sel.start else newActive
            val ok = conn.setSelection(newStart, newActive)
            if (ok) hostSelection = Utf16Range(minOf(newStart, newActive), maxOf(newStart, newActive))
            ok
        } else {
            val after = conn.getTextAfterCursor(probe, 0) ?: return conn.sendMoveCursorKeyEvent(delta, extendSelection)
            var pos = 0
            repeat(clampedSteps) {
                val next = GraphemeStepper.nextBoundary(after, pos)
                if (next == pos) return@repeat
                pos = next
            }
            val newActive = sel.end + pos
            val newStart = if (extendSelection) sel.start else newActive
            val ok = conn.setSelection(newStart, newActive)
            if (ok) hostSelection = Utf16Range(minOf(newStart, newActive), maxOf(newStart, newActive))
            ok
        }
    }

    override fun getTextBeforeCursor(target: InputTarget, maxChars: Int): ReadResult {
        if (target == InputTarget.ASK_PANEL) {
            val buf = askBuffer ?: return ReadResult.Unavailable
            val text = buf.currentText()
            val sel = buf.currentSelection()
            val end = minOf(sel.start, sel.end).coerceIn(0, text.length)
            val start = (end - maxChars.coerceAtLeast(0)).coerceAtLeast(0)
            return ReadResult.Ok(text.substring(start, end))
        }
        if (!hostPolicy.allowContextRead) return ReadResult.ForbiddenByPolicy
        val conn = hostConnection ?: return ReadResult.Unavailable
        val result = conn.getTextBeforeCursor(maxChars.coerceAtLeast(0), 0) ?: return ReadResult.Unavailable
        return ReadResult.Ok(result.toString())
    }

    fun getTextAfterCursor(target: InputTarget, maxChars: Int): ReadResult {
        if (target == InputTarget.ASK_PANEL) {
            val buf = askBuffer ?: return ReadResult.Unavailable
            val text = buf.currentText()
            val sel = buf.currentSelection()
            val start = maxOf(sel.start, sel.end).coerceIn(0, text.length)
            val end = (start + maxChars.coerceAtLeast(0)).coerceAtMost(text.length)
            return ReadResult.Ok(text.substring(start, end))
        }
        if (!hostPolicy.allowContextRead) return ReadResult.ForbiddenByPolicy
        val conn = hostConnection ?: return ReadResult.Unavailable
        val result = conn.getTextAfterCursor(maxChars.coerceAtLeast(0), 0) ?: return ReadResult.Unavailable
        return ReadResult.Ok(result.toString())
    }

    override fun getSelectedText(target: InputTarget): ReadResult {
        if (target == InputTarget.ASK_PANEL) {
            val buf = askBuffer ?: return ReadResult.Unavailable
            val text = buf.currentText()
            val sel = normalizeRange(buf.currentSelection().start, buf.currentSelection().end)
            val s = sel.start.coerceIn(0, text.length)
            val e = sel.end.coerceIn(s, text.length)
            return ReadResult.Ok(text.substring(s, e))
        }
        if (!hostPolicy.allowContextRead) return ReadResult.ForbiddenByPolicy
        val conn = hostConnection ?: return ReadResult.Unavailable
        val result = conn.getSelectedText(0) ?: return ReadResult.Ok("")
        return ReadResult.Ok(result.toString())
    }

    override fun getDraftWithScope(target: InputTarget): ScopedRead {
        val cap = InputActionDispatcher.MAX_DRAFT_READ_CHARS
        if (target == InputTarget.ASK_PANEL) {
            val buf = askBuffer ?: return ScopedRead.Unreadable("ask_buffer_missing")
            val text = buf.currentText()
            val sel = normalizeRange(buf.currentSelection().start, buf.currentSelection().end)
            return if (text.length <= cap) {
                ScopedRead.FullText(text, fnv1a64(text))
            } else {
                val safeStart = sel.start.coerceIn(0, text.length)
                val safeEnd = sel.end.coerceIn(safeStart, (safeStart + cap).coerceAtMost(text.length))
                val snippet = text.substring(safeStart, safeEnd)
                val winStart = (safeStart - 64).coerceAtLeast(0)
                val winEnd = (safeEnd + 64).coerceAtMost(text.length)
                ScopedRead.PartialSnippet(
                    selectedText = snippet,
                    anchorRange = Utf16Range(safeStart, safeEnd),
                    contextWindowHash = fnv1a64(text.substring(winStart, winEnd)),
                )
            }
        }

        if (!hostPolicy.allowContextRead) {
            return ScopedRead.Unreadable("forbidden_by_policy")
        }
        val conn = hostConnection ?: return ScopedRead.Unreadable("no_input_connection")

        val reqProbe = cap + 1
        val beforeRaw = conn.getTextBeforeCursor(reqProbe, 0)?.toString().orEmpty()
        val selectedRaw = conn.getSelectedText(0)?.toString().orEmpty()
        val afterRaw = conn.getTextAfterCursor(reqProbe, 0)?.toString().orEmpty()

        val truncated = beforeRaw.length > cap || afterRaw.length > cap ||
            (beforeRaw.length + selectedRaw.length + afterRaw.length) > cap

        if (!truncated) {
            val fullText = beforeRaw + selectedRaw + afterRaw
            return ScopedRead.FullText(fullText, fnv1a64(fullText))
        }

        val cappedBefore = if (beforeRaw.length > cap) beforeRaw.takeLast(cap) else beforeRaw
        val cappedSelected = if (selectedRaw.length > cap) selectedRaw.take(cap) else selectedRaw
        val remaining = (cap - cappedSelected.length).coerceAtLeast(0)
        val half = remaining / 2
        val winBefore = cappedBefore.takeLast(half)
        val winAfter = afterRaw.take(remaining - winBefore.length)
        val sel = hostSelection ?: Utf16Range(beforeRaw.length, beforeRaw.length + cappedSelected.length)
        val anchorStart = minOf(sel.start, sel.end)
        val anchorEnd = anchorStart + cappedSelected.length
        return ScopedRead.PartialSnippet(
            selectedText = cappedSelected,
            anchorRange = Utf16Range(anchorStart, anchorEnd),
            contextWindowHash = fnv1a64(winBefore + cappedSelected + winAfter),
        )
    }

    override fun getCursorCapsMode(target: InputTarget): Int {
        if (target != InputTarget.HOST_EDITOR) return 0
        if (!hostPolicy.allowAutoCaps || !hostPolicy.allowContextRead) return 0
        val conn = hostConnection ?: return 0
        val reqModes = hostEditorInfo?.inputType?.and(
            InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS or
                InputType.TYPE_TEXT_FLAG_CAP_WORDS or
                InputType.TYPE_TEXT_FLAG_CAP_SENTENCES,
        ) ?: 0
        val effectiveModes = if (reqModes != 0) reqModes else InputType.TYPE_TEXT_FLAG_CAP_SENTENCES
        return conn.getCursorCapsMode(effectiveModes)
    }

    override fun performEditorAction(target: InputTarget, imeAction: Int): Boolean {
        if (target == InputTarget.ASK_PANEL) return false
        val conn = hostConnection ?: return false
        return conn.performEditorAction(imeAction)
    }

    fun sendEnterKeyEvent(target: InputTarget): Boolean {
        if (target != InputTarget.HOST_EDITOR) return false
        return hostConnection?.sendEnterKeyEvent() == true
    }

    override fun commitCrossTargetToHost(expectedHostSessionId: Long, text: String): WriteOutcome {
        val now = clockMs()
        if (expectedHostSessionId != hostSessionId) {
            return WriteOutcome(WriteResult.CANCELLED, null, RangeConfidence.UNKNOWN, now)
        }
        return commitText(InputTarget.HOST_EDITOR, text, 1)
    }

    fun setSelection(target: InputTarget, start: Int, end: Int): Boolean {
        val s = start.coerceAtLeast(0)
        val e = end.coerceAtLeast(0)
        if (target == InputTarget.ASK_PANEL) {
            val buf = askBuffer ?: return false
            val text = buf.currentText()
            val len = text.length
            if (s == 0 && e >= len) {
                if (len == 0) return true
                buf.moveCursorByGraphemes(-len, extendSelection = false)
                buf.moveCursorByGraphemes(len, extendSelection = true)
                return true
            }
            if (s == e) {
                val targetPos = s.coerceIn(0, len)
                buf.moveCursorByGraphemes(-len, extendSelection = false)
                if (targetPos > 0) {
                    var moved = 0
                    while (moved < len && buf.currentSelection().end < targetPos) {
                        val before = buf.currentSelection().end
                        buf.moveCursorByGraphemes(1, extendSelection = false)
                        if (buf.currentSelection().end == before) break
                        moved++
                    }
                }
                return true
            }
            return false
        }
        if (!hostPolicy.allowContextRead) return false
        val conn = hostConnection ?: return false
        val ok = conn.setSelection(s, e)
        if (ok) {
            hostSelection = normalizeRange(s, e)
        }
        return ok
    }

    fun selectAll(target: InputTarget): Boolean {
        if (target == InputTarget.ASK_PANEL) {
            val buf = askBuffer ?: return false
            onExternalOrManualEdit(target, "select_all")
            val len = buf.currentText().length
            if (len == 0) return true
            buf.moveCursorByGraphemes(-len, extendSelection = false)
            buf.moveCursorByGraphemes(len, extendSelection = true)
            return true
        }
        val conn = hostConnection ?: return false
        onExternalOrManualEdit(target, "select_all")
        if (conn.performContextMenuAction(android.R.id.selectAll)) {
            if (hostPolicy.allowContextRead) {
                val scope = getDraftWithScope(target)
                if (scope is ScopedRead.FullText) {
                    hostSelection = Utf16Range(0, scope.text.length)
                }
            }
            return true
        }
        if (!hostPolicy.allowContextRead) return false
        val scope = getDraftWithScope(target)
        if (scope is ScopedRead.FullText) {
            val ok = conn.setSelection(0, scope.text.length)
            if (ok) hostSelection = Utf16Range(0, scope.text.length)
            return ok
        }
        return false
    }

    fun performContextCopy(target: InputTarget): Boolean {
        if (target == InputTarget.ASK_PANEL) return false
        val conn = hostConnection ?: return false
        onExternalOrManualEdit(target, "context_copy")
        return conn.performContextMenuAction(android.R.id.copy)
    }

    fun performContextCut(target: InputTarget): Boolean {
        if (target == InputTarget.ASK_PANEL) return false
        val conn = hostConnection ?: return false
        onExternalOrManualEdit(target, "context_cut")
        return conn.performContextMenuAction(android.R.id.cut)
    }

    fun replaceFullText(target: InputTarget, text: String): WriteOutcome {
        val now = clockMs()
        if (target == InputTarget.ASK_PANEL) {
            val buf = askBuffer ?: return WriteOutcome(WriteResult.FAILED, null, RangeConfidence.UNKNOWN, now)
            buf.replaceAll(text, text.length)
            askEditVersion++
            return WriteOutcome(WriteResult.COMMITTED, Utf16Range(0, text.length), RangeConfidence.VERIFIED, now)
        }
        if (!hostPolicy.allowContextRead) {
            return WriteOutcome(WriteResult.CANCELLED, null, RangeConfidence.UNKNOWN, now)
        }
        val scope = getDraftWithScope(target)
        if (scope !is ScopedRead.FullText) {
            return WriteOutcome(WriteResult.CANCELLED, null, RangeConfidence.UNKNOWN, now)
        }
        if (scope.text.isNotEmpty()) {
            val selected = setSelection(target, 0, scope.text.length)
            if (!selected) {
                return WriteOutcome(WriteResult.FAILED, null, RangeConfidence.UNKNOWN, now)
            }
        } else {
            setSelection(target, 0, 0)
        }
        return commitText(target, text, 1)
    }

    /**
     * Clears all text in the active target and returns a [ClearedTextSnapshot] for undo when
     * privacy policy permits reading text. Password/PIN, no-read, and incognito fields NEVER
     * read or cache text and always return `null`.
     */
    fun clearAllTextWithSnapshot(target: InputTarget): ClearedTextSnapshot? {
        if (target == InputTarget.ASK_PANEL) {
            val buf = askBuffer ?: return null
            val text = buf.currentText()
            val cursor = buf.currentSelection().end.coerceIn(0, text.length)
            buf.clear()
            askEditVersion++
            return if (text.isNotEmpty()) {
                ClearedTextSnapshot(text, cursor, postClearBefore = "", postClearAfter = "")
            } else {
                null
            }
        }
        val conn = hostConnection ?: return null
        conn.finishComposingText()
        // Hard privacy guard: NEVER read or cache text on password/PIN, no-read, or incognito boxes.
        if (hostPolicy.isPasswordOrPin || !hostPolicy.allowContextRead || hostPolicy.isIncognito) {
            conn.deleteSurroundingText(1000, 1000)
            return null
        }
        val beforeRaw = conn.getTextBeforeCursor(100_000, 0)?.toString().orEmpty()
        val selectedRaw = conn.getSelectedText(0)?.toString().orEmpty()
        val afterRaw = conn.getTextAfterCursor(100_000, 0)?.toString().orEmpty()
        val fullText = beforeRaw + selectedRaw + afterRaw
        val cursorPos = beforeRaw.length + selectedRaw.length
        onExternalOrManualEdit(target, "clear_all")
        val cleared = if (conn.performContextMenuAction(android.R.id.selectAll)) {
            conn.commitText("", 1)
        } else {
            false
        }
        if (!cleared) {
            if (selectedRaw.isNotEmpty()) {
                conn.commitText("", 1)
            }
            if (beforeRaw.isNotEmpty() || afterRaw.isNotEmpty()) {
                conn.deleteSurroundingText(beforeRaw.length, afterRaw.length)
            }
        }
        hostSelection = Utf16Range(0, 0)
        val postBefore = conn.getTextBeforeCursor(1024, 0)?.toString()
        val postAfter = conn.getTextAfterCursor(1024, 0)?.toString()
        return if (fullText.isNotEmpty()) {
            ClearedTextSnapshot(fullText, cursorPos, postClearBefore = postBefore, postClearAfter = postAfter)
        } else {
            null
        }
    }

    /**
     * Clears all text in the active target. On password/PIN fields, deletes via raw
     * `deleteSurroundingText` without reading text into snapshots or logs.
     */
    fun clearAllText(target: InputTarget): Boolean {
        if (target == InputTarget.ASK_PANEL) {
            val buf = askBuffer ?: return false
            buf.clear()
            askEditVersion++
            return true
        }
        val conn = hostConnection ?: return false
        conn.finishComposingText()
        if (hostPolicy.isPasswordOrPin || !hostPolicy.allowContextRead) {
            return conn.deleteSurroundingText(1000, 1000)
        }
        onExternalOrManualEdit(target, "clear_all")
        if (conn.performContextMenuAction(android.R.id.selectAll)) {
            val ok = conn.commitText("", 1)
            if (ok) hostSelection = Utf16Range(0, 0)
            return ok
        }
        val beforeLen = conn.getTextBeforeCursor(100_000, 0)?.length ?: 0
        val afterLen = conn.getTextAfterCursor(100_000, 0)?.length ?: 0
        if (beforeLen == 0 && afterLen == 0) return true
        val ok = conn.deleteSurroundingText(beforeLen, afterLen)
        if (ok) hostSelection = Utf16Range(0, 0)
        return ok
    }

    fun moveCursorVertically(target: InputTarget, down: Boolean, extendSelection: Boolean): Boolean {
        onExternalOrManualEdit(target, if (down) "cursor_down" else "cursor_up")
        if (target == InputTarget.ASK_PANEL) return false
        val conn = hostConnection ?: return false
        return conn.sendVerticalCursorKeyEvent(down, extendSelection)
    }

    fun moveCursorToBoundary(target: InputTarget, toEnd: Boolean, extendSelection: Boolean): Boolean {
        onExternalOrManualEdit(target, if (toEnd) "cursor_end" else "cursor_home")
        if (target == InputTarget.ASK_PANEL) {
            val buf = askBuffer ?: return false
            val len = buf.currentText().length
            return if (toEnd) {
                buf.moveCursorByGraphemes(len, extendSelection)
                true
            } else {
                buf.moveCursorByGraphemes(-len, extendSelection)
                true
            }
        }
        val conn = hostConnection ?: return false
        if (conn.sendBoundaryCursorKeyEvent(toEnd, extendSelection)) {
            return true
        }
        if (!hostPolicy.allowContextRead) return false
        val scope = getDraftWithScope(target)
        if (scope is ScopedRead.FullText) {
            val dest = if (toEnd) scope.text.length else 0
            val start = if (extendSelection) {
                hostSelection?.start ?: dest
            } else {
                dest
            }
            val ok = conn.setSelection(start, dest)
            if (ok) hostSelection = normalizeRange(start, dest)
            return ok
        }
        return false
    }

    private fun policyFor(target: InputTarget): InputCapabilityPolicy =
        if (target == InputTarget.HOST_EDITOR) hostPolicy else askPolicy

    private fun sessionIdFor(target: InputTarget): Long =
        if (target == InputTarget.HOST_EDITOR) hostSessionId else askSessionId

    private fun editVersionFor(target: InputTarget): Long =
        if (target == InputTarget.HOST_EDITOR) hostEditVersion else askEditVersion

    private fun bumpEditVersion(target: InputTarget) {
        if (target == InputTarget.HOST_EDITOR) hostEditVersion++ else askEditVersion++
    }

    private fun selectionFor(target: InputTarget): Utf16Range? =
        if (target == InputTarget.HOST_EDITOR) hostSelection else askBuffer?.currentSelection()

    companion object {
        const val MAX_CURSOR_STEP_EVENTS: Int = 256

        fun normalizeRange(start: Int, end: Int): Utf16Range =
            if (start <= end) Utf16Range(start, end) else Utf16Range(end, start)

        fun extractInitialSelection(editorInfo: EditorInfo?): Utf16Range? {
            if (editorInfo == null) return null
            val s = editorInfo.initialSelStart
            val e = editorInfo.initialSelEnd
            if (s < 0 || e < 0) return null
            return normalizeRange(s, e)
        }

        fun fnv1a64(text: String): Long {
            var hash = -0x340d631b7bdddcdbL
            for (i in text.indices) {
                hash = hash xor text[i].code.toLong()
                hash *= 0x100000001b3L
            }
            return hash
        }
    }
}
