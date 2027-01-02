package com.typeneo.ime.panels

import android.content.Context
import android.graphics.Rect
import android.view.Choreographer
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.typeneo.contracts.ClipboardStorePort
import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.SubPanelHost
import com.typeneo.contracts.ThemeTokens
import com.typeneo.contracts.Utf16Range
import com.typeneo.contracts.WriteOutcome
import com.typeneo.ime.guard.GraphemeStepper
import com.typeneo.settings.SpringSegmentedControl

enum class BigBangMode(val label: String) {
    CHAR("逐字"),
    WORD("分词"),
}

/**
 * Single BigBang token backed by exact UTF-16 offsets `[startUtf16, endUtf16)` into the
 * original source string so 100% of newlines (`\n`, `\r\n`, `\r`), spaces, and tabs are preserved.
 */
data class BigBangToken(
    val index: Int,
    val raw: String,
    val display: String,
    val isNewline: Boolean,
    val startUtf16: Int,
    val endUtf16: Int,
)

object BigBangTokenizer {

    fun tokenize(text: String, mode: BigBangMode): List<BigBangToken> {
        if (text.isEmpty()) return emptyList()
        val tokens = ArrayList<BigBangToken>()
        var pos = 0
        val len = text.length

        while (pos < len) {
            val ch = text[pos]
            if (ch == '\r') {
                val end = if (pos + 1 < len && text[pos + 1] == '\n') pos + 2 else pos + 1
                val raw = text.substring(pos, end)
                tokens.add(BigBangToken(tokens.size, raw, "↵", true, pos, end))
                pos = end
                continue
            }
            if (ch == '\n') {
                val end = pos + 1
                tokens.add(BigBangToken(tokens.size, "\n", "↵", true, pos, end))
                pos = end
                continue
            }

            // Collect contiguous non-newline segment
            val lineStart = pos
            while (pos < len && text[pos] != '\n' && text[pos] != '\r') {
                pos++
            }
            val lineEnd = pos
            val line = text.substring(lineStart, lineEnd)

            if (mode == BigBangMode.CHAR) {
                var i = 0
                while (i < line.length) {
                    val next = GraphemeStepper.nextBoundary(line, i).coerceAtLeast(i + 1)
                    val raw = line.substring(i, next)
                    val display = formatWhitespaceDisplay(raw)
                    tokens.add(
                        BigBangToken(
                            index = tokens.size,
                            raw = raw,
                            display = display,
                            isNewline = false,
                            startUtf16 = lineStart + i,
                            endUtf16 = lineStart + next,
                        ),
                    )
                    i = next
                }
            } else {
                var i = 0
                while (i < line.length) {
                    val c = line[i]
                    val next = when {
                        isHorizontalWhitespace(c) -> {
                            var p = i + 1
                            while (p < line.length && isHorizontalWhitespace(line[p])) p++
                            p
                        }

                        isAsciiWordChar(c) -> {
                            var p = i + 1
                            while (p < line.length && isAsciiWordChar(line[p])) p++
                            p
                        }

                        isCjk(c) -> {
                            var p = i + 1
                            if (p < line.length && isCjk(line[p])) p++
                            p
                        }

                        else -> GraphemeStepper.nextBoundary(line, i).coerceAtLeast(i + 1)
                    }
                    val raw = line.substring(i, next)
                    val display = formatWhitespaceDisplay(raw)
                    tokens.add(
                        BigBangToken(
                            index = tokens.size,
                            raw = raw,
                            display = display,
                            isNewline = false,
                            startUtf16 = lineStart + i,
                            endUtf16 = lineStart + next,
                        ),
                    )
                    i = next
                }
            }
        }
        return tokens
    }

    private fun isHorizontalWhitespace(c: Char): Boolean = c == ' ' || c == '\t' || c == '\u3000'

    private fun isAsciiWordChar(c: Char): Boolean =
        c in 'a'..'z' || c in 'A'..'Z' || c in '0'..'9' || c == '_' || c == '-' || c == '.' || c == '@'

    private fun isCjk(c: Char): Boolean = c in '\u4E00'..'\u9FFF'

    private fun formatWhitespaceDisplay(raw: String): String {
        if (raw.all { isHorizontalWhitespace(it) }) {
            return buildString {
                for (c in raw) {
                    append(if (c == '\t') '⇥' else '␣')
                }
            }
        }
        return raw
    }
}

/**
 * Pure Kotlin deterministic reading-order contiguous range selector for BigBang.
 */
class BigBangSelectionController(
    val originatingTarget: InputTarget,
    val sourceText: String,
    initialMode: BigBangMode = BigBangMode.CHAR,
) {
    var mode: BigBangMode = initialMode
        private set

    var tokens: List<BigBangToken> = BigBangTokenizer.tokenize(sourceText, initialMode)
        private set

    private val _selected = LinkedHashSet<Int>()
    val selectedIndices: Set<Int>
        get() = _selected.toSet()

    private var dragging: Boolean = false
    private var paintSelect: Boolean = true
    private var anchorIndex: Int = -1
    private var baseSelection: Set<Int> = emptySet()

    val isDragging: Boolean
        get() = dragging

    fun setMode(newMode: BigBangMode) {
        if (mode == newMode) return
        mode = newMode
        tokens = BigBangTokenizer.tokenize(sourceText, newMode)
        _selected.clear()
        onPointerCancel()
    }

    fun onPointerDown(tokenIndex: Int) {
        if (tokenIndex !in tokens.indices) return
        dragging = true
        anchorIndex = tokenIndex
        paintSelect = !_selected.contains(tokenIndex)
        baseSelection = _selected.toSet()
        applyReadingRange(tokenIndex)
    }

    fun onPointerMove(tokenIndex: Int?) {
        if (!dragging || tokenIndex == null || tokenIndex !in tokens.indices) return
        applyReadingRange(tokenIndex)
    }

    fun onPointerUp() {
        stopDrag()
    }

    fun onPointerCancel() {
        stopDrag()
    }

    private fun stopDrag() {
        dragging = false
        anchorIndex = -1
        baseSelection = emptySet()
    }

    private fun applyReadingRange(toIndex: Int) {
        val lo = minOf(anchorIndex, toIndex)
        val hi = maxOf(anchorIndex, toIndex)
        _selected.clear()
        _selected.addAll(baseSelection)
        for (idx in lo..hi) {
            if (paintSelect) _selected.add(idx) else _selected.remove(idx)
        }
    }

    fun selectAll() {
        _selected.clear()
        for (i in tokens.indices) {
            _selected.add(i)
        }
    }

    fun clearSelection() {
        _selected.clear()
    }

    /**
     * Exact original UTF-16 offset slicing preserving 100% of newlines & spaces.
     */
    fun selectedRanges(): List<Utf16Range> {
        if (_selected.isEmpty()) return emptyList()
        val sorted = _selected.sorted()
        val ranges = mutableListOf<Utf16Range>()
        var runStart = tokens[sorted[0]].startUtf16
        var runEnd = tokens[sorted[0]].endUtf16
        for (k in 1 until sorted.size) {
            val tok = tokens[sorted[k]]
            if (tok.startUtf16 == runEnd) {
                runEnd = tok.endUtf16
            } else {
                ranges.add(Utf16Range(runStart, runEnd))
                runStart = tok.startUtf16
                runEnd = tok.endUtf16
            }
        }
        ranges.add(Utf16Range(runStart, runEnd))
        return ranges
    }

    fun selectedText(): String {
        val ranges = selectedRanges()
        if (ranges.isEmpty()) return ""
        if (ranges.size == 1) {
            return sourceText.substring(ranges[0].start, ranges[0].end)
        }
        val sb = StringBuilder()
        for (range in ranges) {
            sb.append(sourceText, range.start, range.end)
        }
        return sb.toString()
    }

    fun selectedGraphemeCount(): Int = GraphemeStepper.countGraphemes(selectedText())

    fun copySelected(
        systemClipboard: SystemClipboardPort,
        clipboardStore: ClipboardStorePort,
        policy: InputCapabilityPolicy,
        sensitiveDetector: (String) -> Boolean = { false },
    ): String {
        val txt = selectedText()
        if (txt.isEmpty()) return ""
        systemClipboard.setText(txt)
        if (policy.allowClipHistoryWrite) {
            clipboardStore.recordCopy(txt, sensitiveDetector(txt), policy)
        }
        return txt
    }

    fun commitSelected(
        dispatcher: InputActionDispatcher,
        subPanelHost: SubPanelHost,
    ): WriteOutcome? {
        val txt = selectedText()
        if (txt.isEmpty()) {
            subPanelHost.showToast("请先滑动选择文字")
            return null
        }
        dispatcher.onExternalOrManualEdit(originatingTarget, "big_bang_commit")
        val outcome = dispatcher.commitText(originatingTarget, txt, 1)
        subPanelHost.closeToActiveKeyboard()
        subPanelHost.showToast("已保排版上屏 ${GraphemeStepper.countGraphemes(txt)} 字")
        return outcome
    }
}

/**
 * Abstraction for frame scheduling so [EdgeDwellAutoScroller] is 100% JVM unit-testable.
 */
interface FrameLoopScheduler {
    fun scheduleNext(callback: () -> Unit)
    fun cancel()
}

/**
 * Edge-dwell continuous auto-scroll loop controller:
 * - Starts scrolling only when pointer stays inside top or bottom edge zone for [dwellThresholdMs];
 * - Continues scrolling on each frame tick while pointer dwells in edge zone;
 * - Stops IMMEDIATELY on `ACTION_UP`, `ACTION_CANCEL`, or when pointer leaves the edge zone.
 */
class EdgeDwellAutoScroller(
    private val edgeZonePx: Float,
    private val stepPxPerTick: Float,
    private val dwellThresholdMs: Long = 120L,
    private val scheduler: FrameLoopScheduler,
    private val onScrollDelta: (deltaY: Float) -> Unit,
    private val onResamplePointer: () -> Unit = {},
) {
    var pendingDirection: Int = 0
        private set

    var activeDirection: Int = 0
        private set

    var isScrolling: Boolean = false
        private set

    var dwellStartMs: Long? = null
        private set

    private var frameScheduled: Boolean = false
    private var dragging: Boolean = false

    fun onPointerDown() {
        dragging = true
        resetEdgeState()
    }

    fun onPointerMove(y: Float, containerTop: Float, containerBottom: Float, nowMs: Long) {
        if (!dragging) return
        val dir = when {
            y < containerTop + edgeZonePx -> -1
            y > containerBottom - edgeZonePx -> 1
            else -> 0
        }
        if (dir == 0) {
            // Immediately stop scrolling upon leaving edge zone
            resetEdgeState()
            return
        }
        if (dir != pendingDirection) {
            pendingDirection = dir
            dwellStartMs = nowMs
            activeDirection = 0
            isScrolling = false
        }
        if (dwellThresholdMs <= 0L) {
            isScrolling = true
            activeDirection = dir
        }
        ensureFrameScheduled()
    }

    fun onFrameTick(nowMs: Long) {
        frameScheduled = false
        if (!dragging || pendingDirection == 0) {
            resetEdgeState()
            return
        }
        val start = dwellStartMs ?: nowMs
        if (nowMs - start >= dwellThresholdMs) {
            isScrolling = true
            activeDirection = pendingDirection
            onScrollDelta(activeDirection * stepPxPerTick)
            onResamplePointer()
        }
        if (dragging && pendingDirection != 0) {
            ensureFrameScheduled()
        }
    }

    fun onPointerUp() {
        dragging = false
        resetEdgeState()
    }

    fun onPointerCancel() {
        dragging = false
        resetEdgeState()
    }

    private fun resetEdgeState() {
        pendingDirection = 0
        activeDirection = 0
        isScrolling = false
        dwellStartMs = null
        if (frameScheduled) {
            frameScheduled = false
            scheduler.cancel()
        }
    }

    private fun ensureFrameScheduled() {
        if (!frameScheduled) {
            frameScheduled = true
            scheduler.scheduleNext { /* caller invokes onFrameTick(nowMs) */ }
        }
    }
}

class ChoreographerFrameScheduler(
    private val onTick: (frameTimeMs: Long) -> Unit,
) : FrameLoopScheduler {
    private var choreographerCallback: Choreographer.FrameCallback? = null

    override fun scheduleNext(callback: () -> Unit) {
        val cb = Choreographer.FrameCallback { frameTimeNanos ->
            choreographerCallback = null
            onTick(frameTimeNanos / 1_000_000L)
        }
        choreographerCallback = cb
        Choreographer.getInstance().postFrameCallback(cb)
    }

    override fun cancel() {
        choreographerCallback?.let { Choreographer.getInstance().removeFrameCallback(it) }
        choreographerCallback = null
    }
}

/**
 * Simple wrapping line container so BigBang tokens render in natural reading order
 * with explicit line breaks for `\n` / `\r\n`.
 */
private class TokenFlowLayout(context: Context, private val hGap: Int, private val vGap: Int) : ViewGroup(context) {
    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val maxWidth = MeasureSpec.getSize(widthMeasureSpec) - paddingLeft - paddingRight
        var curX = 0
        var curY = 0
        var rowHeight = 0

        for (i in 0 until childCount) {
            val child = getChildAt(i)
            if (child.tag == TAG_LINE_BREAK) {
                curX = 0
                curY += rowHeight + vGap
                rowHeight = 0
                child.measure(
                    MeasureSpec.makeMeasureSpec(0, MeasureSpec.EXACTLY),
                    MeasureSpec.makeMeasureSpec(0, MeasureSpec.EXACTLY),
                )
                continue
            }
            measureChild(child, widthMeasureSpec, heightMeasureSpec)
            val cw = child.measuredWidth
            val ch = child.measuredHeight
            if (curX > 0 && curX + cw > maxWidth) {
                curX = 0
                curY += rowHeight + vGap
                rowHeight = 0
            }
            curX += cw + hGap
            rowHeight = maxOf(rowHeight, ch)
        }
        val totalHeight = paddingTop + paddingBottom + curY + rowHeight
        setMeasuredDimension(
            resolveSize(MeasureSpec.getSize(widthMeasureSpec), widthMeasureSpec),
            resolveSize(totalHeight, heightMeasureSpec),
        )
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        val maxWidth = r - l - paddingLeft - paddingRight
        var curX = paddingLeft
        var curY = paddingTop
        var rowHeight = 0

        for (i in 0 until childCount) {
            val child = getChildAt(i)
            if (child.tag == TAG_LINE_BREAK) {
                curX = paddingLeft
                curY += rowHeight + vGap
                rowHeight = 0
                child.layout(curX, curY, curX, curY)
                continue
            }
            val cw = child.measuredWidth
            val ch = child.measuredHeight
            if (curX > paddingLeft && (curX - paddingLeft) + cw > maxWidth) {
                curX = paddingLeft
                curY += rowHeight + vGap
                rowHeight = 0
            }
            child.layout(curX, curY, curX + cw, curY + ch)
            curX += cw + hGap
            rowHeight = maxOf(rowHeight, ch)
        }
    }

    companion object {
        const val TAG_LINE_BREAK = "bb_line_break"
    }
}

class BigBangPanelView(
    context: Context,
    private val controller: BigBangSelectionController,
    private val dispatcher: InputActionDispatcher,
    private val clipboardStore: ClipboardStorePort,
    private val systemClipboard: SystemClipboardPort,
    private val subPanelHost: SubPanelHost,
    private var tokens: ThemeTokens,
) : LinearLayout(context) {

    private val modeSegment: SpringSegmentedControl
    private val statusText = TextView(context)
    private val density = resources.displayMetrics.density
    private val flow = TokenFlowLayout(context, PanelTheme.dp(5, density), PanelTheme.dp(5, density))
    private val scrollView = ScrollView(context)
    private val tokenViews = mutableListOf<TextView>()
    private val footerButtons = mutableListOf<Pair<Button, Boolean>>()

    private var lastTouchX: Float = 0f
    private var lastTouchY: Float = 0f
    private val hitRect = Rect()

    private var edgeScroller: EdgeDwellAutoScroller? = null

    init {
        edgeScroller = EdgeDwellAutoScroller(
            edgeZonePx = PanelTheme.dp(24, density).toFloat(),
            stepPxPerTick = PanelTheme.dp(7, density).toFloat(),
            dwellThresholdMs = 120L,
            scheduler = ChoreographerFrameScheduler { nowMs -> edgeScroller?.onFrameTick(nowMs) },
            onScrollDelta = { delta -> scrollView.scrollBy(0, delta.toInt()) },
            onResamplePointer = {
                hitTestTokenIndex(lastTouchX, lastTouchY)?.let { idx ->
                    controller.onPointerMove(idx)
                    syncSelectionVisuals()
                }
            },
        )
        orientation = VERTICAL
        background = PanelTheme.panelBackground(tokens)
        val pad = PanelTheme.dp(6, density)
        setPadding(pad, pad, pad, PanelTheme.dp(4, density))

        val head = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(6, density)
            }
        }
        modeSegment = SpringSegmentedControl(
            context = context,
            options = listOf(BigBangMode.CHAR.name to BigBangMode.CHAR.label, BigBangMode.WORD.name to BigBangMode.WORD.label),
            initialSelectedKey = controller.mode.name,
            trackBgColor = PanelTheme.railBg(tokens),
            thumbBgColor = PanelTheme.surface(tokens),
            activeTextColor = PanelTheme.text(tokens),
            inactiveTextColor = PanelTheme.sub(tokens),
            thumbStrokeColor = PanelTheme.border(tokens),
            compact = true,
            onSelected = { key ->
                val mode = BigBangMode.entries.firstOrNull { it.name == key } ?: BigBangMode.CHAR
                controller.setMode(mode)
                rebuildTokens()
            },
        ).apply {
            layoutParams = LayoutParams(PanelTheme.dp(112, density), LayoutParams.WRAP_CONTENT).apply {
                marginEnd = PanelTheme.dp(8, density)
            }
        }
        head.addView(modeSegment)
        statusText.apply {
            textSize = 11.5f
            maxLines = 1
            ellipsize = android.text.TextUtils.TruncateAt.END
            setTextColor(PanelTheme.sub(tokens))
            layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f)
        }
        head.addView(statusText)
        addView(head)

        val fPad = PanelTheme.dp(8, density)
        flow.setPadding(fPad, fPad, fPad, fPad)
        scrollView.apply {
            isVerticalScrollBarEnabled = false
            background = PanelTheme.roundedBg(
                PanelTheme.surface(tokens),
                14f,
                density,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.5f,
            )
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f).apply {
                bottomMargin = PanelTheme.dp(6, density)
            }
            addView(flow)
            setOnTouchListener { _, event -> handlePointerEvent(event) }
        }
        addView(scrollView)

        val footer = LinearLayout(context).apply {
            orientation = HORIZONTAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, PanelTheme.dp(36, density))
        }
        footer.addView(makeFooterBtn("清空", false, hasTrailingGap = true) {
            controller.clearSelection()
            syncSelectionVisuals()
        })
        footer.addView(makeFooterBtn("全选", false, hasTrailingGap = true) {
            controller.selectAll()
            syncSelectionVisuals()
        })
        footer.addView(makeFooterBtn("复制", false, hasTrailingGap = true) {
            val txt = controller.copySelected(systemClipboard, clipboardStore, dispatcher.currentPolicy())
            if (txt.isEmpty()) subPanelHost.showToast("请先滑动选择文字")
            else subPanelHost.showToast("已复制：${txt.replace("\n", "↵").take(16)}")
        })
        footer.addView(makeFooterBtn("上屏", true, hasTrailingGap = false) {
            controller.commitSelected(dispatcher, subPanelHost)
        })
        addView(footer)

        rebuildTokens()
    }

    fun updateTokens(newTokens: ThemeTokens) {
        tokens = newTokens
        background = PanelTheme.panelBackground(tokens)
        modeSegment.updateColors(
            trackBgColor = PanelTheme.railBg(tokens),
            thumbBgColor = PanelTheme.surface(tokens),
            activeTextColor = PanelTheme.text(tokens),
            inactiveTextColor = PanelTheme.sub(tokens),
            thumbStrokeColor = PanelTheme.border(tokens),
        )
        scrollView.background = PanelTheme.roundedBg(
            PanelTheme.surface(tokens),
            14f,
            density,
            strokeColor = PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
        )
        footerButtons.forEach { (btn, primary) ->
            btn.setTextColor(if (primary) PanelTheme.onAccent(tokens) else PanelTheme.text(tokens))
            btn.background = PanelTheme.pressableRoundedBg(
                color = if (primary) PanelTheme.accent(tokens) else PanelTheme.surface(tokens),
                radiusDp = 10f,
                density = density,
                strokeColor = if (primary) null else PanelTheme.border(tokens),
                strokeWidthDp = 0.5f,
            )
        }
        syncSelectionVisuals()
    }

    private fun handlePointerEvent(event: MotionEvent): Boolean {
        lastTouchX = event.x
        lastTouchY = event.y
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                parent?.requestDisallowInterceptTouchEvent(true)
                edgeScroller?.onPointerDown()
                val idx = hitTestTokenIndex(event.x, event.y) ?: return false
                controller.onPointerDown(idx)
                syncSelectionVisuals()
                return true
            }

            MotionEvent.ACTION_MOVE -> {
                if (!controller.isDragging) return false
                edgeScroller?.onPointerMove(
                    y = event.y,
                    containerTop = 0f,
                    containerBottom = scrollView.height.toFloat(),
                    nowMs = event.eventTime,
                )
                hitTestTokenIndex(event.x, event.y)?.let { idx ->
                    controller.onPointerMove(idx)
                    syncSelectionVisuals()
                }
                return true
            }

            MotionEvent.ACTION_UP -> {
                edgeScroller?.onPointerUp()
                controller.onPointerUp()
                parent?.requestDisallowInterceptTouchEvent(false)
                return true
            }

            MotionEvent.ACTION_CANCEL -> {
                edgeScroller?.onPointerCancel()
                controller.onPointerCancel()
                parent?.requestDisallowInterceptTouchEvent(false)
                return true
            }
        }
        return false
    }

    private fun hitTestTokenIndex(scrollX: Float, scrollY: Float): Int? {
        val contentX = (scrollX + scrollView.scrollX).toInt()
        val contentY = (scrollY + scrollView.scrollY).toInt()
        for (i in tokenViews.indices) {
            val view = tokenViews[i]
            view.getHitRect(hitRect)
            if (hitRect.contains(contentX, contentY)) {
                return i
            }
        }
        return null
    }

    private fun rebuildTokens() {
        flow.removeAllViews()
        tokenViews.clear()
        if (controller.tokens.isEmpty()) {
            flow.addView(TextView(context).apply {
                text = "暂无可炸词文本，请先复制或输入内容"
                textSize = 12.5f
                gravity = Gravity.CENTER
                setTextColor(PanelTheme.sub(tokens))
                setPadding(PanelTheme.dp(8, density), PanelTheme.dp(28, density), PanelTheme.dp(8, density), PanelTheme.dp(28, density))
            })
            syncSelectionVisuals()
            return
        }
        controller.tokens.forEach { tok ->
            val tv = TextView(context).apply {
                text = tok.display
                textSize = if (tok.isNewline) 11f else 13.5f
                gravity = Gravity.CENTER
                minWidth = PanelTheme.dp(if (tok.isNewline) 24 else 28, density)
                height = PanelTheme.dp(31, density)
                setPadding(PanelTheme.dp(8, density), 0, PanelTheme.dp(8, density), 0)
            }
            tokenViews.add(tv)
            flow.addView(tv)
            if (tok.isNewline) {
                flow.addView(View(context).apply { tag = TokenFlowLayout.TAG_LINE_BREAK })
            }
        }
        syncSelectionVisuals()
    }

    private fun syncSelectionVisuals() {
        val selected = controller.selectedIndices
        controller.tokens.forEachIndexed { idx, tok ->
            val tv = tokenViews[idx]
            val isSel = selected.contains(idx)
            tv.setTextColor(
                when {
                    isSel -> PanelTheme.onAccent(tokens)
                    tok.isNewline -> PanelTheme.sub(tokens)
                    else -> PanelTheme.text(tokens)
                },
            )
            tv.background = PanelTheme.roundedBg(
                when {
                    isSel -> PanelTheme.accent(tokens)
                    tok.isNewline -> 0x00000000
                    else -> PanelTheme.bg(tokens)
                },
                8f,
                density,
                strokeColor = if (!isSel && !tok.isNewline) PanelTheme.border(tokens) else null,
                strokeWidthDp = 0.5f,
            )
        }
        val text = controller.selectedText()
        if (text.isEmpty()) {
            statusText.text = "按住拖动连续选择（贴边自动滚动）"
            statusText.setTextColor(PanelTheme.sub(tokens))
        } else {
            val preview = text.replace("\r\n", "↵").replace("\n", "↵").replace("\r", "↵")
            statusText.text = "已选 ${controller.selectedGraphemeCount()} 字：$preview"
            statusText.setTextColor(PanelTheme.accent(tokens))
        }
    }

    private fun makeFooterBtn(label: String, primary: Boolean, hasTrailingGap: Boolean, onClick: () -> Unit): Button =
        PanelTheme.flatButton(
            context = context,
            label = label,
            textColor = if (primary) PanelTheme.onAccent(tokens) else PanelTheme.text(tokens),
            bgColor = if (primary) PanelTheme.accent(tokens) else PanelTheme.surface(tokens),
            radiusDp = 10f,
            density = density,
            textSizeSp = 12.5f,
            strokeColor = if (primary) null else PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
            onClick = onClick,
        ).apply {
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f).apply {
                marginEnd = if (hasTrailingGap) PanelTheme.dp(6, density) else 0
            }
            footerButtons.add(this to primary)
        }
}
