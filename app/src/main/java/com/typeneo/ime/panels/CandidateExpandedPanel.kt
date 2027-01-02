package com.typeneo.ime.panels

import android.content.Context
import android.graphics.Color
import android.graphics.Typeface
import android.text.TextUtils
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.GridLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.typeneo.contracts.ThemeTokens
import com.typeneo.ime.topbar.TopBarUiState

/**
 * Equal-height expanded candidate panel matching HTML `#panelCandExp` (`.exp-wrap`):
 * - Left 52dp syllable filter rail (shown when `sylRailPolicy != HIDDEN`)
 * - Right 4-column adaptive candidate grid (`len >= 5` spans 4, `len >= 3` spans 2, else 1)
 */
class CandidateExpandedPanelView(
    context: Context,
    private var tokens: ThemeTokens,
    private var showSyllableRail: Boolean,
    private val onSyllableClick: (slot: Int, code: String, wasLocked: Boolean) -> Unit,
    private val onUnlockClick: (slot: Int) -> Unit,
    private val onCandidateClick: (candidateId: Long) -> Unit,
) : LinearLayout(context) {

    private val railScroll: ScrollView
    private val railContainer: LinearLayout
    private val gridScroll: ScrollView
    private val candGrid: GridLayout

    init {
        val d = resources.displayMetrics.density
        orientation = HORIZONTAL
        setPadding(PanelTheme.dp(6, d), PanelTheme.dp(4, d), PanelTheme.dp(6, d), PanelTheme.dp(4, d))
        background = PanelTheme.panelBackground(tokens)

        railContainer = LinearLayout(context).apply {
            orientation = VERTICAL
            setPadding(PanelTheme.dp(4, d), PanelTheme.dp(4, d), PanelTheme.dp(4, d), PanelTheme.dp(4, d))
        }
        railScroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            clipChildren = true
            clipToPadding = true
            background = PanelTheme.roundedBg(
                railBgColor(tokens),
                12f,
                d,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.5f,
            )
            layoutParams = LayoutParams(PanelTheme.dp(56, d), LayoutParams.MATCH_PARENT).apply {
                marginEnd = PanelTheme.dp(6, d)
            }
            addView(railContainer, ViewGroup.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT))
        }
        addView(railScroll)

        candGrid = GridLayout(context).apply {
            columnCount = 4
            useDefaultMargins = false
        }
        gridScroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            clipChildren = true
            clipToPadding = true
            layoutParams = LayoutParams(0, LayoutParams.MATCH_PARENT, 1f)
            addView(candGrid, ViewGroup.LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT))
        }
        addView(gridScroll)
    }

    fun update(state: TopBarUiState, nextTokens: ThemeTokens, showRail: Boolean) {
        tokens = nextTokens
        showSyllableRail = showRail
        val d = resources.displayMetrics.density
        background = PanelTheme.panelBackground(tokens)

        // Left syllable filter rail
        railScroll.visibility = if (showSyllableRail) View.VISIBLE else View.GONE
        railScroll.background = PanelTheme.roundedBg(
            railBgColor(tokens),
            12f,
            d,
            strokeColor = PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
        )
        railContainer.removeAllViews()
        val slot = state.activeSyllableSlot
        val opts = state.activeSyllableOptions
        if (showSyllableRail && slot != null) {
            val hasLock = opts.any { it.isLocked }
            if (hasLock) {
                val unlockBtn = TextView(context).apply {
                    text = "解锁"
                    textSize = 10.5f
                    gravity = Gravity.CENTER
                    setTextColor(0xFFE5484D.toInt())
                    background = PanelTheme.pressableRoundedBg(0x14E5484D, 8f, d)
                    setPadding(PanelTheme.dp(2, d), PanelTheme.dp(6, d), PanelTheme.dp(2, d), PanelTheme.dp(6, d))
                    layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                        bottomMargin = PanelTheme.dp(3, d)
                    }
                    setOnClickListener { onUnlockClick(slot) }
                }
                railContainer.addView(unlockBtn)
            }
            for (opt in opts) {
                val btn = TextView(context).apply {
                    text = opt.displayPinyin
                    textSize = 12f
                    gravity = Gravity.CENTER
                    typeface = if (opt.isLocked) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
                    setTextColor(if (opt.isLocked) PanelTheme.onAccent(tokens) else PanelTheme.text(tokens))
                    background = if (opt.isLocked) {
                        PanelTheme.pressableRoundedBg(PanelTheme.accent(tokens), 8f, d)
                    } else {
                        PanelTheme.pressableRoundedBg(0x00000000, 8f, d)
                    }
                    setPadding(PanelTheme.dp(2, d), PanelTheme.dp(6, d), PanelTheme.dp(2, d), PanelTheme.dp(6, d))
                    layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                        bottomMargin = PanelTheme.dp(3, d)
                    }
                    setOnClickListener { onSyllableClick(slot, opt.code, opt.isLocked) }
                }
                railContainer.addView(btn)
            }
        }

        // Right 4-column adaptive candidate grid
        candGrid.removeAllViews()
        var col = 0
        var row = 0
        val gap = PanelTheme.dp(5, d)
        for (cand in state.candidates) {
            val len = cand.text.codePointCount(0, cand.text.length)
            val span = when {
                len >= 5 -> 4
                len >= 3 -> 2
                else -> 1
            }
            if (col + span > 4) {
                row++
                col = 0
            }
            val isFirst = cand.candidateId.toLong() == state.defaultCandidateId
            val cell = TextView(context).apply {
                text = cand.text
                textSize = 15.5f
                typeface = if (isFirst) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
                setTextColor(if (isFirst) PanelTheme.accent(tokens) else PanelTheme.text(tokens))
                gravity = if (span == 4) Gravity.CENTER_VERTICAL or Gravity.START else Gravity.CENTER
                minHeight = PanelTheme.dp(40, d)
                setPadding(PanelTheme.dp(8, d), PanelTheme.dp(6, d), PanelTheme.dp(8, d), PanelTheme.dp(6, d))
                background = PanelTheme.pressableRoundedBg(
                    if (isFirst) PanelTheme.accentSoft(tokens) else PanelTheme.surface(tokens),
                    10f,
                    d,
                    strokeColor = if (isFirst) PanelTheme.accent(tokens) else PanelTheme.border(tokens),
                    strokeWidthDp = if (isFirst) 0.9f else 0.5f,
                )
                elevation = if (Color.alpha(PanelTheme.surface(tokens)) == 255) d else 0f
                maxLines = 2
                ellipsize = TextUtils.TruncateAt.END
                setOnClickListener { onCandidateClick(cand.candidateId.toLong()) }
            }
            val lp = GridLayout.LayoutParams(
                GridLayout.spec(row, 1),
                GridLayout.spec(col, span, span.toFloat()),
            ).apply {
                width = 0
                height = ViewGroup.LayoutParams.WRAP_CONTENT
                setMargins(0, 0, if (col + span < 4) gap else 0, gap)
            }
            candGrid.addView(cell, lp)
            col += span
            if (col >= 4) {
                row++
                col = 0
            }
        }
    }

    private fun railBgColor(t: ThemeTokens): Int = PanelTheme.railBg(t)
}
