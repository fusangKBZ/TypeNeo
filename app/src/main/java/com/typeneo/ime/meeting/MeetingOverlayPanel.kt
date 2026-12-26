package com.typeneo.ime.meeting

import android.content.Context
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.text.InputType
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.view.inputmethod.InputMethodManager
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import com.typeneo.ime.panels.PanelTheme
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch

/**
 * Standalone draggable/collapsible `TYPE_APPLICATION_OVERLAY` meeting transcript card.
 * Works over ANY app regardless of keyboard visibility.
 */
class MeetingOverlayPanel(
    private val context: Context,
    private val controller: MeetingRecorderController,
    private val onMinimize: () -> Unit = {},
) {
    private val appCtx = context.applicationContext ?: context
    private val windowManager = appCtx.getSystemService(Context.WINDOW_SERVICE) as? WindowManager
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    private var rootView: LinearLayout? = null
    private var params: WindowManager.LayoutParams? = null
    private var collectJob: Job? = null

    private var timerText: TextView? = null
    private var statusText: TextView? = null
    private var levelBarFill: View? = null
    private var transcriptList: LinearLayout? = null
    private var transcriptScroll: ScrollView? = null
    private var summaryContainer: LinearLayout? = null
    private var summaryText: TextView? = null
    private var errorText: TextView? = null
    private var recordBtn: Button? = null
    private var renameBar: LinearLayout? = null
    private var renameInput: EditText? = null
    private var renameTargetSpeakerId: String? = null
    private var lastSegments: List<MeetingSegment>? = null
    private var lastSpeakerNames: Map<String, String>? = null
    private var lastPartialText: String? = null

    val isShowing: Boolean
        get() = rootView != null

    fun toggle(autoStart: Boolean = true) {
        if (isShowing) hide() else show(autoStart = autoStart)
    }

    fun show(autoStart: Boolean = true) {
        val wm = windowManager ?: return
        if (rootView != null) return
        val d = appCtx.resources.displayMetrics.density

        val card = LinearLayout(appCtx).apply {
            orientation = LinearLayout.VERTICAL
            elevation = 14f * d
            background = GradientDrawable().apply {
                setColor(0xFAFFFFFF.toInt())
                cornerRadius = 18f * d
                setStroke(dp(1, d).coerceAtLeast(1), 0xFFDCE3EE.toInt())
            }
        }

        // Draggable Header
        val header = LinearLayout(appCtx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(14, d), dp(10, d), dp(10, d), dp(8, d))
            background = GradientDrawable().apply {
                setColor(0xFFF5F8FD.toInt())
                cornerRadii = floatArrayOf(18f * d, 18f * d, 18f * d, 18f * d, 0f, 0f, 0f, 0f)
            }
        }
        val titleCol = LinearLayout(appCtx).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        }
        val titleRow = LinearLayout(appCtx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        titleRow.addView(TextView(appCtx).apply {
            text = "会议实录"
            textSize = 14.5f
            setTypeface(typeface, Typeface.BOLD)
            setTextColor(0xFF0F172A.toInt())
        })
        timerText = TextView(appCtx).apply {
            text = "00:00"
            textSize = 12f
            setTextColor(0xFF1B5FE6.toInt())
            setTypeface(typeface, Typeface.BOLD)
            setPadding(dp(8, d), 0, 0, 0)
        }.also { titleRow.addView(it) }
        titleCol.addView(titleRow)
        statusText = TextView(appCtx).apply {
            text = "点击开始监听并实时转写会议"
            textSize = 10.5f
            setTextColor(0xFF64748B.toInt())
            maxLines = 1
        }.also { titleCol.addView(it) }
        header.addView(titleCol)

        val minBtn = makeHeaderIconButton("—", d) {
            hide()
            onMinimize()
        }
        val closeBtn = makeHeaderIconButton("×", d) {
            controller.stop()
            hide()
        }
        header.addView(minBtn)
        header.addView(closeBtn)
        card.addView(header)

        // Subtle live audio level bar
        val levelTrack = LinearLayout(appCtx).apply {
            setBackgroundColor(0xFFE5ECF6.toInt())
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(3, d))
        }
        levelBarFill = View(appCtx).apply {
            setBackgroundColor(0xFF1B5FE6.toInt())
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT)
        }.also { levelTrack.addView(it) }
        card.addView(levelTrack)

        // Inline speaker rename bar (hidden until user taps a speaker chip)
        renameBar = LinearLayout(appCtx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            visibility = View.GONE
            setBackgroundColor(0xFFEFF4FF.toInt())
            setPadding(dp(10, d), dp(6, d), dp(10, d), dp(6, d))
        }
        renameInput = EditText(appCtx).apply {
            hint = "输入发言人名称"
            textSize = 12.5f
            inputType = InputType.TYPE_CLASS_TEXT
            maxLines = 1
            setTextColor(0xFF0F172A.toInt())
            setHintTextColor(0xFF94A3B8.toInt())
            setBackgroundColor(Color.WHITE)
            setPadding(dp(8, d), dp(4, d), dp(8, d), dp(4, d))
            layoutParams = LinearLayout.LayoutParams(0, dp(32, d), 1f)
        }.also { renameBar?.addView(it) }
        renameBar?.addView(makeActionChip("确定", 0xFF1B5FE6.toInt(), Color.WHITE, d) {
            val id = renameTargetSpeakerId
            val name = renameInput?.text?.toString().orEmpty()
            if (id != null && name.isNotBlank()) {
                controller.renameSpeaker(id, name)
            }
            dismissRenameBar()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(30, d)).apply {
                marginStart = dp(6, d)
            }
        })
        renameBar?.addView(makeActionChip("取消", 0xFFE2E8F0.toInt(), 0xFF334155.toInt(), d) {
            dismissRenameBar()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT, dp(30, d)).apply {
                marginStart = dp(4, d)
            }
        })
        card.addView(renameBar)

        // Error banner
        errorText = TextView(appCtx).apply {
            visibility = View.GONE
            textSize = 11f
            setTextColor(0xFFB91C1C.toInt())
            setBackgroundColor(0xFFFEF2F2.toInt())
            setPadding(dp(12, d), dp(5, d), dp(12, d), dp(5, d))
        }.also { card.addView(it) }

        // Body scroll with optional AI Summary + speaker paragraphs
        val bodyContainer = LinearLayout(appCtx).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12, d), dp(8, d), dp(12, d), dp(8, d))
        }
        summaryContainer = LinearLayout(appCtx).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            setPadding(dp(10, d), dp(8, d), dp(10, d), dp(8, d))
            background = GradientDrawable().apply {
                setColor(0xFFF0F6FF.toInt())
                cornerRadius = 10f * d
                setStroke(dp(1, d).coerceAtLeast(1), 0xFFBFDBFE.toInt())
            }
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8, d)
            }
            addView(TextView(appCtx).apply {
                text = "AI 摘要"
                textSize = 11f
                setTypeface(typeface, Typeface.BOLD)
                setTextColor(0xFF1B5FE6.toInt())
            })
            summaryText = TextView(appCtx).apply {
                textSize = 12f
                setTextColor(0xFF1E293B.toInt())
                setPadding(0, dp(3, d), 0, 0)
            }.also { addView(it) }
        }.also { bodyContainer.addView(it) }

        transcriptList = LinearLayout(appCtx).apply {
            orientation = LinearLayout.VERTICAL
        }.also { bodyContainer.addView(it) }

        transcriptScroll = ScrollView(appCtx).apply {
            isVerticalScrollBarEnabled = true
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
            addView(bodyContainer)
        }.also { card.addView(it) }

        // Bottom hairline
        card.addView(View(appCtx).apply {
            setBackgroundColor(0xFFE5ECF6.toInt())
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1, d).coerceAtLeast(1))
        })

        // Bottom action bar
        val actions = LinearLayout(appCtx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8, d), dp(8, d), dp(8, d), dp(8, d))
        }
        recordBtn = makeActionChip("开始监听", 0xFF1B5FE6.toInt(), Color.WHITE, d) {
            val st = controller.state.value
            if (st.isRecording && !st.isPaused) {
                controller.pause()
            } else {
                controller.startOrResume()
            }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(34, d), 1.3f).apply { marginEnd = dp(4, d) }
        }.also { actions.addView(it) }

        actions.addView(makeActionChip("摘要", 0xFFF1F5F9.toInt(), 0xFF0F172A.toInt(), d) {
            controller.generateSummary()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(34, d), 0.9f).apply { marginEnd = dp(4, d) }
        })
        actions.addView(makeActionChip("复制", 0xFFF1F5F9.toInt(), 0xFF0F172A.toInt(), d) {
            val ok = controller.copyMarkdown()
            Toast.makeText(appCtx, if (ok) "已复制 Markdown" else "复制失败", Toast.LENGTH_SHORT).show()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(34, d), 0.85f).apply { marginEnd = dp(4, d) }
        })
        actions.addView(makeActionChip("导出.md", 0xFFEFF4FF.toInt(), 0xFF1B5FE6.toInt(), d) {
            controller.exportMarkdown()
                .onSuccess { p -> Toast.makeText(appCtx, "已导出：$p", Toast.LENGTH_LONG).show() }
                .onFailure { e -> Toast.makeText(appCtx, "导出失败：${e.message}", Toast.LENGTH_SHORT).show() }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(34, d), 1.15f).apply { marginEnd = dp(4, d) }
        })
        actions.addView(makeActionChip("清空", 0xFFFEF2F2.toInt(), 0xFFDC2626.toInt(), d) {
            controller.clear()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(34, d), 0.8f)
        })
        card.addView(actions)

        val overlayType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION")
            WindowManager.LayoutParams.TYPE_PHONE
        }
        val lp = WindowManager.LayoutParams(
            dp(328, d),
            dp(420, d),
            overlayType,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = dp(18, d)
            y = dp(96, d)
        }

        // Enable dragging the panel by its header
        var downRawX = 0f
        var downRawY = 0f
        var startX = lp.x
        var startY = lp.y
        header.setOnTouchListener { _, ev ->
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    downRawX = ev.rawX
                    downRawY = ev.rawY
                    startX = lp.x
                    startY = lp.y
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    lp.x = (startX + (ev.rawX - downRawX).toInt()).coerceAtLeast(0)
                    lp.y = (startY + (ev.rawY - downRawY).toInt()).coerceAtLeast(0)
                    runCatching { wm.updateViewLayout(card, lp) }
                    true
                }
                else -> false
            }
        }

        try {
            wm.addView(card, lp)
            rootView = card
            params = lp
            collectJob = scope.launch {
                controller.state.collectLatest { st -> render(st) }
            }
            if (autoStart) {
                val st = controller.state.value
                if (!st.isRecording || st.isPaused) {
                    controller.startOrResume()
                }
            }
        } catch (_: Throwable) {
            rootView = null
            params = null
        }
    }

    fun hide() {
        collectJob?.cancel()
        collectJob = null
        lastSegments = null
        lastSpeakerNames = null
        lastPartialText = null
        val view = rootView ?: return
        runCatching { windowManager?.removeView(view) }
        rootView = null
        params = null
    }

    private fun render(st: MeetingState) {
        val d = appCtx.resources.displayMetrics.density
        timerText?.text = MeetingMarkdownExporter.formatTimestamp(st.elapsedMs)
        statusText?.text = st.statusText

        val fill = levelBarFill
        val parentW = (fill?.parent as? View)?.width ?: dp(328, d)
        fill?.layoutParams = (fill?.layoutParams as? LinearLayout.LayoutParams)?.apply {
            width = (parentW * st.audioLevel).toInt().coerceIn(0, parentW)
        }

        recordBtn?.apply {
            val active = st.isRecording && !st.isPaused
            text = when {
                active -> "暂停"
                st.isPaused -> "继续"
                else -> "开始监听"
            }
            background = PanelTheme.roundedBg(if (active) 0xFFEF4444.toInt() else 0xFF1B5FE6.toInt(), 8f, d)
            setTextColor(Color.WHITE)
        }

        errorText?.apply {
            if (st.errorMessage.isNullOrBlank()) {
                visibility = View.GONE
            } else {
                text = st.errorMessage
                visibility = View.VISIBLE
            }
        }

        summaryContainer?.apply {
            if (st.summaryMarkdown.isNullOrBlank() && !st.isSummarizing) {
                visibility = View.GONE
            } else {
                visibility = View.VISIBLE
                summaryText?.text = st.summaryMarkdown?.takeIf { it.isNotBlank() } ?: "正在生成摘要..."
            }
        }

        val list = transcriptList ?: return
        val transcriptChanged = st.segments != lastSegments ||
            st.speakerNames != lastSpeakerNames ||
            st.livePartialText != lastPartialText
        if (!transcriptChanged) return
        val prevCount = lastSegments?.size ?: 0
        val shouldScroll = st.segments.size > prevCount || st.livePartialText.isNotBlank()
        lastSegments = st.segments
        lastSpeakerNames = st.speakerNames
        lastPartialText = st.livePartialText

        list.removeAllViews()
        if (st.segments.isEmpty() && st.livePartialText.isBlank()) {
            list.addView(TextView(appCtx).apply {
                text = "点击下方「开始监听」，不同发言人的声音将自动分段展示，支持点击发言人标签改名，完成后可一键导出 Markdown (.md)。"
                textSize = 12.5f
                setTextColor(0xFF94A3B8.toInt())
                gravity = Gravity.CENTER
                setPadding(dp(12, d), dp(48, d), dp(12, d), dp(48, d))
            })
        } else {
            st.segments.forEach { seg ->
                val palette = speakerPalette(seg.speakerId)
                val card = LinearLayout(appCtx).apply {
                    orientation = LinearLayout.VERTICAL
                    setPadding(dp(10, d), dp(7, d), dp(10, d), dp(7, d))
                    background = GradientDrawable().apply {
                        setColor(0xFFF8FAFC.toInt())
                        cornerRadius = 10f * d
                        setStroke(dp(1, d).coerceAtLeast(1), 0xFFE2E8F0.toInt())
                    }
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                    ).apply { bottomMargin = dp(6, d) }
                }
                val topRow = LinearLayout(appCtx).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                }
                topRow.addView(TextView(appCtx).apply {
                    text = "${st.displayNameFor(seg.speakerId)} ✎"
                    textSize = 11f
                    setTypeface(typeface, Typeface.BOLD)
                    setTextColor(palette.second)
                    setPadding(dp(7, d), dp(2, d), dp(7, d), dp(2, d))
                    background = PanelTheme.roundedBg(palette.first, 999f, d)
                    setOnClickListener { openRenameBar(seg.speakerId, st.displayNameFor(seg.speakerId)) }
                })
                topRow.addView(TextView(appCtx).apply {
                    text = MeetingMarkdownExporter.formatTimestamp(seg.startOffsetMs)
                    textSize = 10.5f
                    setTextColor(0xFF94A3B8.toInt())
                    setPadding(dp(6, d), 0, 0, 0)
                })
                card.addView(topRow)
                card.addView(TextView(appCtx).apply {
                    text = seg.text
                    textSize = 13f
                    setTextColor(0xFF0F172A.toInt())
                    setPadding(0, dp(4, d), 0, 0)
                })
                list.addView(card)
            }
            if (st.livePartialText.isNotBlank()) {
                list.addView(TextView(appCtx).apply {
                    text = "识别中：${st.livePartialText}"
                    textSize = 12f
                    setTextColor(0xFF64748B.toInt())
                    setPadding(dp(6, d), dp(2, d), dp(6, d), dp(4, d))
                })
            }
            if (shouldScroll) {
                transcriptScroll?.post { transcriptScroll?.fullScroll(View.FOCUS_DOWN) }
            }
        }
    }

    private fun openRenameBar(speakerId: String, currentName: String) {
        renameTargetSpeakerId = speakerId
        renameInput?.setText(currentName)
        renameInput?.selectAll()
        renameBar?.visibility = View.VISIBLE
        setWindowFocusable(true)
        renameInput?.requestFocus()
        renameInput?.postDelayed({
            val imm = appCtx.getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
            renameInput?.let { imm?.showSoftInput(it, InputMethodManager.SHOW_IMPLICIT) }
        }, 80L)
    }

    private fun dismissRenameBar() {
        val imm = appCtx.getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
        renameInput?.let { imm?.hideSoftInputFromWindow(it.windowToken, 0) }
        renameBar?.visibility = View.GONE
        renameTargetSpeakerId = null
        setWindowFocusable(false)
    }

    private fun setWindowFocusable(focusable: Boolean) {
        val view = rootView ?: return
        val lp = params ?: return
        lp.flags = if (focusable) {
            lp.flags and WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE.inv()
        } else {
            lp.flags or WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
        }
        runCatching { windowManager?.updateViewLayout(view, lp) }
    }

    private fun makeHeaderIconButton(label: String, d: Float, onClick: () -> Unit): TextView =
        TextView(appCtx).apply {
            text = label
            textSize = 16f
            gravity = Gravity.CENTER
            setTextColor(0xFF475569.toInt())
            layoutParams = LinearLayout.LayoutParams(dp(30, d), dp(30, d)).apply { marginStart = dp(4, d) }
            background = PanelTheme.roundedBg(0xFFE8EEF7.toInt(), 8f, d)
            setOnClickListener { onClick() }
        }

    private fun makeActionChip(
        label: String,
        bgColor: Int,
        textColor: Int,
        d: Float,
        onClick: () -> Unit,
    ): Button = PanelTheme.flatButton(
        context = appCtx,
        label = label,
        textColor = textColor,
        bgColor = bgColor,
        radiusDp = 8f,
        density = d,
        textSizeSp = 12f,
        padHDp = 4,
        padVDp = 2,
        onClick = onClick,
    )

    private fun speakerPalette(speakerId: String): Pair<Int, Int> {
        val palettes = listOf(
            0xFFDBEAFE.toInt() to 0xFF1D4ED8.toInt(),
            0xFFDCFCE7.toInt() to 0xFF15803D.toInt(),
            0xFFFEF3C7.toInt() to 0xFFB45309.toInt(),
            0xFFF3E8FF.toInt() to 0xFF7E22CE.toInt(),
            0xFFFFE4E6.toInt() to 0xFFBE123C.toInt(),
            0xFFCFFAFE.toInt() to 0xFF0E7490.toInt(),
        )
        return palettes[(speakerId.hashCode() and 0x7FFFFFFF) % palettes.size]
    }

    private fun dp(v: Int, d: Float): Int = (v * d).toInt()
}
