package com.typeneo.ime.meeting

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.text.InputType
import android.text.TextUtils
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
import com.typeneo.contracts.RouteBinding
import com.typeneo.ime.panels.PanelTheme
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch

/**
 * Standalone draggable/resizable/tap-outside-collapsible `TYPE_APPLICATION_OVERLAY` meeting
 * transcript card with inline ASR engine switcher. Works over ANY app regardless of keyboard
 * visibility.
 */
class MeetingOverlayPanel(
    private val context: Context,
    private val controller: MeetingRecorderController,
    private val onMinimize: () -> Unit = {},
    private val onExpandChanged: (expanded: Boolean) -> Unit = {},
) {
    private val appCtx = context.applicationContext ?: context
    private val windowManager = appCtx.getSystemService(Context.WINDOW_SERVICE) as? WindowManager
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    private var rootView: LinearLayout? = null
    private var params: WindowManager.LayoutParams? = null
    private var collectJob: Job? = null

    private var savedWidthPx: Int? = null
    private var savedHeightPx: Int? = null
    private var savedX: Int? = null
    private var savedY: Int? = null

    private var timerText: TextView? = null
    private var statusText: TextView? = null
    private var enginePill: TextView? = null
    private var whisperPill: TextView? = null
    private var speakerIdBadge: TextView? = null
    private var enginePickerDrawer: LinearLayout? = null
    private var enginePickerScroll: ScrollView? = null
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
    private var lastSpeakerGenders: Map<String, SpeakerGender>? = null
    private var lastNeuralReady: Boolean? = null
    private var lastWhisperOn: Boolean? = null
    private var lastPartialText: String? = null
    private var lastEngines: List<MeetingEngineOption>? = null
    private var lastActiveEngineLabel: String? = null
    private var lastActiveEngineBinding: RouteBinding? = null

    val isShowing: Boolean
        get() = rootView != null

    fun toggle(autoStart: Boolean = true) {
        if (isShowing) hide() else show(autoStart = autoStart)
    }

    fun show(autoStart: Boolean = true) {
        val wm = windowManager ?: return
        if (rootView != null) return
        val dm = appCtx.resources.displayMetrics
        val d = dm.density
        val screenW = dm.widthPixels
        val screenH = dm.heightPixels
        val minW = dp(256, d)
        val maxW = (screenW - dp(16, d)).coerceAtLeast(minW)
        val minH = dp(260, d)
        val maxH = ((screenH * 0.80f).toInt()).coerceAtLeast(minH)

        val initW = (savedWidthPx ?: dp(328, d)).coerceIn(minW, maxW)
        val initH = (savedHeightPx ?: dp(440, d)).coerceIn(minH, maxH)
        val maxX = (screenW - initW).coerceAtLeast(0)
        val maxY = (screenH - initH).coerceAtLeast(0)
        val initX = (savedX ?: dp(18, d)).coerceIn(0, maxX)
        val initY = (savedY ?: dp(96, d)).coerceIn(0, maxY)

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

        val subRow = LinearLayout(appCtx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(3, d), 0, 0)
        }
        enginePill = TextView(appCtx).apply {
            text = "🎙 系统语音 ▾"
            textSize = 10.5f
            setTextColor(0xFF1B5FE6.toInt())
            setTypeface(typeface, Typeface.BOLD)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            maxWidth = dp(120, d)
            setPadding(dp(7, d), dp(2, d), dp(7, d), dp(2, d))
            background = GradientDrawable().apply {
                setColor(0xFFEFF4FF.toInt())
                cornerRadius = 999f * d
                setStroke(dp(1, d).coerceAtLeast(1), 0xFFBFDBFE.toInt())
            }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { marginEnd = dp(5, d) }
            setOnClickListener { toggleEnginePicker() }
        }.also { subRow.addView(it) }

        whisperPill = TextView(appCtx).apply {
            text = "轻声"
            textSize = 10f
            setTextColor(0xFF64748B.toInt())
            setTypeface(typeface, Typeface.BOLD)
            maxLines = 1
            setPadding(dp(6, d), dp(2, d), dp(6, d), dp(2, d))
            background = GradientDrawable().apply {
                setColor(0xFFF1F5F9.toInt())
                cornerRadius = 999f * d
                setStroke(dp(1, d).coerceAtLeast(1), 0xFFCBD5E1.toInt())
            }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { marginEnd = dp(5, d) }
            setOnClickListener {
                val enabled = controller.toggleWhisperPickup()
                val msg = if (enabled) "已开启轻声/远场拾音增强" else "已切换为标准拾音"
                Toast.makeText(appCtx, msg, Toast.LENGTH_SHORT).show()
            }
        }.also { subRow.addView(it) }

        speakerIdBadge = TextView(appCtx).apply {
            text = "轻量声纹"
            textSize = 10f
            setTextColor(0xFF64748B.toInt())
            setTypeface(typeface, Typeface.BOLD)
            maxLines = 1
            setPadding(dp(6, d), dp(2, d), dp(6, d), dp(2, d))
            background = GradientDrawable().apply {
                setColor(0xFFF1F5F9.toInt())
                cornerRadius = 999f * d
                setStroke(dp(1, d).coerceAtLeast(1), 0xFFCBD5E1.toInt())
            }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { marginEnd = dp(6, d) }
            setOnClickListener {
                if (!controller.state.value.neuralSpeakerIdReady) {
                    Toast.makeText(
                        appCtx,
                        "前往「设置 → 离线模型包」下载声纹包可显著提升多人分辨准确度",
                        Toast.LENGTH_LONG,
                    ).show()
                }
            }
        }.also { subRow.addView(it) }

        statusText = TextView(appCtx).apply {
            text = "点击开始监听并实时转写会议"
            textSize = 10.5f
            setTextColor(0xFF64748B.toInt())
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            setPadding(0, dp(2, d), 0, 0)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        titleCol.addView(subRow)
        titleCol.addView(statusText)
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

        // Collapsible inline ASR engine picker drawer
        enginePickerDrawer = LinearLayout(appCtx).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(10, d), dp(6, d), dp(10, d), dp(6, d))
        }
        enginePickerScroll = ScrollView(appCtx).apply {
            visibility = View.GONE
            setBackgroundColor(0xFFF8FAFC.toInt())
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            addView(enginePickerDrawer)
        }.also { card.addView(it) }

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
            setPadding(dp(8, d), dp(8, d), dp(8, d), dp(4, d))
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

        // Slim bottom resize footer row (dedicated grip handle, never overlaps "清空")
        val resizeFooter = LinearLayout(appCtx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(12, d), 0, dp(2, d), dp(2, d))
        }
        resizeFooter.addView(TextView(appCtx).apply {
            text = "拖动右下角调整大小"
            textSize = 9.5f
            setTextColor(0xFF94A3B8.toInt())
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        val resizeHandle = ResizeGripView(appCtx).apply {
            contentDescription = "拖动调整窗口大小"
            layoutParams = LinearLayout.LayoutParams(dp(26, d), dp(26, d))
        }
        resizeFooter.addView(resizeHandle)
        card.addView(resizeFooter)

        val overlayType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION")
            WindowManager.LayoutParams.TYPE_PHONE
        }
        val lp = WindowManager.LayoutParams(
            initW,
            initH,
            overlayType,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
                WindowManager.LayoutParams.FLAG_WATCH_OUTSIDE_TOUCH or
                WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT,
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = initX
            y = initY
        }

        // Tap outside panel auto-collapses to floating circular icon (disabled while renaming)
        card.setOnTouchListener { _, ev ->
            if (ev.actionMasked == MotionEvent.ACTION_OUTSIDE && renameBar?.visibility != View.VISIBLE) {
                hide()
                onMinimize()
                true
            } else {
                false
            }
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
                    val curDm = appCtx.resources.displayMetrics
                    val curMaxX = (curDm.widthPixels - lp.width).coerceAtLeast(0)
                    val curMaxY = (curDm.heightPixels - lp.height).coerceAtLeast(0)
                    lp.x = (startX + (ev.rawX - downRawX).toInt()).coerceIn(0, curMaxX)
                    lp.y = (startY + (ev.rawY - downRawY).toInt()).coerceIn(0, curMaxY)
                    savedX = lp.x
                    savedY = lp.y
                    runCatching { wm.updateViewLayout(card, lp) }
                    true
                }
                else -> false
            }
        }

        // Enable resizing the panel from the bottom-right grip handle
        var resizeDownX = 0f
        var resizeDownY = 0f
        var resizeStartW = lp.width
        var resizeStartH = lp.height
        resizeHandle.setOnTouchListener { _, ev ->
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    resizeDownX = ev.rawX
                    resizeDownY = ev.rawY
                    resizeStartW = lp.width
                    resizeStartH = lp.height
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val curDm = appCtx.resources.displayMetrics
                    val curMinW = dp(256, d)
                    val curMaxW = (curDm.widthPixels - dp(16, d)).coerceAtLeast(curMinW)
                    val curMinH = dp(260, d)
                    val curMaxH = ((curDm.heightPixels * 0.80f).toInt()).coerceAtLeast(curMinH)
                    val nextW = (resizeStartW + (ev.rawX - resizeDownX).toInt()).coerceIn(curMinW, curMaxW)
                    val nextH = (resizeStartH + (ev.rawY - resizeDownY).toInt()).coerceIn(curMinH, curMaxH)
                    lp.width = nextW
                    lp.height = nextH
                    lp.x = lp.x.coerceIn(0, (curDm.widthPixels - lp.width).coerceAtLeast(0))
                    lp.y = lp.y.coerceIn(0, (curDm.heightPixels - lp.height).coerceAtLeast(0))
                    savedWidthPx = nextW
                    savedHeightPx = nextH
                    savedX = lp.x
                    savedY = lp.y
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
            onExpandChanged(true)
            controller.refreshAvailableEngines()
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
            onExpandChanged(false)
        }
    }

    fun hide() {
        val wasShowing = rootView != null
        collectJob?.cancel()
        collectJob = null
        if (renameBar?.visibility == View.VISIBLE) {
            val imm = appCtx.getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
            renameInput?.let { imm?.hideSoftInputFromWindow(it.windowToken, 0) }
            renameTargetSpeakerId = null
        }
        lastSegments = null
        lastSpeakerNames = null
        lastSpeakerGenders = null
        lastNeuralReady = null
        lastWhisperOn = null
        lastPartialText = null
        lastEngines = null
        lastActiveEngineLabel = null
        lastActiveEngineBinding = null
        val view = rootView
        rootView = null
        params = null
        if (view != null) {
            runCatching { windowManager?.removeView(view) }
        }
        if (wasShowing) {
            onExpandChanged(false)
        }
    }

    private fun toggleEnginePicker() {
        val scroll = enginePickerScroll ?: return
        if (scroll.visibility == View.VISIBLE) {
            scroll.visibility = View.GONE
        } else {
            controller.refreshAvailableEngines()
            scroll.visibility = View.VISIBLE
            applyEnginePickerHeightCap(appCtx.resources.displayMetrics.density)
        }
    }

    private fun render(st: MeetingState) {
        val d = appCtx.resources.displayMetrics.density
        timerText?.text = MeetingMarkdownExporter.formatTimestamp(st.elapsedMs)
        statusText?.text = st.statusText

        val engineLabel = st.activeEngineLabel.ifBlank { "系统语音" }
        enginePill?.text = "🎙 $engineLabel ▾"

        if (st.whisperPickupOn != lastWhisperOn) {
            lastWhisperOn = st.whisperPickupOn
            whisperPill?.apply {
                if (st.whisperPickupOn) {
                    setTextColor(0xFF1B5FE6.toInt())
                    background = GradientDrawable().apply {
                        setColor(0xFFDBEAFE.toInt())
                        cornerRadius = 999f * d
                        setStroke(dp(1, d).coerceAtLeast(1), 0xFF60A5FA.toInt())
                    }
                } else {
                    setTextColor(0xFF64748B.toInt())
                    background = GradientDrawable().apply {
                        setColor(0xFFF1F5F9.toInt())
                        cornerRadius = 999f * d
                        setStroke(dp(1, d).coerceAtLeast(1), 0xFFCBD5E1.toInt())
                    }
                }
            }
        }

        if (st.neuralSpeakerIdReady != lastNeuralReady) {
            lastNeuralReady = st.neuralSpeakerIdReady
            speakerIdBadge?.apply {
                if (st.neuralSpeakerIdReady) {
                    text = "CAM++ 声纹"
                    setTextColor(0xFF15803D.toInt())
                    background = GradientDrawable().apply {
                        setColor(0xFFDCFCE7.toInt())
                        cornerRadius = 999f * d
                        setStroke(dp(1, d).coerceAtLeast(1), 0xFF86EFAC.toInt())
                    }
                } else {
                    text = "轻量声纹"
                    setTextColor(0xFF64748B.toInt())
                    background = GradientDrawable().apply {
                        setColor(0xFFF1F5F9.toInt())
                        cornerRadius = 999f * d
                        setStroke(dp(1, d).coerceAtLeast(1), 0xFFCBD5E1.toInt())
                    }
                }
            }
        }

        // Always update engine picker drawer BEFORE transcriptChanged early-return
        if (st.availableEngines != lastEngines ||
            st.activeEngineLabel != lastActiveEngineLabel ||
            st.activeEngineBinding != lastActiveEngineBinding
        ) {
            lastEngines = st.availableEngines
            lastActiveEngineLabel = st.activeEngineLabel
            lastActiveEngineBinding = st.activeEngineBinding
            renderEnginePickerRows(st.availableEngines, st.activeEngineLabel, st.activeEngineBinding, d)
        }

        val fill = levelBarFill
        val rawParentW = (fill?.parent as? View)?.width ?: 0
        val parentW = if (rawParentW > 0) rawParentW else (params?.width ?: dp(328, d))
        val targetFillW = (parentW * st.audioLevel).toInt().coerceIn(0, parentW)
        val fillLp = fill?.layoutParams as? LinearLayout.LayoutParams
        if (fillLp != null && fillLp.width != targetFillW) {
            fillLp.width = targetFillW
            fill.layoutParams = fillLp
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
            st.speakerGenders != lastSpeakerGenders ||
            st.livePartialText != lastPartialText
        if (!transcriptChanged) return
        val prevCount = lastSegments?.size ?: 0
        val shouldScroll = st.segments.size > prevCount || st.livePartialText.isNotBlank()
        lastSegments = st.segments
        lastSpeakerNames = st.speakerNames
        lastSpeakerGenders = st.speakerGenders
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
                val segCard = LinearLayout(appCtx).apply {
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
                    setOnClickListener { openRenameBar(seg.speakerId, st.rawNameFor(seg.speakerId)) }
                })
                topRow.addView(TextView(appCtx).apply {
                    text = MeetingMarkdownExporter.formatTimestamp(seg.startOffsetMs)
                    textSize = 10.5f
                    setTextColor(0xFF94A3B8.toInt())
                    setPadding(dp(6, d), 0, 0, 0)
                })
                segCard.addView(topRow)
                segCard.addView(TextView(appCtx).apply {
                    text = seg.text
                    textSize = 13f
                    setTextColor(0xFF0F172A.toInt())
                    setPadding(0, dp(4, d), 0, 0)
                })
                list.addView(segCard)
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

    private fun renderEnginePickerRows(
        options: List<MeetingEngineOption>,
        activeEngineLabel: String,
        activeEngineBinding: RouteBinding?,
        d: Float,
    ) {
        val drawer = enginePickerDrawer ?: return
        drawer.removeAllViews()
        if (options.isEmpty()) {
            drawer.addView(TextView(appCtx).apply {
                text = "暂无可选语音引擎"
                textSize = 11.5f
                setTextColor(0xFF94A3B8.toInt())
                setPadding(dp(6, d), dp(4, d), dp(6, d), dp(4, d))
            })
            return
        }

        val currentBinding = activeEngineBinding ?: options.firstOrNull { opt ->
            opt.label == activeEngineLabel ||
                (opt.binding == RouteBinding.OfflineOnly && activeEngineLabel.startsWith("离线 SenseVoice")) ||
                (opt.id == "cloud:doubao_asr" && activeEngineLabel == "豆包 ASR") ||
                (opt.id == "cloud:siliconflow" && activeEngineLabel == "硅基流动") ||
                (opt.id == "cloud:dashscope" && activeEngineLabel == "通义千问 ASR")
        }?.binding

        options.forEach { opt ->
            val isActive = currentBinding == opt.binding
            val row = LinearLayout(appCtx).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(dp(10, d), dp(7, d), dp(10, d), dp(7, d))
                alpha = if (opt.isAvailable) 1f else 0.65f
                background = GradientDrawable().apply {
                    setColor(if (isActive) 0xFFEFF4FF.toInt() else Color.WHITE)
                    cornerRadius = 8f * d
                    setStroke(
                        dp(1, d).coerceAtLeast(1),
                        if (isActive) 0xFF1B5FE6.toInt() else 0xFFE2E8F0.toInt(),
                    )
                }
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { bottomMargin = dp(4, d) }
                setOnClickListener {
                    if (!opt.isAvailable) {
                        val msg = if (opt.binding == RouteBinding.OfflineOnly) {
                            "请先在设置页下载离线 SenseVoice 模型"
                        } else {
                            "请先在设置页填写该供应商 API Key"
                        }
                        Toast.makeText(appCtx, msg, Toast.LENGTH_SHORT).show()
                        return@setOnClickListener
                    }
                    if (controller.selectEngine(opt.binding)) {
                        enginePickerScroll?.visibility = View.GONE
                    }
                }
            }

            val textCol = LinearLayout(appCtx).apply {
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            }
            textCol.addView(TextView(appCtx).apply {
                text = opt.label
                textSize = 12f
                setTypeface(typeface, if (isActive) Typeface.BOLD else Typeface.NORMAL)
                setTextColor(if (isActive) 0xFF1B5FE6.toInt() else 0xFF0F172A.toInt())
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
            })
            textCol.addView(TextView(appCtx).apply {
                text = opt.subLabel
                textSize = 10f
                setTextColor(0xFF64748B.toInt())
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
            })
            row.addView(textCol)

            val badgeText = when {
                isActive -> "✓"
                opt.isAvailable -> "可用"
                opt.binding == RouteBinding.OfflineOnly -> "未下载"
                else -> "未配"
            }
            val badgeBg = when {
                isActive -> 0xFF1B5FE6.toInt()
                opt.isAvailable -> 0xFFDCFCE7.toInt()
                else -> 0xFFF1F5F9.toInt()
            }
            val badgeFg = when {
                isActive -> Color.WHITE
                opt.isAvailable -> 0xFF15803D.toInt()
                else -> 0xFF64748B.toInt()
            }
            row.addView(TextView(appCtx).apply {
                text = badgeText
                textSize = 10f
                setTypeface(typeface, Typeface.BOLD)
                setTextColor(badgeFg)
                setPadding(dp(7, d), dp(2, d), dp(7, d), dp(2, d))
                background = PanelTheme.roundedBg(badgeBg, 999f, d)
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { marginStart = dp(6, d) }
            })
            drawer.addView(row)
        }

        if (enginePickerScroll?.visibility == View.VISIBLE) {
            applyEnginePickerHeightCap(d)
        }
    }

    private fun applyEnginePickerHeightCap(d: Float) {
        val scroll = enginePickerScroll ?: return
        val drawer = enginePickerDrawer ?: return
        val maxDrawerH = dp(180, d)
        scroll.post {
            if (scroll.visibility != View.VISIBLE) return@post
            val widthPx = (scroll.width.takeIf { it > 0 } ?: params?.width ?: dp(328, d))
            drawer.measure(
                View.MeasureSpec.makeMeasureSpec(widthPx, View.MeasureSpec.EXACTLY),
                View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED),
            )
            val contentH = drawer.measuredHeight
            val targetH = if (contentH > maxDrawerH) maxDrawerH else ViewGroup.LayoutParams.WRAP_CONTENT
            if (scroll.layoutParams.height != targetH) {
                scroll.layoutParams = scroll.layoutParams.apply { height = targetH }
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
            (lp.flags and WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE.inv() and
                WindowManager.LayoutParams.FLAG_WATCH_OUTSIDE_TOUCH.inv()) or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL
        } else {
            lp.flags or
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL or
                WindowManager.LayoutParams.FLAG_WATCH_OUTSIDE_TOUCH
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

    private class ResizeGripView(context: Context) : View(context) {
        private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            color = 0xFF94A3B8.toInt()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val d = resources.displayMetrics.density
            linePaint.strokeWidth = 1.6f * d
            val w = width.toFloat()
            val h = height.toFloat()
            val pad = 5f * d
            canvas.drawLine(w - pad - 10f * d, h - pad, w - pad, h - pad - 10f * d, linePaint)
            canvas.drawLine(w - pad - 5f * d, h - pad, w - pad, h - pad - 5f * d, linePaint)
        }
    }
}
