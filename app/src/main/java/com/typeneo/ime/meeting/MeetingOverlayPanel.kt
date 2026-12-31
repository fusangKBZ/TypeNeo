package com.typeneo.ime.meeting

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.Shader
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
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import com.typeneo.contracts.RouteBinding
import com.typeneo.ime.panels.PanelTheme
import com.typeneo.settings.KeyboardSkinCatalog
import com.typeneo.settings.KeyboardSkinSpec
import com.typeneo.settings.MeetingCardSkinPalette
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.StateFlow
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
    private val skinProvider: () -> KeyboardSkinSpec = { KeyboardSkinCatalog.CLOUD_MIST },
    private val skinIdFlow: StateFlow<String>? = null,
) {
    private val appCtx = context.applicationContext ?: context
    private val windowManager = appCtx.getSystemService(Context.WINDOW_SERVICE) as? WindowManager
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    private var rootView: LinearLayout? = null
    private var params: WindowManager.LayoutParams? = null
    private var collectJob: Job? = null
    private var skinCollectJob: Job? = null
    private var activeSkin: KeyboardSkinSpec = KeyboardSkinCatalog.CLOUD_MIST
    private var activePalette: MeetingCardSkinPalette = KeyboardSkinCatalog.CLOUD_MIST.meetingCard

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
    private var summaryToggleLabel: TextView? = null
    private var summaryExpanded: Boolean = true
    private var summaryBtn: Button? = null
    private var errorText: TextView? = null
    private var recordBtn: Button? = null
    private var renameBar: LinearLayout? = null
    private var renameInput: EditText? = null
    private var renameTargetSpeakerId: String? = null

    private var lastSegments: List<MeetingSegment>? = null
    private var lastSpeakerNames: Map<String, String>? = null
    private var lastSpeakerGenders: Map<String, SpeakerGender>? = null
    private var lastSpeakerBadgeMode: MeetingSpeakerBadgeMode? = null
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

        val skin = skinProvider()
        val p = skin.meetingCard
        activeSkin = skin
        activePalette = p

        val card = LinearLayout(appCtx).apply {
            orientation = LinearLayout.VERTICAL
            elevation = 14f * d
            background = GradientDrawable().apply {
                setColor(p.cardBg)
                cornerRadius = 18f * d
                setStroke(dp(1, d).coerceAtLeast(1), p.cardBorder)
            }
        }

        // Draggable Header
        val header = LinearLayout(appCtx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(14, d), dp(10, d), dp(10, d), dp(8, d))
            background = GradientDrawable().apply {
                setColor(p.headerBg)
                cornerRadii = floatArrayOf(18f * d, 18f * d, 18f * d, 18f * d, 0f, 0f, 0f, 0f)
            }
        }
        val headerAvatarRes = KeyboardSkinCatalog.resolveDrawableResId(p.headerAvatarResName)
        if (headerAvatarRes != 0) {
            val avBmp = makeCircularAvatar(headerAvatarRes, dp(32, d).coerceAtLeast(28), p.headerAvatarRim, d)
            if (avBmp != null) {
                header.addView(ImageView(appCtx).apply {
                    setImageBitmap(avBmp)
                    layoutParams = LinearLayout.LayoutParams(dp(32, d), dp(32, d)).apply {
                        marginEnd = dp(8, d)
                    }
                })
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
            setTextColor(p.titleColor)
        })
        timerText = TextView(appCtx).apply {
            text = "00:00"
            textSize = 12f
            setTextColor(p.accentColor)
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
            setTextColor(p.accentColor)
            setTypeface(typeface, Typeface.BOLD)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            maxWidth = dp(120, d)
            setPadding(dp(7, d), dp(2, d), dp(7, d), dp(2, d))
            background = GradientDrawable().apply {
                setColor(if (p.isDark) p.pillBg else Color.WHITE)
                cornerRadius = 999f * d
                setStroke(dp(1, d).coerceAtLeast(1), p.pillBorder)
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
            setTextColor(p.pillText)
            setTypeface(typeface, Typeface.BOLD)
            maxLines = 1
            setPadding(dp(6, d), dp(2, d), dp(6, d), dp(2, d))
            background = GradientDrawable().apply {
                setColor(p.pillBg)
                cornerRadius = 999f * d
                setStroke(dp(1, d).coerceAtLeast(1), p.pillBorder)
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
            setTextColor(p.pillText)
            setTypeface(typeface, Typeface.BOLD)
            maxLines = 1
            setPadding(dp(6, d), dp(2, d), dp(6, d), dp(2, d))
            background = GradientDrawable().apply {
                setColor(p.pillBg)
                cornerRadius = 999f * d
                setStroke(dp(1, d).coerceAtLeast(1), p.pillBorder)
            }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { marginEnd = dp(6, d) }
            setOnClickListener {
                val cur = controller.state.value
                val msg = when (cur.resolveSpeakerBadgeMode()) {
                    MeetingSpeakerBadgeMode.CLOUD_DIARIZATION ->
                        cur.activeCapabilityNote.ifBlank { "已由云端整场声纹接管，本地 CAM++ 已自动旁路" }
                    MeetingSpeakerBadgeMode.LOCAL_CAMPPLUS ->
                        "当前使用本地 3D-Speaker CAM++ 声纹模型进行跨段说话人聚类"
                    MeetingSpeakerBadgeMode.LOCAL_LIGHTWEIGHT ->
                        "前往「设置 → 离线模型包」下载声纹包可显著提升多人分辨准确度"
                    MeetingSpeakerBadgeMode.UNSUPPORTED ->
                        "系统语音暂不支持多人声纹分离，可切换至豆包实时 2.5 或离线模式"
                }
                Toast.makeText(appCtx, msg, Toast.LENGTH_LONG).show()
            }
        }.also { subRow.addView(it) }

        statusText = TextView(appCtx).apply {
            text = "点击开始监听并实时转写会议"
            textSize = 10.5f
            setTextColor(p.subColor)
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

        val minBtn = makeHeaderIconButton("—", d, p) {
            hide()
            onMinimize()
        }
        val closeBtn = makeHeaderIconButton("×", d, p) {
            controller.stop()
            hide()
        }
        header.addView(minBtn)
        header.addView(closeBtn)
        card.addView(header)

        // Subtle live audio level bar
        val levelTrack = LinearLayout(appCtx).apply {
            setBackgroundColor(p.levelTrack)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(3, d))
        }
        levelBarFill = View(appCtx).apply {
            setBackgroundColor(p.levelFill)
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
            setBackgroundColor(p.headerBg)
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
            setBackgroundColor(p.headerBg)
            setPadding(dp(10, d), dp(6, d), dp(10, d), dp(6, d))
        }
        renameInput = EditText(appCtx).apply {
            hint = "输入发言人名称"
            textSize = 12.5f
            inputType = InputType.TYPE_CLASS_TEXT
            maxLines = 1
            setTextColor(p.titleColor)
            setHintTextColor(p.subColor)
            setBackgroundColor(p.bubbleBg)
            setPadding(dp(8, d), dp(4, d), dp(8, d), dp(4, d))
            layoutParams = LinearLayout.LayoutParams(0, dp(32, d), 1f)
        }.also { renameBar?.addView(it) }
        renameBar?.addView(makeActionChip("确定", p.primaryBtnBg, p.primaryBtnText, d) {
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
        renameBar?.addView(makeActionChip("取消", p.secondaryBtnBg, p.secondaryBtnText, d) {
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
                setColor(p.summaryBg)
                cornerRadius = 10f * d
                setStroke(dp(1, d).coerceAtLeast(1), p.summaryBorder)
            }
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = dp(8, d)
            }
            val sumHeader = LinearLayout(appCtx).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setOnClickListener {
                    summaryExpanded = !summaryExpanded
                    summaryText?.visibility = if (summaryExpanded) View.VISIBLE else View.GONE
                    summaryToggleLabel?.text = if (summaryExpanded) "收起 ▴" else "展开 ▾"
                }
            }
            sumHeader.addView(TextView(appCtx).apply {
                text = "AI 纪要"
                textSize = 11.5f
                setTypeface(typeface, Typeface.BOLD)
                setTextColor(p.summaryTitleColor)
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            })
            summaryToggleLabel = TextView(appCtx).apply {
                text = "收起 ▴"
                textSize = 10f
                setTextColor(p.subColor)
            }.also { sumHeader.addView(it) }
            addView(sumHeader)

            summaryText = TextView(appCtx).apply {
                textSize = 12f
                setTextColor(p.summaryTextColor)
                setPadding(0, dp(4, d), 0, dp(6, d))
            }.also { addView(it) }

            val sumActions = LinearLayout(appCtx).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            sumActions.addView(makeActionChip("复制纪要", if (p.isDark) p.bubbleBg else 0xFFFFFFFF.toInt(), p.accentColor, d) {
                val ok = controller.copySummaryToClipboard()
                Toast.makeText(appCtx, if (ok) "已复制 AI 纪要" else "暂无可复制纪要", Toast.LENGTH_SHORT).show()
            }.apply {
                layoutParams = LinearLayout.LayoutParams(0, dp(28, d), 1f).apply { marginEnd = dp(4, d) }
            })
            sumActions.addView(makeActionChip("导出含纪要.md", p.primaryBtnBg, p.primaryBtnText, d) {
                controller.exportMarkdown()
                    .onSuccess { path -> Toast.makeText(appCtx, "已导出含纪要：$path", Toast.LENGTH_LONG).show() }
                    .onFailure { e -> Toast.makeText(appCtx, "导出失败：${e.message}", Toast.LENGTH_SHORT).show() }
            }.apply {
                layoutParams = LinearLayout.LayoutParams(0, dp(28, d), 1.3f).apply { marginEnd = dp(4, d) }
            })
            sumActions.addView(makeActionChip("重新生成", p.secondaryBtnBg, p.secondaryBtnText, d) {
                controller.generateAiSummary()
            }.apply {
                layoutParams = LinearLayout.LayoutParams(0, dp(28, d), 1f)
            })
            addView(sumActions)
        }.also { bodyContainer.addView(it) }

        transcriptList = LinearLayout(appCtx).apply {
            orientation = LinearLayout.VERTICAL
        }.also { bodyContainer.addView(it) }

        val bodyFrame = FrameLayout(appCtx).apply {
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f)
        }
        val wmResId = KeyboardSkinCatalog.resolveDrawableResId(p.watermarkResName)
        if (wmResId != 0) {
            val wmBmp = com.typeneo.ime.skin.SkinBitmapCache.decodeDrawable(
                appCtx.resources,
                wmResId,
                reqWidthPx = dp(116, d),
                reqHeightPx = dp(146, d),
            )
            if (wmBmp != null) {
                bodyFrame.addView(ImageView(appCtx).apply {
                    setImageBitmap(wmBmp)
                    alpha = p.watermarkAlpha
                    scaleType = ImageView.ScaleType.FIT_END
                    layoutParams = FrameLayout.LayoutParams(
                        dp(116, d),
                        dp(146, d),
                        Gravity.BOTTOM or Gravity.END,
                    ).apply {
                        marginEnd = dp(4, d)
                    }
                })
            }
        }
        transcriptScroll = ScrollView(appCtx).apply {
            isVerticalScrollBarEnabled = true
            layoutParams = FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
            addView(bodyContainer)
        }.also { bodyFrame.addView(it) }
        card.addView(bodyFrame)

        // Bottom hairline
        card.addView(View(appCtx).apply {
            setBackgroundColor(p.dividerColor)
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1, d).coerceAtLeast(1))
        })

        // Bottom action bar
        val actions = LinearLayout(appCtx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8, d), dp(8, d), dp(8, d), dp(4, d))
        }
        recordBtn = makeActionChip("开始监听", p.primaryBtnBg, p.primaryBtnText, d) {
            val st = controller.state.value
            if (st.isRecording && !st.isPaused) {
                controller.pause()
            } else {
                controller.startOrResume()
            }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(34, d), 1.3f).apply { marginEnd = dp(4, d) }
        }.also { actions.addView(it) }

        summaryBtn = makeActionChip("AI 纪要", p.secondaryBtnBg, p.secondaryBtnText, d) {
            controller.generateAiSummary()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(34, d), 1.05f).apply { marginEnd = dp(4, d) }
        }.also { actions.addView(it) }
        actions.addView(makeActionChip("复制", p.secondaryBtnBg, p.secondaryBtnText, d) {
            val ok = controller.copyMarkdown()
            Toast.makeText(appCtx, if (ok) "已复制 Markdown" else "复制失败", Toast.LENGTH_SHORT).show()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(34, d), 0.85f).apply { marginEnd = dp(4, d) }
        })
        actions.addView(makeActionChip("导出.md", p.pillBg, p.accentColor, d) {
            controller.exportMarkdown()
                .onSuccess { path -> Toast.makeText(appCtx, "已导出：$path", Toast.LENGTH_LONG).show() }
                .onFailure { e -> Toast.makeText(appCtx, "导出失败：${e.message}", Toast.LENGTH_SHORT).show() }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(34, d), 1.15f).apply { marginEnd = dp(4, d) }
        })
        actions.addView(makeActionChip("清空", p.dangerBtnBg, p.dangerBtnText, d) {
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
            setTextColor(p.subColor)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
        })
        val resizeHandle = ResizeGripView(appCtx).apply {
            contentDescription = "拖动调整窗口大小"
            gripColor = p.subColor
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
            skinIdFlow?.let { flow ->
                skinCollectJob = scope.launch {
                    flow.collectLatest { nextId ->
                        if (nextId != activeSkin.id && rootView != null) {
                            hide()
                            show(autoStart = false)
                        }
                    }
                }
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
        skinCollectJob?.cancel()
        skinCollectJob = null
        if (renameBar?.visibility == View.VISIBLE) {
            val imm = appCtx.getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
            renameInput?.let { imm?.hideSoftInputFromWindow(it.windowToken, 0) }
            renameTargetSpeakerId = null
        }
        lastSegments = null
        lastSpeakerNames = null
        lastSpeakerGenders = null
        lastSpeakerBadgeMode = null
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
            val p = activePalette
            whisperPill?.apply {
                if (st.whisperPickupOn) {
                    setTextColor(p.accentColor)
                    background = GradientDrawable().apply {
                        setColor(if (p.isDark) p.summaryBg else p.pillBg)
                        cornerRadius = 999f * d
                        setStroke(dp(1, d).coerceAtLeast(1), p.accentColor)
                    }
                } else {
                    setTextColor(p.pillText)
                    background = GradientDrawable().apply {
                        setColor(p.pillBg)
                        cornerRadius = 999f * d
                        setStroke(dp(1, d).coerceAtLeast(1), p.pillBorder)
                    }
                }
            }
        }

        val badgeMode = st.resolveSpeakerBadgeMode()
        if (badgeMode != lastSpeakerBadgeMode) {
            lastSpeakerBadgeMode = badgeMode
            val p = activePalette
            speakerIdBadge?.apply {
                when (badgeMode) {
                    MeetingSpeakerBadgeMode.CLOUD_DIARIZATION -> {
                        text = "云端声纹"
                        setTextColor(if (p.isDark) 0xFF7DD3FC.toInt() else 0xFF0369A1.toInt())
                        background = GradientDrawable().apply {
                            setColor(if (p.isDark) 0xFF0C2D48.toInt() else 0xFFE0F2FE.toInt())
                            cornerRadius = 999f * d
                            setStroke(dp(1, d).coerceAtLeast(1), if (p.isDark) 0xFF38BDF8.toInt() else 0xFF7DD3FC.toInt())
                        }
                    }
                    MeetingSpeakerBadgeMode.LOCAL_CAMPPLUS -> {
                        text = "CAM++ 声纹"
                        setTextColor(if (p.isDark) 0xFF86EFAC.toInt() else 0xFF15803D.toInt())
                        background = GradientDrawable().apply {
                            setColor(if (p.isDark) 0xFF153827.toInt() else 0xFFDCFCE7.toInt())
                            cornerRadius = 999f * d
                            setStroke(dp(1, d).coerceAtLeast(1), if (p.isDark) 0xFF22C55E.toInt() else 0xFF86EFAC.toInt())
                        }
                    }
                    MeetingSpeakerBadgeMode.LOCAL_LIGHTWEIGHT -> {
                        text = "轻量声纹"
                        setTextColor(p.pillText)
                        background = GradientDrawable().apply {
                            setColor(p.pillBg)
                            cornerRadius = 999f * d
                            setStroke(dp(1, d).coerceAtLeast(1), p.pillBorder)
                        }
                    }
                    MeetingSpeakerBadgeMode.UNSUPPORTED -> {
                        text = "无声纹"
                        setTextColor(p.subColor)
                        background = GradientDrawable().apply {
                            setColor(p.pillBg)
                            cornerRadius = 999f * d
                            setStroke(dp(1, d).coerceAtLeast(1), p.pillBorder)
                        }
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
            val p = activePalette
            text = when {
                active -> "暂停"
                st.isPaused -> "继续"
                else -> "开始监听"
            }
            background = PanelTheme.roundedBg(if (active) 0xFFEF4444.toInt() else p.primaryBtnBg, 8f, d)
            setTextColor(if (active) Color.WHITE else p.primaryBtnText)
        }

        errorText?.apply {
            if (st.errorMessage.isNullOrBlank()) {
                visibility = View.GONE
            } else {
                text = st.errorMessage
                visibility = View.VISIBLE
            }
        }

        summaryBtn?.apply {
            val enabled = st.segments.isNotEmpty() && !st.isSummarizing
            isEnabled = enabled
            alpha = if (enabled) 1f else 0.5f
            text = if (st.isSummarizing) "生成中…" else "AI 纪要"
        }

        summaryContainer?.apply {
            if (st.summaryMarkdown.isNullOrBlank() && !st.isSummarizing) {
                visibility = View.GONE
            } else {
                visibility = View.VISIBLE
                summaryText?.visibility = if (summaryExpanded) View.VISIBLE else View.GONE
                summaryToggleLabel?.text = if (summaryExpanded) "收起 ▴" else "展开 ▾"
                summaryText?.text = st.summaryMarkdown?.takeIf { it.isNotBlank() } ?: "正在生成结构化 AI 纪要…"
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
        val p = activePalette
        if (st.segments.isEmpty() && st.livePartialText.isBlank()) {
            list.addView(TextView(appCtx).apply {
                text = "点击下方「开始监听」，不同发言人的声音将自动分段展示，支持点击发言人标签改名，完成后可一键导出 Markdown (.md)。"
                textSize = 12.5f
                setTextColor(p.subColor)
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
                        setColor(p.bubbleBg)
                        cornerRadius = 10f * d
                        setStroke(dp(1, d).coerceAtLeast(1), p.bubbleBorder)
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
                    setTextColor(p.subColor)
                    setPadding(dp(6, d), 0, 0, 0)
                })
                segCard.addView(topRow)
                segCard.addView(TextView(appCtx).apply {
                    text = seg.text
                    textSize = 13f
                    setTextColor(p.titleColor)
                    setPadding(0, dp(4, d), 0, 0)
                })
                list.addView(segCard)
            }
            if (st.livePartialText.isNotBlank()) {
                list.addView(TextView(appCtx).apply {
                    text = "识别中：${st.livePartialText}"
                    textSize = 12f
                    setTextColor(p.subColor)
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
        val p = activePalette
        drawer.removeAllViews()
        if (options.isEmpty()) {
            drawer.addView(TextView(appCtx).apply {
                text = "暂无可选语音引擎"
                textSize = 11.5f
                setTextColor(p.subColor)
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
                    setColor(if (isActive) p.pillBg else p.bubbleBg)
                    cornerRadius = 8f * d
                    setStroke(
                        dp(1, d).coerceAtLeast(1),
                        if (isActive) p.accentColor else p.bubbleBorder,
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
                setTextColor(if (isActive) p.accentColor else p.titleColor)
                maxLines = 1
                ellipsize = TextUtils.TruncateAt.END
            })
            textCol.addView(TextView(appCtx).apply {
                text = opt.subLabel
                textSize = 10f
                setTextColor(p.subColor)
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
                isActive -> p.primaryBtnBg
                opt.isAvailable -> if (p.isDark) 0xFF153827.toInt() else 0xFFDCFCE7.toInt()
                else -> p.secondaryBtnBg
            }
            val badgeFg = when {
                isActive -> p.primaryBtnText
                opt.isAvailable -> if (p.isDark) 0xFF86EFAC.toInt() else 0xFF15803D.toInt()
                else -> p.subColor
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

    private fun makeHeaderIconButton(
        label: String,
        d: Float,
        p: MeetingCardSkinPalette,
        onClick: () -> Unit,
    ): TextView = TextView(appCtx).apply {
        text = label
        textSize = 16f
        gravity = Gravity.CENTER
        setTextColor(p.secondaryBtnText)
        layoutParams = LinearLayout.LayoutParams(dp(30, d), dp(30, d)).apply { marginStart = dp(4, d) }
        background = PanelTheme.roundedBg(p.secondaryBtnBg, 8f, d)
        setOnClickListener { onClick() }
    }

    private fun makeCircularAvatar(resId: Int, sizePx: Int, rimColor: Int, d: Float): Bitmap? {
        val raw = com.typeneo.ime.skin.SkinBitmapCache.decodeDrawable(
            appCtx.resources,
            resId,
            reqWidthPx = sizePx,
            reqHeightPx = sizePx,
        ) ?: return null
        val out = Bitmap.createBitmap(sizePx, sizePx, Bitmap.Config.ARGB_8888)
        val c = Canvas(out)
        val cx = sizePx * 0.5f
        val cy = sizePx * 0.5f
        val r = sizePx * 0.5f - d
        val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = activeSkin.floatIcon.bgColor }
        c.drawCircle(cx, cy, r, bgPaint)
        val shader = BitmapShader(raw, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP)
        val scale = sizePx.toFloat() / minOf(raw.width, raw.height).coerceAtLeast(1)
        val m = Matrix()
        m.setScale(scale, scale)
        m.postTranslate((sizePx - raw.width * scale) * 0.5f, (sizePx - raw.height * scale) * 0.5f)
        shader.setLocalMatrix(m)
        val imgPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply { this.shader = shader }
        c.drawCircle(cx, cy, r - 0.6f * d, imgPaint)
        val rimPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = (1.4f * d).coerceAtLeast(1f)
            color = rimColor
        }
        c.drawCircle(cx, cy, r, rimPaint)
        return out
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
        var gripColor: Int = 0xFF94A3B8.toInt()
            set(value) {
                field = value
                linePaint.color = value
                invalidate()
            }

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
