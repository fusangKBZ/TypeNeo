package com.typeneo.ime.meeting

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ColorFilter
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.text.InputType
import android.text.TextUtils
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.view.animation.DecelerateInterpolator
import kotlin.math.roundToInt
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
    private var spectrumMeterView: MeetingSpectrumMeterView? = null
    private var transcriptList: LinearLayout? = null
    private var livePartialView: TextView? = null
    private var transcriptScroll: ScrollView? = null
    private var summaryContainer: LinearLayout? = null
    private var summaryText: TextView? = null
    private var summaryToggleLabel: TextView? = null
    private var summaryRegenBtn: Button? = null
    private var summaryExpanded: Boolean = true
    private var summaryBtn: Button? = null
    private var copyBtn: Button? = null
    private var exportBtn: Button? = null
    private var clearBtn: Button? = null
    private var clearConfirmArmed: Boolean = false
    private var clearConfirmResetRunnable: Runnable? = null
    private var errorText: TextView? = null
    private var recordBtn: Button? = null
    private var lastRecordVisualState: Int = -1
    private var renameBar: LinearLayout? = null
    private var renameInput: EditText? = null
    private var renameTargetSpeakerId: String? = null

    private var lastSegments: List<MeetingSegment>? = null
    private var lastSpeakerNames: Map<String, String>? = null
    private var lastSpeakerGenders: Map<String, SpeakerGender>? = null
    private var lastSpeakerBadgeMode: MeetingSpeakerBadgeMode? = null
    private var lastWhisperOn: Boolean? = null
    private var lastEmptyListening: Boolean? = null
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

        val outerRadiusDp = 20f
        val hairlinePx = (0.5f * d).roundToInt().coerceAtLeast(1)
        val innerCardRadiusDp = KeyboardSkinCatalog.computeConcentricRadiusDp(
            outerRadiusDp = outerRadiusDp,
            borderWidthDp = 0.5f,
            paddingDp = 8f,
            minRadiusDp = 8f,
        )
        val summaryInnerBtnRadiusDp = KeyboardSkinCatalog.computeConcentricRadiusDp(
            outerRadiusDp = innerCardRadiusDp,
            borderWidthDp = 0.5f,
            paddingDp = 8f,
            minRadiusDp = 6f,
        )

        // Ensure >= 98% surface opacity so underlying app text never bleeds through the transcript card.
        val opaqueCardBg = (p.cardBg and 0x00FFFFFF) or (maxOf((p.cardBg ushr 24) and 0xFF, 0xFA) shl 24)
        val opaqueHeaderBg = (p.headerBg and 0x00FFFFFF) or (maxOf((p.headerBg ushr 24) and 0xFF, 0xFA) shl 24)

        val card = LinearLayout(appCtx).apply {
            orientation = LinearLayout.VERTICAL
            elevation = 14f * d
            background = GradientDrawable().apply {
                setColor(opaqueCardBg)
                cornerRadius = outerRadiusDp * d
                setStroke(hairlinePx, p.cardBorder)
            }
        }

        // Draggable Header (Row 1: Avatar + Title/Timer/Status + Vector Min/Close; Row 2: Full-width Control Pills)
        val header = LinearLayout(appCtx).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12, d), dp(10, d), dp(6, d), dp(8, d))
            background = GradientDrawable().apply {
                setColor(opaqueHeaderBg)
                cornerRadii = floatArrayOf(outerRadiusDp * d, outerRadiusDp * d, outerRadiusDp * d, outerRadiusDp * d, 0f, 0f, 0f, 0f)
            }
        }
        val headerTopRow = LinearLayout(appCtx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        val headerAvatarRes = KeyboardSkinCatalog.resolveDrawableResId(p.headerAvatarResName)
        if (headerAvatarRes != 0) {
            val avBmp = makeCircularAvatar(headerAvatarRes, dp(34, d).coerceAtLeast(30), p.headerAvatarRim, d)
            if (avBmp != null) {
                headerTopRow.addView(ImageView(appCtx).apply {
                    setImageBitmap(avBmp)
                    layoutParams = LinearLayout.LayoutParams(dp(34, d), dp(34, d)).apply {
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
            textSize = 15f
            setTypeface(typeface, Typeface.BOLD)
            setTextColor(p.titleColor)
        })
        timerText = TextView(appCtx).apply {
            text = "00:00"
            textSize = 12.5f
            fontFeatureSettings = "tnum"
            setTextColor(p.accentColor)
            setTypeface(typeface, Typeface.BOLD)
            setPadding(dp(8, d), 0, 0, 0)
        }.also { titleRow.addView(it) }
        titleCol.addView(titleRow)

        statusText = TextView(appCtx).apply {
            text = "点击开始监听并实时转写会议"
            textSize = 11f
            setTextColor(p.subColor)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            setPadding(0, dp(2, d), 0, 0)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        titleCol.addView(statusText)
        headerTopRow.addView(titleCol)

        val minBtn = makeHeaderIconButton(MeetingHeaderIconKind.MINIMIZE, "最小化会议实录", d, p) {
            hide()
            onMinimize()
        }
        val closeBtn = makeHeaderIconButton(MeetingHeaderIconKind.CLOSE, "关闭会议实录", d, p) {
            controller.stop()
            hide()
        }
        headerTopRow.addView(minBtn)
        headerTopRow.addView(closeBtn)
        header.addView(headerTopRow)

        // Row 2: Full-width control pill bar (never squeezed by avatar or min/close buttons!)
        val subRow = LinearLayout(appCtx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, dp(7, d), dp(6, d), 0)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        enginePill = TextView(appCtx).apply {
            text = "系统语音 ▾"
            textSize = 11f
            setTextColor(p.accentColor)
            setTypeface(typeface, Typeface.BOLD)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            setPadding(dp(9, d), dp(4, d), dp(9, d), dp(4, d))
            background = PanelTheme.pressableRoundedBg(
                color = if (p.isDark) p.pillBg else Color.WHITE,
                radiusDp = 999f,
                density = d,
                strokeColor = p.pillBorder,
                strokeWidthDp = 0.6f,
            )
            layoutParams = LinearLayout.LayoutParams(
                0,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                1f,
            ).apply { marginEnd = dp(6, d) }
            setOnClickListener { toggleEnginePicker() }
        }.also { subRow.addView(it) }

        whisperPill = TextView(appCtx).apply {
            text = "轻声"
            textSize = 11f
            setTextColor(p.pillText)
            setTypeface(typeface, Typeface.BOLD)
            maxLines = 1
            setPadding(dp(9, d), dp(4, d), dp(9, d), dp(4, d))
            background = PanelTheme.pressableRoundedBg(
                color = p.pillBg,
                radiusDp = 999f,
                density = d,
                strokeColor = p.pillBorder,
                strokeWidthDp = 0.6f,
            )
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { marginEnd = dp(6, d) }
            setOnClickListener {
                val enabled = controller.toggleWhisperPickup()
                val msg = if (enabled) "已开启轻声/远场拾音增强" else "已切换为标准拾音"
                Toast.makeText(appCtx, msg, Toast.LENGTH_SHORT).show()
            }
        }.also { subRow.addView(it) }

        speakerIdBadge = TextView(appCtx).apply {
            text = "轻量声纹"
            textSize = 11f
            setTextColor(p.pillText)
            setTypeface(typeface, Typeface.BOLD)
            maxLines = 1
            setPadding(dp(9, d), dp(4, d), dp(9, d), dp(4, d))
            background = PanelTheme.pressableRoundedBg(
                color = p.pillBg,
                radiusDp = 999f,
                density = d,
                strokeColor = p.pillBorder,
                strokeWidthDp = 0.6f,
            )
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            setOnClickListener {
                val cur = controller.state.value
                val msg = when (cur.resolveSpeakerBadgeMode()) {
                    MeetingSpeakerBadgeMode.CLOUD_DIARIZATION ->
                        cur.activeCapabilityNote.ifBlank { "已由云端声纹分离接管，本地声纹包已自动旁路" }
                    MeetingSpeakerBadgeMode.LOCAL_CAMPPLUS ->
                        "当前使用本地高精度声纹模型进行跨段说话人区分"
                    MeetingSpeakerBadgeMode.LOCAL_LIGHTWEIGHT ->
                        "前往「设置 → 语音与会议方案」下载声纹包可显著提升多人分辨准确度"
                    MeetingSpeakerBadgeMode.UNSUPPORTED ->
                        "系统语音暂不支持多人声纹分离，可切换至云端或离线模式"
                }
                Toast.makeText(appCtx, msg, Toast.LENGTH_LONG).show()
            }
        }.also { subRow.addView(it) }
        header.addView(subRow)
        card.addView(header)

        // Live audio meter: 24-bar prismatic spectrum in Obsidian dark mode, sleek 4dp GPU bar otherwise
        if (p.usePrismaticDark) {
            levelBarFill = null
            spectrumMeterView = MeetingSpectrumMeterView(appCtx).apply {
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(18, d)).apply {
                    marginStart = dp(12, d)
                    marginEnd = dp(12, d)
                    topMargin = dp(2, d)
                    bottomMargin = dp(2, d)
                }
            }.also { card.addView(it) }
        } else {
            spectrumMeterView = null
            val levelTrack = FrameLayout(appCtx).apply {
                background = PanelTheme.roundedBg(p.levelTrack, 999f, d)
                layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(4, d)).apply {
                    marginStart = dp(12, d)
                    marginEnd = dp(12, d)
                    bottomMargin = dp(2, d)
                }
            }
            levelBarFill = View(appCtx).apply {
                background = PanelTheme.roundedBg(p.levelFill, 999f, d)
                pivotX = 0f
                scaleX = 0f
                layoutParams = FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.MATCH_PARENT,
                )
            }.also { levelTrack.addView(it) }
            card.addView(levelTrack)
        }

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
            background = PanelTheme.roundedBg(
                color = p.bubbleBg,
                radiusDp = 10f,
                density = d,
                strokeColor = p.cardBorder,
                strokeWidthDp = 0.6f,
            )
            setPadding(dp(10, d), dp(4, d), dp(10, d), dp(4, d))
            layoutParams = LinearLayout.LayoutParams(0, dp(34, d), 1f)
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

        // Error banner (theme-aware in dark mode)
        errorText = TextView(appCtx).apply {
            visibility = View.GONE
            textSize = 11f
            setTextColor(if (p.isDark) p.dangerBtnText else 0xFFB91C1C.toInt())
            setBackgroundColor(if (p.isDark) p.dangerBtnBg else 0xFFFEF2F2.toInt())
            setPadding(dp(12, d), dp(5, d), dp(12, d), dp(5, d))
        }.also { card.addView(it) }

        // Body scroll with optional AI Summary + speaker paragraphs + persistent live partial view
        val bodyContainer = LinearLayout(appCtx).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(8, d), dp(8, d), dp(8, d), dp(8, d))
        }
        summaryContainer = LinearLayout(appCtx).apply {
            orientation = LinearLayout.VERTICAL
            visibility = View.GONE
            setPadding(dp(8, d), dp(8, d), dp(8, d), dp(8, d))
            background = GradientDrawable().apply {
                setColor(p.summaryBg)
                cornerRadius = innerCardRadiusDp * d
                setStroke(hairlinePx, p.summaryBorder)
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
            sumActions.addView(makeActionChip("复制纪要", if (p.isDark) p.bubbleBg else 0xFFFFFFFF.toInt(), p.accentColor, d, radiusDp = summaryInnerBtnRadiusDp) {
                val ok = controller.copySummaryToClipboard()
                Toast.makeText(appCtx, if (ok) "已复制 AI 纪要" else "暂无可复制纪要", Toast.LENGTH_SHORT).show()
            }.apply {
                layoutParams = LinearLayout.LayoutParams(0, dp(28, d), 1f).apply { marginEnd = dp(4, d) }
            })
            sumActions.addView(makeActionChip("导出含纪要", p.secondaryBtnBg, p.accentColor, d, radiusDp = summaryInnerBtnRadiusDp) {
                controller.exportMarkdown()
                    .onSuccess { path -> Toast.makeText(appCtx, "已导出含纪要：$path", Toast.LENGTH_LONG).show() }
                    .onFailure { e -> Toast.makeText(appCtx, "导出失败：${e.message}", Toast.LENGTH_SHORT).show() }
            }.apply {
                layoutParams = LinearLayout.LayoutParams(0, dp(28, d), 1.2f).apply { marginEnd = dp(4, d) }
            })
            summaryRegenBtn = makeActionChip("重新生成", p.secondaryBtnBg, p.secondaryBtnText, d, radiusDp = summaryInnerBtnRadiusDp) {
                controller.generateAiSummary()
            }.apply {
                layoutParams = LinearLayout.LayoutParams(0, dp(28, d), 1f)
            }.also { sumActions.addView(it) }
            addView(sumActions)
        }.also { bodyContainer.addView(it) }

        transcriptList = LinearLayout(appCtx).apply {
            orientation = LinearLayout.VERTICAL
        }.also { bodyContainer.addView(it) }

        livePartialView = TextView(appCtx).apply {
            visibility = View.GONE
            textSize = 12f
            setTextColor(p.subColor)
            setPadding(dp(8, d), dp(4, d), dp(8, d), dp(4, d))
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

        // Bottom action bar (single Primary CTA + two-step destructive Clear safe at minW = 256dp)
        val actions = LinearLayout(appCtx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8, d), dp(8, d), dp(8, d), dp(4, d))
        }
        lastRecordVisualState = -1
        clearConfirmArmed = false
        recordBtn = makeActionChip("开始监听", p.primaryBtnBg, p.primaryBtnText, d, radiusDp = innerCardRadiusDp) {
            val st = controller.state.value
            if (st.isRecording && !st.isPaused) {
                controller.pause()
            } else {
                controller.startOrResume()
            }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(36, d), 1.35f).apply { marginEnd = dp(4, d) }
        }.also { actions.addView(it) }

        summaryBtn = makeActionChip("AI 纪要", p.secondaryBtnBg, p.secondaryBtnText, d, radiusDp = innerCardRadiusDp, strokeColor = p.cardBorder) {
            controller.generateAiSummary()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(36, d), 1.05f).apply { marginEnd = dp(4, d) }
        }.also { actions.addView(it) }
        copyBtn = makeActionChip("复制", p.secondaryBtnBg, p.secondaryBtnText, d, radiusDp = innerCardRadiusDp, strokeColor = p.cardBorder) {
            val ok = controller.copyMarkdown()
            Toast.makeText(appCtx, if (ok) "已复制会议记录" else "暂无可复制记录", Toast.LENGTH_SHORT).show()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(36, d), 0.85f).apply { marginEnd = dp(4, d) }
        }.also { actions.addView(it) }
        exportBtn = makeActionChip("导出", p.secondaryBtnBg, p.secondaryBtnText, d, radiusDp = innerCardRadiusDp, strokeColor = p.cardBorder) {
            controller.exportMarkdown()
                .onSuccess { path -> Toast.makeText(appCtx, "已导出：$path", Toast.LENGTH_LONG).show() }
                .onFailure { e -> Toast.makeText(appCtx, "导出失败：${e.message}", Toast.LENGTH_SHORT).show() }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(36, d), 0.85f).apply { marginEnd = dp(4, d) }
        }.also { actions.addView(it) }
        clearBtn = makeActionChip("清空", p.dangerBtnBg, p.dangerBtnText, d, radiusDp = innerCardRadiusDp) {
            val st = controller.state.value
            if (st.segments.isEmpty() && st.livePartialText.isBlank()) return@makeActionChip
            if (!clearConfirmArmed) {
                armClearConfirm(d)
            } else {
                disarmClearConfirm(d)
                controller.clear()
                Toast.makeText(appCtx, "已清空会议记录", Toast.LENGTH_SHORT).show()
            }
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, dp(36, d), 0.85f)
        }.also { actions.addView(it) }
        card.addView(actions)

        // Slim bottom corner resize grip (zero redundant micro-copy)
        val resizeFooter = LinearLayout(appCtx).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.END or Gravity.CENTER_VERTICAL
            setPadding(dp(12, d), 0, dp(4, d), dp(2, d))
        }
        val resizeHandle = ResizeGripView(appCtx).apply {
            contentDescription = "拖动调整窗口大小"
            gripColor = p.subColor
            layoutParams = LinearLayout.LayoutParams(dp(22, d), dp(20, d))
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
            card.alpha = 0f
            card.scaleX = 0.96f
            card.scaleY = 0.96f
            wm.addView(card, lp)
            card.animate()
                .alpha(1f)
                .scaleX(1f)
                .scaleY(1f)
                .setDuration(150L)
                .setInterpolator(DecelerateInterpolator(2.2f))
                .start()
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
        rootView?.animate()?.cancel()
        clearConfirmResetRunnable?.let { rootView?.removeCallbacks(it) }
        clearConfirmResetRunnable = null
        clearConfirmArmed = false
        lastRecordVisualState = -1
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
        lastEmptyListening = null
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
        enginePill?.text = "$engineLabel ▾"

        if (st.whisperPickupOn != lastWhisperOn) {
            lastWhisperOn = st.whisperPickupOn
            val p = activePalette
            whisperPill?.apply {
                if (st.whisperPickupOn) {
                    setTextColor(p.accentColor)
                    background = PanelTheme.pressableRoundedBg(
                        color = if (p.isDark) p.summaryBg else p.pillBg,
                        radiusDp = 999f,
                        density = d,
                        strokeColor = p.accentColor,
                        strokeWidthDp = 0.8f,
                    )
                } else {
                    setTextColor(p.pillText)
                    background = PanelTheme.pressableRoundedBg(
                        color = p.pillBg,
                        radiusDp = 999f,
                        density = d,
                        strokeColor = p.pillBorder,
                        strokeWidthDp = 0.6f,
                    )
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
                        background = PanelTheme.pressableRoundedBg(
                            color = if (p.isDark) 0xFF0C2D48.toInt() else 0xFFE0F2FE.toInt(),
                            radiusDp = 999f,
                            density = d,
                            strokeColor = if (p.isDark) 0xFF38BDF8.toInt() else 0xFF7DD3FC.toInt(),
                            strokeWidthDp = 0.6f,
                        )
                    }
                    MeetingSpeakerBadgeMode.LOCAL_CAMPPLUS -> {
                        text = "本地声纹"
                        setTextColor(if (p.isDark) 0xFF86EFAC.toInt() else 0xFF15803D.toInt())
                        background = PanelTheme.pressableRoundedBg(
                            color = if (p.isDark) 0xFF153827.toInt() else 0xFFDCFCE7.toInt(),
                            radiusDp = 999f,
                            density = d,
                            strokeColor = if (p.isDark) 0xFF22C55E.toInt() else 0xFF86EFAC.toInt(),
                            strokeWidthDp = 0.6f,
                        )
                    }
                    MeetingSpeakerBadgeMode.LOCAL_LIGHTWEIGHT -> {
                        text = "轻量声纹"
                        setTextColor(p.pillText)
                        background = PanelTheme.pressableRoundedBg(
                            color = p.pillBg,
                            radiusDp = 999f,
                            density = d,
                            strokeColor = p.pillBorder,
                            strokeWidthDp = 0.6f,
                        )
                    }
                    MeetingSpeakerBadgeMode.UNSUPPORTED -> {
                        text = "无声纹"
                        setTextColor(p.subColor)
                        background = PanelTheme.pressableRoundedBg(
                            color = p.pillBg,
                            radiusDp = 999f,
                            density = d,
                            strokeColor = p.pillBorder,
                            strokeWidthDp = 0.6f,
                        )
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

        // Smooth live audio meter (zero per-frame LayoutParams mutation, zero idle animator)
        val activeAudio = st.isRecording && !st.isPaused
        val clampedLevel = if (activeAudio) st.audioLevel.coerceIn(0f, 1f) else 0f
        levelBarFill?.scaleX = clampedLevel
        spectrumMeterView?.updateLevel(clampedLevel, active = activeAudio)

        val nextRecordVisual = when {
            st.isRecording && !st.isPaused -> 1
            st.isPaused -> 2
            else -> 0
        }
        if (nextRecordVisual != lastRecordVisualState) {
            lastRecordVisualState = nextRecordVisual
            val p = activePalette
            if (p.usePrismaticDark) {
                val opaqueCardBg = (p.cardBg and 0x00FFFFFF) or (maxOf((p.cardBg ushr 24) and 0xFF, 0xFA) shl 24)
                val outerRadiusPx = 20f * d
                val hairlinePx = (0.5f * d).roundToInt().coerceAtLeast(1)
                rootView?.background = if (nextRecordVisual == 1) {
                    PrismaticCardBgDrawable(
                        fillColor = opaqueCardBg,
                        cornerRadiusPx = outerRadiusPx,
                        strokeWidthPx = (1.25f * d).coerceAtLeast(1f),
                    )
                } else {
                    GradientDrawable().apply {
                        setColor(opaqueCardBg)
                        cornerRadius = outerRadiusPx
                        setStroke(hairlinePx, p.cardBorder)
                    }
                }
            }
            val innerCardRadiusDp = KeyboardSkinCatalog.computeConcentricRadiusDp(20f, 0.5f, 8f, 8f)
            recordBtn?.apply {
                text = when (nextRecordVisual) {
                    1 -> "暂停"
                    2 -> "继续"
                    else -> "开始监听"
                }
                background = PanelTheme.pressableRoundedBg(
                    if (nextRecordVisual == 1) 0xFFEF4444.toInt() else p.primaryBtnBg,
                    innerCardRadiusDp,
                    d,
                )
                setTextColor(if (nextRecordVisual == 1) Color.WHITE else p.primaryBtnText)
            }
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
        summaryRegenBtn?.apply {
            val enabled = st.segments.isNotEmpty() && !st.isSummarizing
            isEnabled = enabled
            alpha = if (enabled) 1f else 0.5f
        }

        val hasAnyTranscript = st.segments.isNotEmpty() || st.livePartialText.isNotBlank()
        clearBtn?.apply {
            isEnabled = hasAnyTranscript
            alpha = if (hasAnyTranscript) 1f else 0.42f
        }
        if (!hasAnyTranscript && clearConfirmArmed) {
            disarmClearConfirm(d)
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

        // Update persistent livePartialView in-place (zero rebuild of finalized segment cards!)
        val partialChanged = st.livePartialText != lastPartialText
        lastPartialText = st.livePartialText
        livePartialView?.apply {
            if (st.livePartialText.isNotBlank()) {
                text = "识别中：${st.livePartialText}"
                visibility = View.VISIBLE
            } else {
                visibility = View.GONE
            }
        }

        val list = transcriptList ?: return
        val isListeningNow = st.isRecording && !st.isPaused
        val segmentsChanged = st.segments != lastSegments ||
            st.speakerNames != lastSpeakerNames ||
            st.speakerGenders != lastSpeakerGenders ||
            (st.segments.isEmpty() && (partialChanged || isListeningNow != lastEmptyListening))
        if (!segmentsChanged) {
            if (partialChanged && st.livePartialText.isNotBlank()) {
                transcriptScroll?.post { transcriptScroll?.fullScroll(View.FOCUS_DOWN) }
            }
            return
        }
        val prevCount = lastSegments?.size ?: 0
        val shouldScroll = st.segments.size > prevCount || st.livePartialText.isNotBlank()
        lastSegments = st.segments
        lastSpeakerNames = st.speakerNames
        lastSpeakerGenders = st.speakerGenders
        lastEmptyListening = isListeningNow

        list.removeAllViews()
        val p = activePalette
        val hairlinePx = (0.5f * d).roundToInt().coerceAtLeast(1)
        val innerCardRadiusDp = KeyboardSkinCatalog.computeConcentricRadiusDp(20f, 0.5f, 8f, 8f)
        if (st.segments.isEmpty() && st.livePartialText.isBlank()) {
            list.addView(TextView(appCtx).apply {
                text = if (isListeningNow) {
                    "正在聆听会议发言…\n不同发言人将自动分段展示，点击标签可改名"
                } else {
                    "点击下方「开始监听」，自动分段记录发言人，支持一键生成 AI 纪要与导出"
                }
                textSize = 12.5f
                setLineSpacing(0f, 1.35f)
                setTextColor(p.subColor)
                gravity = Gravity.CENTER
                setPadding(dp(16, d), dp(44, d), dp(16, d), dp(44, d))
            })
        } else {
            st.segments.forEach { seg ->
                val palette = speakerPalette(seg.speakerId, p.isDark)
                val segCard = LinearLayout(appCtx).apply {
                    orientation = LinearLayout.VERTICAL
                    setPadding(dp(10, d), dp(7, d), dp(10, d), dp(7, d))
                    background = GradientDrawable().apply {
                        setColor(p.bubbleBg)
                        cornerRadius = innerCardRadiusDp * d
                        setStroke(hairlinePx, p.bubbleBorder)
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
                    text = st.displayNameFor(seg.speakerId)
                    textSize = 11f
                    setTypeface(typeface, Typeface.BOLD)
                    setTextColor(palette.second)
                    setPadding(dp(8, d), dp(2, d), dp(8, d), dp(2, d))
                    background = PanelTheme.pressableRoundedBg(palette.first, 999f, d)
                    setOnClickListener { openRenameBar(seg.speakerId, st.rawNameFor(seg.speakerId)) }
                })
                topRow.addView(TextView(appCtx).apply {
                    text = MeetingMarkdownExporter.formatTimestamp(seg.startOffsetMs)
                    textSize = 10.5f
                    fontFeatureSettings = "tnum"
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
                setPadding(dp(10, d), dp(8, d), dp(10, d), dp(8, d))
                alpha = if (opt.isAvailable) 1f else 0.65f
                background = PanelTheme.pressableRoundedBg(
                    color = if (isActive) p.pillBg else p.bubbleBg,
                    radiusDp = KeyboardSkinCatalog.computeConcentricRadiusDp(20f, 0.5f, 8f, 8f),
                    density = d,
                    strokeColor = if (isActive) p.accentColor else p.bubbleBorder,
                    strokeWidthDp = if (isActive) 1.0f else 0.5f,
                )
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

    private fun armClearConfirm(d: Float) {
        clearConfirmResetRunnable?.let { rootView?.removeCallbacks(it) }
        clearConfirmArmed = true
        copyBtn?.visibility = View.GONE
        exportBtn?.visibility = View.GONE
        val innerCardRadiusDp = KeyboardSkinCatalog.computeConcentricRadiusDp(20f, 0.5f, 8f, 8f)
        clearBtn?.apply {
            text = "确认清空?"
            setTextColor(Color.WHITE)
            background = PanelTheme.pressableRoundedBg(0xFFDC2626.toInt(), innerCardRadiusDp, d)
            (layoutParams as? LinearLayout.LayoutParams)?.weight = 1.6f
            requestLayout()
        }
        val r = Runnable {
            clearConfirmResetRunnable = null
            disarmClearConfirm(d)
        }
        clearConfirmResetRunnable = r
        rootView?.postDelayed(r, 3000L)
    }

    private fun disarmClearConfirm(d: Float) {
        clearConfirmResetRunnable?.let { rootView?.removeCallbacks(it) }
        clearConfirmResetRunnable = null
        clearConfirmArmed = false
        copyBtn?.visibility = View.VISIBLE
        exportBtn?.visibility = View.VISIBLE
        val p = activePalette
        val innerCardRadiusDp = KeyboardSkinCatalog.computeConcentricRadiusDp(20f, 0.5f, 8f, 8f)
        clearBtn?.apply {
            text = "清空"
            setTextColor(p.dangerBtnText)
            background = PanelTheme.pressableRoundedBg(p.dangerBtnBg, innerCardRadiusDp, d)
            (layoutParams as? LinearLayout.LayoutParams)?.weight = 0.85f
            requestLayout()
        }
    }

    private enum class MeetingHeaderIconKind { MINIMIZE, CLOSE }

    private class MeetingHeaderIconDrawable(
        private val kind: MeetingHeaderIconKind,
        color: Int,
        private val density: Float,
    ) : Drawable() {
        private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
            strokeWidth = 1.8f * density
            this.color = color
        }

        override fun draw(canvas: Canvas) {
            val b = bounds
            val cx = b.exactCenterX()
            val cy = b.exactCenterY()
            val half = minOf(b.width(), b.height()) * 0.28f
            when (kind) {
                MeetingHeaderIconKind.MINIMIZE -> {
                    canvas.drawLine(cx - half, cy, cx + half, cy, paint)
                }
                MeetingHeaderIconKind.CLOSE -> {
                    canvas.drawLine(cx - half, cy - half, cx + half, cy + half, paint)
                    canvas.drawLine(cx + half, cy - half, cx - half, cy + half, paint)
                }
            }
        }

        override fun setAlpha(alpha: Int) {
            paint.alpha = alpha
        }

        override fun setColorFilter(colorFilter: ColorFilter?) {
            paint.colorFilter = colorFilter
        }

        @Deprecated("Deprecated in Java")
        override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
    }

    private fun makeHeaderIconButton(
        kind: MeetingHeaderIconKind,
        contentDesc: String,
        d: Float,
        p: MeetingCardSkinPalette,
        onClick: () -> Unit,
    ): FrameLayout = FrameLayout(appCtx).apply {
        contentDescription = contentDesc
        isClickable = true
        isFocusable = true
        layoutParams = LinearLayout.LayoutParams(dp(40, d), dp(40, d))
        val pill = FrameLayout(appCtx).apply {
            background = PanelTheme.pressableRoundedBg(p.secondaryBtnBg, 10f, d)
            layoutParams = FrameLayout.LayoutParams(dp(32, d), dp(32, d), Gravity.CENTER)
            addView(ImageView(appCtx).apply {
                setImageDrawable(MeetingHeaderIconDrawable(kind, p.secondaryBtnText, d))
                scaleType = ImageView.ScaleType.FIT_CENTER
                layoutParams = FrameLayout.LayoutParams(dp(18, d), dp(18, d), Gravity.CENTER)
            })
        }
        addView(pill)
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
        radiusDp: Float = 8f,
        strokeColor: Int? = null,
        onClick: () -> Unit,
    ): Button = PanelTheme.flatButton(
        context = appCtx,
        label = label,
        textColor = textColor,
        bgColor = bgColor,
        radiusDp = radiusDp,
        density = d,
        textSizeSp = 12f,
        strokeColor = strokeColor,
        strokeWidthDp = if (strokeColor != null) 0.5f else 0f,
        padHDp = 4,
        padVDp = 2,
        onClick = onClick,
    )

    private fun speakerPalette(speakerId: String, isDark: Boolean): Pair<Int, Int> {
        val palettes = if (isDark) {
            listOf(
                0xFF172B4D.toInt() to 0xFF93C5FD.toInt(),
                0xFF133325.toInt() to 0xFF86EFAC.toInt(),
                0xFF3A2910.toInt() to 0xFFFDE68A.toInt(),
                0xFF2D1B4E.toInt() to 0xFFD8B4FE.toInt(),
                0xFF431626.toInt() to 0xFFFDA4AF.toInt(),
                0xFF103340.toInt() to 0xFF67E8F9.toInt(),
            )
        } else {
            listOf(
                0xFFDBEAFE.toInt() to 0xFF1D4ED8.toInt(),
                0xFFDCFCE7.toInt() to 0xFF15803D.toInt(),
                0xFFFEF3C7.toInt() to 0xFFB45309.toInt(),
                0xFFF3E8FF.toInt() to 0xFF7E22CE.toInt(),
                0xFFFFE4E6.toInt() to 0xFFBE123C.toInt(),
                0xFFCFFAFE.toInt() to 0xFF0E7490.toInt(),
            )
        }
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

    /**
     * Zero-allocation 24-bar spectral audio meter (inactive `#2A3040` vs active prismatic gradient).
     * Driven purely by state updates while recording; zero idle animator overhead.
     */
    private class MeetingSpectrumMeterView(context: Context) : View(context) {
        private val density = resources.displayMetrics.density
        private val barCount = 24
        private val bars = FloatArray(barCount) { 0.16f }
        private var tickPhase: Int = 0
        private var isActive: Boolean = false
        private val inactivePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = 0xFF282E3D.toInt()
        }
        private val prismaticShader = LinearGradient(
            0f, 0f, 1f, 0f,
            KeyboardSkinCatalog.PRISMATIC_SPECTRUM_COLORS,
            null,
            Shader.TileMode.CLAMP,
        )
        private val shaderMatrix = Matrix()
        private val activePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            shader = prismaticShader
        }

        fun updateLevel(level: Float, active: Boolean) {
            isActive = active
            if (!active) {
                var dirty = false
                for (i in 0 until barCount) {
                    if (bars[i] != 0.16f) {
                        bars[i] = 0.16f
                        dirty = true
                    }
                }
                if (dirty) invalidate()
                return
            }
            tickPhase = (tickPhase + 1) and 0x3FF
            val clamped = level.coerceIn(0f, 1f)
            for (i in 0 until barCount) {
                val normPos = (i - (barCount - 1) * 0.5f) / ((barCount - 1) * 0.5f)
                val envelope = (1f - normPos * normPos * 0.55f).coerceIn(0.35f, 1f)
                val ripple = 0.55f + 0.45f * kotlin.math.sin((tickPhase * 0.45f + i * 0.62f).toDouble()).toFloat()
                val target = (0.18f + clamped * envelope * ripple * 0.82f).coerceIn(0.16f, 1f)
                bars[i] += (target - bars[i]) * 0.45f
            }
            invalidate()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val w = width.toFloat()
            val h = height.toFloat()
            if (w <= 0f || h <= 0f) return
            val barW = (2.6f * density).coerceAtLeast(2f)
            val gap = ((w - barCount * barW) / (barCount - 1).coerceAtLeast(1)).coerceAtLeast(1.5f * density)
            val totalW = barCount * barW + (barCount - 1) * gap
            var x = (w - totalW) * 0.5f
            val cy = h * 0.5f
            val maxH = (h - 2f * density).coerceAtLeast(6f * density)
            val r = barW * 0.5f
            if (isActive) {
                shaderMatrix.setScale(totalW.coerceAtLeast(1f), 1f)
                shaderMatrix.postTranslate(x, 0f)
                prismaticShader.setLocalMatrix(shaderMatrix)
            }
            val centerLo = (barCount * 0.12f).toInt()
            val centerHi = barCount - 1 - centerLo
            for (i in 0 until barCount) {
                val bh = (maxH * bars[i]).coerceAtLeast(3f * density)
                val top = cy - bh * 0.5f
                val paint = if (isActive && i in centerLo..centerHi) activePaint else inactivePaint
                canvas.drawRoundRect(x, top, x + barW, top + bh, r, r, paint)
                x += barW + gap
            }
        }
    }

    /** OLED card background with a crisp prismatic rim stroke during active recording. */
    private class PrismaticCardBgDrawable(
        fillColor: Int,
        private val cornerRadiusPx: Float,
        private val strokeWidthPx: Float,
    ) : Drawable() {
        private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.FILL
            color = fillColor
        }
        private val shader = LinearGradient(
            0f, 0f, 1f, 1f,
            KeyboardSkinCatalog.PRISMATIC_SPECTRUM_COLORS,
            null,
            Shader.TileMode.CLAMP,
        )
        private val matrix = Matrix()
        private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            style = Paint.Style.STROKE
            strokeWidth = strokeWidthPx
            shader = this@PrismaticCardBgDrawable.shader
        }
        private val rectF = RectF()

        override fun draw(canvas: Canvas) {
            val b = bounds
            val w = b.width().toFloat()
            val h = b.height().toFloat()
            if (w <= 0f || h <= 0f) return
            val inset = strokeWidthPx * 0.5f
            rectF.set(b.left + inset, b.top + inset, b.right - inset, b.bottom - inset)
            canvas.drawRoundRect(rectF, cornerRadiusPx, cornerRadiusPx, fillPaint)
            matrix.setScale(rectF.width().coerceAtLeast(1f), rectF.height().coerceAtLeast(1f))
            matrix.postTranslate(rectF.left, rectF.top)
            shader.setLocalMatrix(matrix)
            canvas.drawRoundRect(rectF, cornerRadiusPx, cornerRadiusPx, strokePaint)
        }

        override fun setAlpha(alpha: Int) {
            fillPaint.alpha = alpha
            strokePaint.alpha = alpha
        }

        override fun setColorFilter(colorFilter: ColorFilter?) {
            fillPaint.colorFilter = colorFilter
            strokePaint.colorFilter = colorFilter
        }

        @Deprecated("Deprecated in Java")
        override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
    }
}
