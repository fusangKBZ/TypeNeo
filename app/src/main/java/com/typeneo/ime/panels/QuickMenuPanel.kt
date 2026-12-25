package com.typeneo.ime.panels

import android.content.Context
import android.graphics.Canvas
import android.graphics.ColorFilter
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RectF
import android.media.AudioAttributes
import android.media.SoundPool
import android.os.VibrationEffect
import android.os.Vibrator
import android.view.Gravity
import android.widget.Button
import android.widget.EditText
import android.widget.GridLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.typeneo.contracts.HandModePref
import com.typeneo.contracts.InputActionDispatcher
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.KeyboardHeightTier
import com.typeneo.contracts.LayoutPref
import com.typeneo.contracts.PhraseStorePort
import com.typeneo.contracts.PrefStorePort
import com.typeneo.contracts.SubPanelHost
import com.typeneo.contracts.SubPanelId
import com.typeneo.contracts.ThemeTokens
import com.typeneo.contracts.TypeNeoPrefs

enum class QuickMenuItemId(val label: String) {
    DARK("夜间模式"),
    SIZE("键盘调节"),
    SOUND("音效与振动"),
    FONT("字体大小"),
    TOOLBAR("定制工具栏"),
    PRIVACY("隐私脱敏"),
    VOICE_CFG("语音设置"),
    BYOK("BYOK 网关"),
    MODE("模式切换"),
    SETTINGS("设置"),
    CAPSULE("悬浮胶囊"),
    PHRASES("常用短语"),
}

data class QuickMenuItemSpec(
    val id: QuickMenuItemId,
    val label: String,
    val isActive: Boolean,
)

interface KeyFeedbackDriver {
    fun playClickSound()
    fun performClickHaptic()
}

/**
 * SoundPool + VibrationEffect (API 26+) feedback driver.
 */
class AndroidKeyFeedbackDriver(context: Context, soundResId: Int = 0) : KeyFeedbackDriver {
    private val soundPool: SoundPool? = SoundPool.Builder()
        .setMaxStreams(2)
        .setAudioAttributes(
            AudioAttributes.Builder()
                .setUsage(AudioAttributes.USAGE_ASSISTANCE_SONIFICATION)
                .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                .build(),
        )
        .build()

    private val loadedSoundId: Int = if (soundResId != 0 && soundPool != null) {
        soundPool.load(context, soundResId, 1)
    } else {
        0
    }

    @Suppress("DEPRECATION")
    private val vibrator: Vibrator? = context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator

    override fun playClickSound() {
        if (loadedSoundId != 0) {
            soundPool?.play(loadedSoundId, 0.35f, 0.35f, 0, 0, 1.0f)
        }
    }

    override fun performClickHaptic() {
        val v = vibrator ?: return
        runCatching {
            if (v.hasVibrator()) {
                v.vibrate(VibrationEffect.createOneShot(12L, VibrationEffect.DEFAULT_AMPLITUDE))
            }
        }
    }

    fun release() {
        soundPool?.release()
    }
}

class KeyFeedbackController(
    private val prefStore: PrefStorePort,
    private val driver: KeyFeedbackDriver,
) {
    fun onKeyFeedback() {
        val prefs = prefStore.prefs.value
        if (prefs.soundOn) driver.playClickSound()
        if (prefs.vibrateOn) driver.performClickHaptic()
    }
}

interface QuickMenuCallbacks {
    fun onOpenSettings() {}
    fun onOpenByokSettings() {}
    fun onOpenQuickSub(itemId: QuickMenuItemId, label: String) {}
    fun onToggleFloatCapsule(desiredEnabled: Boolean) {}
}

/**
 * Pure Kotlin controller for the 4×3 quick menu consuming [PrefStorePort] and [PhraseStorePort].
 */
class QuickMenuController(
    val originatingTarget: InputTarget,
    private val prefStore: PrefStorePort,
    private val phraseStore: PhraseStorePort,
    private val dispatcher: InputActionDispatcher,
    private val subPanelHost: SubPanelHost,
    private val feedbackController: KeyFeedbackController,
    private val callbacks: QuickMenuCallbacks = object : QuickMenuCallbacks {},
) {
    fun items(): List<QuickMenuItemSpec> {
        val prefs = prefStore.prefs.value
        return QuickMenuItemId.entries.map { id ->
            val active = when (id) {
                QuickMenuItemId.DARK -> prefs.darkMode
                QuickMenuItemId.PRIVACY -> prefs.optionalEmailRedactionOn
                QuickMenuItemId.CAPSULE -> prefs.floatCapsuleOn
                QuickMenuItemId.MODE -> prefs.handMode != HandModePref.OFF
                else -> false
            }
            QuickMenuItemSpec(id = id, label = id.label, isActive = active)
        }
    }

    fun onTileClick(id: QuickMenuItemId) {
        feedbackController.onKeyFeedback()
        when (id) {
            QuickMenuItemId.DARK -> {
                prefStore.update { it.copy(darkMode = !it.darkMode) }
            }

            QuickMenuItemId.CAPSULE -> {
                val next = !prefStore.prefs.value.floatCapsuleOn
                callbacks.onToggleFloatCapsule(next)
            }

            QuickMenuItemId.SETTINGS -> callbacks.onOpenSettings()

            QuickMenuItemId.BYOK -> callbacks.onOpenByokSettings()

            else -> {
                subPanelHost.openPanel(SubPanelId.QUICK_SUB, preserveTarget = true)
                callbacks.onOpenQuickSub(id, id.label)
            }
        }
    }

    // ---- Preferences mutations ----
    fun updateHeightTier(tier: KeyboardHeightTier): TypeNeoPrefs =
        prefStore.update { it.copy(heightTier = tier) }

    fun updateOpacity(opacity: Float): TypeNeoPrefs =
        prefStore.update { it.copy(opacity = opacity.coerceIn(0.6f, 1.0f)) }

    fun updateKeyFontScale(scale: Float): TypeNeoPrefs =
        prefStore.update { it.copy(keyFontScale = scale.coerceIn(0.8f, 1.3f)) }

    fun updateHandMode(mode: HandModePref): TypeNeoPrefs =
        prefStore.update { it.copy(handMode = mode) }

    fun updateLayout(layout: LayoutPref): TypeNeoPrefs =
        prefStore.update { it.copy(layout = layout) }

    fun updateSoundOn(on: Boolean): TypeNeoPrefs =
        prefStore.update { it.copy(soundOn = on) }

    fun updateVibrateOn(on: Boolean): TypeNeoPrefs =
        prefStore.update { it.copy(vibrateOn = on) }

    fun updateOptionalEmailRedaction(on: Boolean): TypeNeoPrefs =
        prefStore.update { it.copy(optionalEmailRedactionOn = on) }

    fun updateVoiceDefaultPolish(on: Boolean): TypeNeoPrefs =
        prefStore.update { it.copy(voiceDefaultPolishOn = on) }

    fun updateVoiceLeftLang(lang: String): TypeNeoPrefs =
        prefStore.update { it.copy(voiceLeftLang = lang) }

    fun updateVoiceRightLang(lang: String): TypeNeoPrefs =
        prefStore.update { it.copy(voiceRightLang = lang) }

    fun toggleToolbarItem(itemId: String, enabled: Boolean): TypeNeoPrefs =
        prefStore.update { prefs ->
            val current = prefs.toolbarItemIds.toMutableList()
            if (enabled && !current.contains(itemId)) {
                val insertAt = (current.size - 1).coerceAtLeast(0)
                current.add(insertAt, itemId)
            } else if (!enabled) {
                current.remove(itemId)
            }
            prefs.copy(toolbarItemIds = current)
        }

    // ---- Phrase store integration ----
    fun listPhrases(): List<String> = phraseStore.listPhrases()

    fun addPhrase(text: String) {
        val trimmed = text.trim()
        if (trimmed.isNotEmpty()) {
            phraseStore.addPhrase(trimmed)
        }
    }

    fun deletePhrase(text: String) {
        phraseStore.deletePhrase(text)
    }

    fun commitPhrase(text: String) {
        dispatcher.onExternalOrManualEdit(originatingTarget, "phrase_commit")
        dispatcher.commitText(originatingTarget, text, 1)
        subPanelHost.closeToActiveKeyboard()
        subPanelHost.showToast("短语已上屏")
    }
}

/**
 * Thin-line programmatic Canvas icon drawable for all 12 [QuickMenuItemId] tiles (24×24 viewport).
 */
class QuickMenuIconDrawable(
    private val itemId: QuickMenuItemId,
    strokeColor: Int,
    strokeWidthDp: Float = 1.65f,
    private val density: Float = 1f,
) : android.graphics.drawable.Drawable() {

    private val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = strokeColor
        style = Paint.Style.STROKE
        strokeWidth = strokeWidthDp * density
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = strokeColor
        style = Paint.Style.FILL
    }

    private val path = Path()
    private val rect = RectF()

    override fun draw(canvas: Canvas) {
        val b = bounds
        val size = minOf(b.width(), b.height()).toFloat()
        if (size <= 0f) return
        val scale = size / 24f

        canvas.save()
        canvas.translate(
            b.left + (b.width() - size) / 2f,
            b.top + (b.height() - size) / 2f,
        )
        canvas.scale(scale, scale)
        strokePaint.strokeWidth = 1.65f

        when (itemId) {
            QuickMenuItemId.DARK -> {
                path.reset()
                path.moveTo(19f, 13.5f)
                path.cubicTo(17.5f, 18.5f, 11.5f, 20.5f, 7f, 17.5f)
                path.cubicTo(3f, 14.5f, 3f, 8f, 7.5f, 5f)
                path.cubicTo(9f, 4f, 10.5f, 3.5f, 12f, 3.5f)
                path.cubicTo(9.8f, 7.5f, 11.8f, 13.2f, 16.5f, 13.8f)
                path.lineTo(19f, 13.5f)
                canvas.drawPath(path, strokePaint)
            }

            QuickMenuItemId.SIZE -> {
                strokePaint.pathEffect = DashPathEffect(floatArrayOf(2.5f, 2f), 0f)
                rect.set(3f, 4f, 21f, 20f)
                canvas.drawRoundRect(rect, 2.5f, 2.5f, strokePaint)
                strokePaint.pathEffect = null
                canvas.drawLine(9f, 15f, 15f, 9f, strokePaint)
                canvas.drawLine(11f, 9f, 15f, 9f, strokePaint)
                canvas.drawLine(15f, 9f, 15f, 13f, strokePaint)
                canvas.drawLine(13f, 15f, 9f, 15f, strokePaint)
                canvas.drawLine(9f, 15f, 9f, 11f, strokePaint)
            }

            QuickMenuItemId.SOUND -> {
                path.reset()
                path.moveTo(11f, 5f)
                path.lineTo(6f, 9f)
                path.lineTo(3f, 9f)
                path.lineTo(3f, 15f)
                path.lineTo(6f, 15f)
                path.lineTo(11f, 19f)
                path.close()
                canvas.drawPath(path, strokePaint)
                rect.set(12f, 8.5f, 17f, 15.5f)
                canvas.drawArc(rect, -55f, 110f, false, strokePaint)
                rect.set(11f, 5.5f, 20f, 18.5f)
                canvas.drawArc(rect, -55f, 110f, false, strokePaint)
            }

            QuickMenuItemId.FONT -> {
                rect.set(4f, 4f, 20f, 20f)
                canvas.drawRoundRect(rect, 3f, 3f, strokePaint)
                canvas.drawLine(8.5f, 9f, 15.5f, 9f, strokePaint)
                canvas.drawLine(12f, 9f, 12f, 16f, strokePaint)
            }

            QuickMenuItemId.TOOLBAR -> {
                rect.set(3f, 4f, 21f, 20f)
                canvas.drawRoundRect(rect, 3f, 3f, strokePaint)
                canvas.drawLine(3f, 9f, 21f, 9f, strokePaint)
                canvas.drawLine(12f, 12f, 12f, 17f, strokePaint)
                canvas.drawLine(9.5f, 14.5f, 14.5f, 14.5f, strokePaint)
            }

            QuickMenuItemId.PRIVACY -> {
                path.reset()
                path.moveTo(12f, 3f)
                path.lineTo(5f, 6f)
                path.lineTo(5f, 12f)
                path.cubicTo(5f, 16.5f, 8f, 19.8f, 12f, 21f)
                path.cubicTo(16f, 19.8f, 19f, 16.5f, 19f, 12f)
                path.lineTo(19f, 6f)
                path.close()
                canvas.drawPath(path, strokePaint)
                canvas.drawLine(9f, 12f, 11f, 14f, strokePaint)
                canvas.drawLine(11f, 14f, 15f, 10f, strokePaint)
            }

            QuickMenuItemId.VOICE_CFG -> {
                rect.set(9f, 3f, 15f, 13f)
                canvas.drawRoundRect(rect, 3f, 3f, strokePaint)
                rect.set(5f, 6f, 19f, 18f)
                canvas.drawArc(rect, 0f, 180f, false, strokePaint)
                canvas.drawLine(12f, 18f, 12f, 21f, strokePaint)
                canvas.drawLine(9f, 21f, 15f, 21f, strokePaint)
            }

            QuickMenuItemId.BYOK -> {
                canvas.drawCircle(12f, 12f, 9f, strokePaint)
                canvas.drawLine(3f, 12f, 21f, 12f, strokePaint)
                rect.set(8.5f, 3f, 15.5f, 21f)
                canvas.drawOval(rect, strokePaint)
            }

            QuickMenuItemId.MODE -> {
                rect.set(3f, 4f, 21f, 20f)
                canvas.drawRoundRect(rect, 3f, 3f, strokePaint)
                canvas.drawLine(8f, 10f, 16f, 10f, strokePaint)
                canvas.drawLine(8f, 10f, 10.5f, 8f, strokePaint)
                canvas.drawLine(8f, 14f, 16f, 14f, strokePaint)
                canvas.drawLine(16f, 14f, 13.5f, 16f, strokePaint)
            }

            QuickMenuItemId.SETTINGS -> {
                canvas.drawCircle(12f, 12f, 3f, strokePaint)
                canvas.drawCircle(12f, 12f, 7f, strokePaint)
                for (i in 0 until 8) {
                    val angle = i * Math.PI / 4.0
                    val x1 = (12f + 7f * kotlin.math.cos(angle)).toFloat()
                    val y1 = (12f + 7f * kotlin.math.sin(angle)).toFloat()
                    val x2 = (12f + 9.5f * kotlin.math.cos(angle)).toFloat()
                    val y2 = (12f + 9.5f * kotlin.math.sin(angle)).toFloat()
                    canvas.drawLine(x1, y1, x2, y2, strokePaint)
                }
            }

            QuickMenuItemId.CAPSULE -> {
                rect.set(4f, 8f, 20f, 16f)
                canvas.drawRoundRect(rect, 4f, 4f, strokePaint)
                canvas.drawCircle(9f, 12f, 1.5f, fillPaint)
                canvas.drawLine(13f, 12f, 16.5f, 12f, strokePaint)
            }

            QuickMenuItemId.PHRASES -> {
                rect.set(3f, 4f, 21f, 20f)
                canvas.drawRoundRect(rect, 2.5f, 2.5f, strokePaint)
                canvas.drawLine(7f, 15f, 9f, 9f, strokePaint)
                canvas.drawLine(9f, 9f, 11f, 15f, strokePaint)
                canvas.drawLine(7.6f, 13.2f, 10.4f, 13.2f, strokePaint)
                canvas.drawLine(13.5f, 9.5f, 17.5f, 9.5f, strokePaint)
                canvas.drawLine(13.5f, 12.5f, 17.5f, 12.5f, strokePaint)
                canvas.drawLine(13.5f, 15.5f, 16f, 15.5f, strokePaint)
            }
        }
        canvas.restore()
    }

    override fun setAlpha(alpha: Int) {
        strokePaint.alpha = alpha
        fillPaint.alpha = alpha
    }

    override fun setColorFilter(colorFilter: ColorFilter?) {
        strokePaint.colorFilter = colorFilter
        fillPaint.colorFilter = colorFilter
    }

    @Deprecated("Deprecated in Java")
    override fun getOpacity(): Int = PixelFormat.TRANSLUCENT
}

class QuickMenuPanelView(
    context: Context,
    private val controller: QuickMenuController,
    private val tokens: ThemeTokens,
) : GridLayout(context) {

    init {
        columnCount = 4
        rowCount = 3
        setBackgroundColor(PanelTheme.bg(tokens))
        val d = resources.displayMetrics.density
        val pad = PanelTheme.dp(6, d)
        setPadding(pad, PanelTheme.dp(4, d), pad, PanelTheme.dp(4, d))
        render()
    }

    fun render() {
        val d = resources.displayMetrics.density
        removeAllViews()
        controller.items().forEachIndexed { idx, item ->
            val color = if (item.isActive) PanelTheme.accent(tokens) else PanelTheme.text(tokens)
            val icon = QuickMenuIconDrawable(item.id, color, density = d).apply {
                val sz = PanelTheme.dp(24, d)
                setBounds(0, 0, sz, sz)
            }
            val tile = LinearLayout(context).apply {
                orientation = VERTICAL
                gravity = Gravity.CENTER
                setPadding(PanelTheme.dp(2, d), PanelTheme.dp(4, d), PanelTheme.dp(2, d), PanelTheme.dp(4, d))
                setOnClickListener {
                    controller.onTileClick(item.id)
                    render()
                }
            }
            val iconView = android.widget.ImageView(context).apply {
                setImageDrawable(icon)
                layoutParams = LinearLayout.LayoutParams(PanelTheme.dp(25, d), PanelTheme.dp(25, d))
            }
            val labelView = TextView(context).apply {
                text = item.label
                textSize = 11f
                gravity = Gravity.CENTER
                setTextColor(if (item.isActive) PanelTheme.accent(tokens) else PanelTheme.sub(tokens))
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply { topMargin = PanelTheme.dp(4, d) }
            }
            tile.addView(iconView)
            tile.addView(labelView)

            val lp = LayoutParams(GridLayout.spec(idx / 4, 1f), GridLayout.spec(idx % 4, 1f)).apply {
                width = 0
                height = 0
            }
            addView(tile, lp)
        }
    }
}

/**
 * Simple phrases sub-panel view wired to [QuickMenuController] / [PhraseStorePort].
 */
class QuickPhrasesSubPanelView(
    context: Context,
    private val controller: QuickMenuController,
    private val tokens: ThemeTokens,
) : LinearLayout(context) {

    private val listContainer = LinearLayout(context).apply { orientation = VERTICAL }

    init {
        val d = resources.displayMetrics.density
        orientation = VERTICAL
        setBackgroundColor(PanelTheme.bg(tokens))
        val pad = PanelTheme.dp(8, d)
        setPadding(pad, pad, pad, pad)

        val addRow = LinearLayout(context).apply {
            orientation = HORIZONTAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(6, d)
            }
        }
        val input = EditText(context).apply {
            hint = "新增常用短语..."
            textSize = 12.5f
            setTextColor(PanelTheme.text(tokens))
            setHintTextColor(PanelTheme.sub(tokens))
            background = PanelTheme.roundedBg(PanelTheme.surface(tokens), 8f, d)
            setPadding(PanelTheme.dp(10, d), PanelTheme.dp(6, d), PanelTheme.dp(10, d), PanelTheme.dp(6, d))
            layoutParams = LayoutParams(0, PanelTheme.dp(36, d), 1f).apply {
                marginEnd = PanelTheme.dp(6, d)
            }
        }
        val addBtn = Button(context).apply {
            text = "添加"
            isAllCaps = false
            textSize = 12.5f
            setTextColor(0xFFFFFFFF.toInt())
            background = PanelTheme.roundedBg(PanelTheme.accent(tokens), 8f, d)
            layoutParams = LayoutParams(PanelTheme.dp(64, d), PanelTheme.dp(36, d))
            setOnClickListener {
                controller.addPhrase(input.text.toString())
                input.setText("")
                render()
            }
        }
        addRow.addView(input)
        addRow.addView(addBtn)
        addView(addRow)

        val scroll = ScrollView(context).apply {
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f)
            addView(listContainer)
        }
        addView(scroll)
        render()
    }

    fun render() {
        val d = resources.displayMetrics.density
        listContainer.removeAllViews()
        controller.listPhrases().forEach { phrase ->
            val card = LinearLayout(context).apply {
                orientation = HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                background = PanelTheme.roundedBg(PanelTheme.surface(tokens), 10f, d)
                setPadding(PanelTheme.dp(10, d), PanelTheme.dp(8, d), PanelTheme.dp(10, d), PanelTheme.dp(8, d))
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = PanelTheme.dp(6, d)
                }
                setOnClickListener { controller.commitPhrase(phrase) }
            }
            card.addView(TextView(context).apply {
                text = phrase
                textSize = 12.5f
                setTextColor(PanelTheme.text(tokens))
                layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f)
            })
            card.addView(Button(context).apply {
                text = "删"
                isAllCaps = false
                textSize = 11f
                setTextColor(PanelTheme.sub(tokens))
                background = PanelTheme.roundedBg(PanelTheme.bg(tokens), 6f, d)
                layoutParams = LayoutParams(PanelTheme.dp(42, d), PanelTheme.dp(26, d))
                setOnClickListener {
                    controller.deletePhrase(phrase)
                    render()
                }
            })
            listContainer.addView(card)
        }
    }
}
