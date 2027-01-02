package com.typeneo.ime.panels

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Canvas
import android.graphics.ColorFilter
import android.graphics.DashPathEffect
import android.graphics.Paint
import android.graphics.Path
import android.graphics.PixelFormat
import android.graphics.RectF
import android.graphics.Typeface
import android.media.AudioAttributes
import android.media.AudioManager
import android.media.SoundPool
import android.os.Build
import android.os.VibrationAttributes
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.text.TextUtils
import android.util.Log
import com.typeneo.ime.R
import com.typeneo.ime.topbar.TopBarIconDrawable
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.FrameLayout
import android.widget.GridLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import com.typeneo.settings.CapsuleSliderView
import com.typeneo.settings.JellySwitchView
import com.typeneo.settings.SpringSegmentedControl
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
import com.typeneo.settings.KeyboardSkinCatalog
import kotlin.math.pow
import kotlin.math.roundToInt

enum class QuickMenuItemId(val label: String) {
    SKINS("皮肤外观"),
    SIZE("键盘调节"),
    SOUND("音效字体"),
    DICT("词库管理"),
    TOOLBAR("定制工具栏"),
    SWITCH_IME("切换输入法"),
    VOICE_CFG("语音设置"),
    BYOK("AI 模型配置"),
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

enum class KeyFeedbackKind {
    LETTER,
    MODIFIER,
    HEAVY,
}

interface KeyFeedbackDriver {
    fun playClickSound(kind: KeyFeedbackKind = KeyFeedbackKind.LETTER)
    fun performClickHaptic(kind: KeyFeedbackKind = KeyFeedbackKind.LETTER)
}

/**
 * Crisp Apple Taptic-inspired SoundPool + linear-motor VibrationEffect feedback driver.
 *
 * - Prioritizes API 30+ hardware-braked primitives (`PRIMITIVE_TICK`, or `PRIMITIVE_LOW_TICK`
 *   only when `PRIMITIVE_TICK` is unsupported) with continuous float `scale` for crisp taps and
 *   linear slider response; falls back to `VibrationEffect.createOneShot(ms, amp)` on devices
 *   lacking those primitives.
 * - Runs SoundPool.play() and Vibrator.vibrate() on a dedicated high-priority daemon executor
 *   so touch dispatch on the UI thread has zero Binder/audio IPC lag.
 * - Pre-builds & caches crisp linear-motor VibrationEffect primitives (`PRIMITIVE_LOW_TICK` /
 *   `PRIMITIVE_TICK` / `PRIMITIVE_CLICK`) with `VibrationAttributes.USAGE_MEDIA` on API 33+
 *   so HyperOS/Android global Touch Feedback mute does not silently drop TypeNeo's own toggle.
 * - Loads bundled ultra-short zero-onset click WAVs (`R.raw.key_tap`, `R.raw.key_mod`) with
 *   graceful fallback to `AudioManager.playSoundEffect`.
 */
class AndroidKeyFeedbackDriver(
    context: Context,
    soundResId: Int = 0,
    private val soundVolumeProvider: () -> Float = { 0.55f },
    private val hapticStrengthProvider: () -> Float = { 0.32f },
) : KeyFeedbackDriver {
    private val appContext: Context = context.applicationContext ?: context
    private val audioManager: AudioManager? =
        appContext.getSystemService(Context.AUDIO_SERVICE) as? AudioManager

    private val feedbackExecutor = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
        Thread(r, "typeneo-key-feedback").apply {
            isDaemon = true
            priority = Thread.MAX_PRIORITY
        }
    }

    private val soundPool: SoundPool? = runCatching {
        SoundPool.Builder()
            .setMaxStreams(6)
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_SONIFICATION)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                    .build(),
            )
            .build()
    }.getOrNull()

    private val readySoundIds = java.util.concurrent.ConcurrentHashMap.newKeySet<Int>()

    private val letterSoundId: Int = runCatching {
        soundPool?.setOnLoadCompleteListener { _, sampleId, status ->
            if (status == 0) readySoundIds.add(sampleId)
        }
        val res = if (soundResId != 0) soundResId else R.raw.key_tap
        soundPool?.load(appContext, res, 1) ?: 0
    }.getOrDefault(0)

    private val modifierSoundId: Int = runCatching {
        soundPool?.load(appContext, R.raw.key_mod, 1) ?: 0
    }.getOrDefault(0)

    @Suppress("DEPRECATION")
    private val vibrator: Vibrator? = runCatching {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            (appContext.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager)?.defaultVibrator
        } else {
            appContext.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
        }
    }.getOrNull()

    private val hasVibrator: Boolean = runCatching { vibrator?.hasVibrator() == true }.getOrDefault(false)

    private val hasAmplitudeControl: Boolean = runCatching {
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.O && vibrator?.hasAmplitudeControl() == true
    }.getOrDefault(false)

    private val supportsLowTick: Boolean = runCatching {
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            vibrator?.areAllPrimitivesSupported(VibrationEffect.Composition.PRIMITIVE_LOW_TICK) == true
    }.getOrDefault(false)

    private val supportsTick: Boolean = runCatching {
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.R &&
            vibrator?.areAllPrimitivesSupported(VibrationEffect.Composition.PRIMITIVE_TICK) == true
    }.getOrDefault(false)

    private val supportsClick: Boolean = runCatching {
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.R &&
            vibrator?.areAllPrimitivesSupported(VibrationEffect.Composition.PRIMITIVE_CLICK) == true
    }.getOrDefault(false)

    init {
        runCatching {
            Log.i(
                "TypeNeo",
                "AndroidKeyFeedbackDriver hasVibrator=$hasVibrator hasAmp=$hasAmplitudeControl lowTick=$supportsLowTick tick=$supportsTick click=$supportsClick",
            )
        }
    }

    private data class HapticEffectCache(
        val bucket: Int,
        val letter: VibrationEffect?,
        val modifier: VibrationEffect?,
        val heavy: VibrationEffect?,
    )

    // Pre-built and cached effects avoid repeated IPC capability/allocation work on steady slider values.
    @Volatile
    private var effectCache: HapticEffectCache = buildEffectCache(
        (sanitizeUnit(hapticStrengthProvider(), 0.32f) * 100f).roundToInt(),
    )

    private fun sanitizeUnit(value: Float, fallback: Float): Float =
        if (value.isNaN()) fallback else value.coerceIn(0f, 1f)

    private fun buildEffectCache(bucket: Int): HapticEffectCache {
        val strength = (bucket / 100f).coerceIn(0f, 1f)
        return HapticEffectCache(
            bucket = bucket,
            letter = buildVibrationEffect(KeyFeedbackKind.LETTER, strength),
            modifier = buildVibrationEffect(KeyFeedbackKind.MODIFIER, strength),
            heavy = buildVibrationEffect(KeyFeedbackKind.HEAVY, strength),
        )
    }

    // USAGE_MEDIA respects TypeNeo's own prefs.vibrateOn switch and prevents Xiaomi HyperOS from
    // dropping key haptics with IGNORED_FOR_SETTINGS when system global Touch Feedback is OFF.
    private val mediaVibrationAttrs: Any? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
        VibrationAttributes.Builder()
            .setUsage(VibrationAttributes.USAGE_MEDIA)
            .build()
    } else {
        null
    }

    private fun buildVibrationEffect(kind: KeyFeedbackKind, strength: Float): VibrationEffect? = runCatching {
        val s = sanitizeUnit(strength, 0.32f)
        if (s <= 0.005f) return@runCatching null
        // Priority 1: API 30+ hardware-braked primitives with continuous float scale.
        // Prefer PRIMITIVE_TICK for all key kinds (LOW_TICK only if TICK is unavailable) to avoid
        // dead 1ms taps and unbraked open-loop RTP ringing while preserving smooth slider scaling.
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && (supportsTick || supportsLowTick)) {
            val scale = computePrimitiveScale(kind, s) ?: return@runCatching null
            val primitiveId = if (supportsTick) {
                VibrationEffect.Composition.PRIMITIVE_TICK
            } else {
                VibrationEffect.Composition.PRIMITIVE_LOW_TICK
            }
            return@runCatching VibrationEffect.startComposition()
                .addPrimitive(primitiveId, scale)
                .compose()
        }
        // Priority 2: fallback on older devices lacking PRIMITIVE_TICK / PRIMITIVE_LOW_TICK.
        if (hasAmplitudeControl && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            return@runCatching computeOneShotParams(kind, s)?.let { (ms, amp) ->
                VibrationEffect.createOneShot(ms, amp)
            }
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            when (kind) {
                KeyFeedbackKind.LETTER -> VibrationEffect.createPredefined(VibrationEffect.EFFECT_TICK)
                KeyFeedbackKind.MODIFIER -> VibrationEffect.createPredefined(VibrationEffect.EFFECT_CLICK)
                KeyFeedbackKind.HEAVY -> VibrationEffect.createPredefined(VibrationEffect.EFFECT_HEAVY_CLICK)
            }
        } else {
            computeOneShotParams(kind, s)?.let { (ms, amp) ->
                VibrationEffect.createOneShot(ms, amp)
            }
        }
    }.getOrNull()

    override fun playClickSound(kind: KeyFeedbackKind) {
        val vol = sanitizeUnit(soundVolumeProvider(), 0.55f)
        if (vol <= 0.005f || feedbackExecutor.isShutdown) return
        runCatching {
            feedbackExecutor.execute {
                val id = if (kind == KeyFeedbackKind.LETTER) letterSoundId else modifierSoundId
                val volume = when (kind) {
                    KeyFeedbackKind.LETTER -> (vol * 0.85f).coerceIn(0f, 1f)
                    KeyFeedbackKind.MODIFIER -> (vol * 0.96f).coerceIn(0f, 1f)
                    KeyFeedbackKind.HEAVY -> vol
                }
                val rate = when (kind) {
                    KeyFeedbackKind.LETTER -> 1.0f
                    KeyFeedbackKind.MODIFIER -> 0.96f
                    KeyFeedbackKind.HEAVY -> 0.88f
                }
                if (id != 0 && readySoundIds.contains(id) && soundPool != null) {
                    val stream = soundPool.play(id, volume, volume, 1, 0, rate)
                    if (stream != 0) return@execute
                }
                runCatching {
                    val fx = when (kind) {
                        KeyFeedbackKind.LETTER -> AudioManager.FX_KEYPRESS_STANDARD
                        KeyFeedbackKind.MODIFIER -> AudioManager.FX_KEYPRESS_SPACEBAR
                        KeyFeedbackKind.HEAVY -> AudioManager.FX_KEYPRESS_DELETE
                    }
                    audioManager?.playSoundEffect(fx, (vol * 0.85f).coerceIn(0f, 1f))
                }
            }
        }
    }

    override fun performClickHaptic(kind: KeyFeedbackKind) {
        if (!hasVibrator || feedbackExecutor.isShutdown) return
        val v = vibrator ?: return
        val strength = sanitizeUnit(hapticStrengthProvider(), 0.32f)
        if (strength <= 0.005f) return
        val bucket = (strength * 100f).roundToInt()
        var cache = effectCache
        if (cache.bucket != bucket) {
            cache = buildEffectCache(bucket)
            effectCache = cache
        }
        val effect = when (kind) {
            KeyFeedbackKind.LETTER -> cache.letter
            KeyFeedbackKind.MODIFIER -> cache.modifier
            KeyFeedbackKind.HEAVY -> cache.heavy
        } ?: return
        runCatching {
            feedbackExecutor.execute {
                runCatching {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU && mediaVibrationAttrs is VibrationAttributes) {
                        v.vibrate(effect, mediaVibrationAttrs)
                    } else {
                        v.vibrate(effect)
                    }
                }
            }
        }
    }

    fun release() {
        runCatching { feedbackExecutor.shutdownNow() }
        soundPool?.release()
    }

    companion object {
        fun computePrimitiveScale(kind: KeyFeedbackKind, strength: Float): Float? {
            val s = if (strength.isNaN()) 0.32f else strength.coerceIn(0f, 1f)
            if (s <= 0.005f) return null
            val p = s.toDouble().pow(1.25).toFloat()
            return when (kind) {
                KeyFeedbackKind.LETTER -> (0.08f + 0.72f * p).coerceIn(0.08f, 0.80f)
                KeyFeedbackKind.MODIFIER -> (0.14f + 0.86f * p).coerceIn(0.14f, 1.00f)
                KeyFeedbackKind.HEAVY -> (0.20f + 0.80f * p).coerceIn(0.20f, 1.00f)
            }
        }

        fun computeOneShotParams(kind: KeyFeedbackKind, strength: Float): Pair<Long, Int>? {
            val s = if (strength.isNaN()) 0.32f else strength.coerceIn(0f, 1f)
            if (s <= 0.005f) return null
            val p = s.toDouble().pow(1.35).toFloat()
            val (ms, amp) = when (kind) {
                // Viable LRA start durations for legacy fallback motors lacking primitive support.
                KeyFeedbackKind.LETTER ->
                    (4L + (2f * s).roundToInt()).coerceIn(4L, 6L) to
                        (30f + 225f * p).roundToInt().coerceIn(30, 255)
                KeyFeedbackKind.MODIFIER ->
                    (6L + (2f * s).roundToInt()).coerceIn(6L, 8L) to
                        (38f + 217f * p).roundToInt().coerceIn(30, 255)
                KeyFeedbackKind.HEAVY ->
                    (8L + (2f * s).roundToInt()).coerceIn(8L, 10L) to
                        (48f + 207f * p).roundToInt().coerceIn(30, 255)
            }
            return ms to amp
        }
    }
}

class KeyFeedbackController(
    private val prefStore: PrefStorePort,
    private val driver: KeyFeedbackDriver,
) {
    fun onKeyFeedback(kind: KeyFeedbackKind = KeyFeedbackKind.LETTER) {
        val prefs = prefStore.prefs.value
        if (prefs.soundOn) driver.playClickSound(kind)
        if (prefs.vibrateOn) driver.performClickHaptic(kind)
    }

    fun playSoundSample(kind: KeyFeedbackKind = KeyFeedbackKind.LETTER) {
        driver.playClickSound(kind)
    }

    fun playHapticSample(kind: KeyFeedbackKind = KeyFeedbackKind.LETTER) {
        driver.performClickHaptic(kind)
    }
}

interface QuickMenuCallbacks {
    fun onOpenSettings() {}
    fun onOpenDictSettings() {}
    fun onOpenByokSettings() {}
    fun onOpenSkinSettings() {}
    fun onOpenQuickSub(itemId: QuickMenuItemId, label: String) {}
    fun onToggleFloatCapsule(desiredEnabled: Boolean) {}
    fun onSwitchInputMethod() {}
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
            QuickMenuItemId.CAPSULE -> {
                val next = !prefStore.prefs.value.floatCapsuleOn
                callbacks.onToggleFloatCapsule(next)
            }

            QuickMenuItemId.SETTINGS -> callbacks.onOpenSettings()

            QuickMenuItemId.DICT -> callbacks.onOpenDictSettings()

            QuickMenuItemId.BYOK -> callbacks.onOpenByokSettings()

            QuickMenuItemId.SWITCH_IME -> callbacks.onSwitchInputMethod()

            else -> {
                subPanelHost.openPanel(SubPanelId.QUICK_SUB, preserveTarget = true)
                callbacks.onOpenQuickSub(id, id.label)
            }
        }
    }

    // ---- Preferences mutations ----
    fun currentPrefs(): TypeNeoPrefs = prefStore.prefs.value

    fun playFeedbackSample() {
        feedbackController.onKeyFeedback()
    }

    fun playSoundSample() {
        feedbackController.playSoundSample()
    }

    fun playHapticSample(kind: KeyFeedbackKind = KeyFeedbackKind.LETTER) {
        feedbackController.playHapticSample(kind)
    }

    fun updateHeightTier(tier: KeyboardHeightTier): TypeNeoPrefs =
        prefStore.update { it.copy(heightTier = tier) }

    fun updateOpacity(opacity: Float): TypeNeoPrefs =
        prefStore.update { it.copy(opacity = opacity.coerceIn(0.6f, 1.0f)) }

    fun updateKeyFontScale(scale: Float): TypeNeoPrefs =
        prefStore.update {
            val safe = if (scale.isFinite()) scale.coerceIn(0.8f, 1.3f) else 1.0f
            it.copy(keyFontScale = safe)
        }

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
    private var lastDeletedPhrase: String? = null
    private var lastDeletedPhraseIndex: Int = -1

    fun listPhrases(): List<String> = phraseStore.listPhrases()

    fun addPhrase(text: String) {
        val trimmed = text.trim()
        if (trimmed.isNotEmpty()) {
            phraseStore.addPhrase(trimmed)
        }
    }

    fun showToast(message: String) {
        subPanelHost.showToast(message)
    }

    fun deletePhrase(text: String) {
        val before = phraseStore.listPhrases()
        val idx = before.indexOf(text)
        phraseStore.deletePhrase(text)
        if (idx >= 0) {
            lastDeletedPhrase = text
            lastDeletedPhraseIndex = idx
        }
    }

    fun hasPendingDeletedPhraseUndo(): Boolean = lastDeletedPhrase != null

    fun pendingDeletedPhrasePreview(): String? = lastDeletedPhrase

    fun undoLastDeletedPhrase(): Boolean {
        val phrase = lastDeletedPhrase ?: return false
        lastDeletedPhrase = null
        lastDeletedPhraseIndex = -1
        phraseStore.addPhrase(phrase)
        return true
    }

    fun clearDeletedPhraseUndo() {
        lastDeletedPhrase = null
        lastDeletedPhraseIndex = -1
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
            QuickMenuItemId.SKINS -> {
                // Artist palette outline with 3 small color dots and thumb hole
                path.reset()
                path.moveTo(12f, 3.5f)
                path.cubicTo(7f, 3.5f, 3.5f, 7f, 3.5f, 11.8f)
                path.cubicTo(3.5f, 16.5f, 7f, 20f, 11.5f, 20f)
                path.cubicTo(13.6f, 20f, 14.2f, 18.8f, 14.2f, 17.5f)
                path.cubicTo(14.2f, 16.3f, 15.1f, 15.5f, 16.3f, 15.5f)
                path.lineTo(17.8f, 15.5f)
                path.cubicTo(19.6f, 15.5f, 20.6f, 13.8f, 20.6f, 11.8f)
                path.cubicTo(20.6f, 7f, 16.9f, 3.5f, 12f, 3.5f)
                path.close()
                canvas.drawPath(path, strokePaint)
                canvas.drawCircle(8.4f, 10.6f, 1.15f, strokePaint)
                canvas.drawCircle(11.4f, 7.8f, 1.15f, strokePaint)
                canvas.drawCircle(15.2f, 8.6f, 1.15f, strokePaint)
                canvas.drawCircle(16.8f, 12.1f, 1.15f, strokePaint)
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

            QuickMenuItemId.DICT -> {
                // Crisp 24x24 outline open book / dictionary with center spine and text lines
                path.reset()
                // Left page
                path.moveTo(12f, 6.2f)
                path.cubicTo(10f, 4.7f, 6.8f, 4.5f, 3.8f, 5.4f)
                path.lineTo(3.8f, 18.4f)
                path.cubicTo(6.8f, 17.5f, 10f, 17.8f, 12f, 19.3f)
                // Right page
                path.cubicTo(14f, 17.8f, 17.2f, 17.5f, 20.2f, 18.4f)
                path.lineTo(20.2f, 5.4f)
                path.cubicTo(17.2f, 4.5f, 14f, 4.7f, 12f, 6.2f)
                canvas.drawPath(path, strokePaint)
                // Center spine
                canvas.drawLine(12f, 6.2f, 12f, 19.3f, strokePaint)
                // Left page text lines
                canvas.drawLine(6.4f, 9.6f, 9.6f, 9.6f, strokePaint)
                canvas.drawLine(6.4f, 13.0f, 9.6f, 13.0f, strokePaint)
                // Right page text lines
                canvas.drawLine(14.4f, 9.6f, 17.6f, 9.6f, strokePaint)
                canvas.drawLine(14.4f, 13.0f, 17.6f, 13.0f, strokePaint)
            }

            QuickMenuItemId.TOOLBAR -> {
                rect.set(3f, 4f, 21f, 20f)
                canvas.drawRoundRect(rect, 3f, 3f, strokePaint)
                canvas.drawLine(3f, 9f, 21f, 9f, strokePaint)
                canvas.drawLine(12f, 12f, 12f, 17f, strokePaint)
                canvas.drawLine(9.5f, 14.5f, 14.5f, 14.5f, strokePaint)
            }

            QuickMenuItemId.SWITCH_IME -> {
                // Clean 24x24 thin-line globe + separated bidirectional swap badge for IME picker.
                canvas.drawCircle(10f, 10f, 6.5f, strokePaint)
                canvas.drawLine(3.5f, 10f, 16.5f, 10f, strokePaint)
                rect.set(7.2f, 3.5f, 12.8f, 16.5f)
                canvas.drawOval(rect, strokePaint)
                // Bottom-right bidirectional swap arrows (clear of globe outline)
                canvas.drawLine(15f, 16.5f, 21f, 16.5f, strokePaint)
                canvas.drawLine(19f, 14.5f, 21f, 16.5f, strokePaint)
                canvas.drawLine(15f, 20f, 21f, 20f, strokePaint)
                canvas.drawLine(17f, 18f, 15f, 20f, strokePaint)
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
    private var tokens: ThemeTokens,
) : GridLayout(context) {

    init {
        columnCount = 4
        rowCount = 3
        val d = resources.displayMetrics.density
        val pad = PanelTheme.dp(6, d)
        setPadding(pad, PanelTheme.dp(4, d), pad, PanelTheme.dp(4, d))
        render()
    }

    fun updateTokens(newTokens: ThemeTokens) {
        tokens = newTokens
        render()
    }

    fun render() {
        val d = resources.displayMetrics.density
        background = PanelTheme.panelBackground(tokens)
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
                isClickable = true
                isFocusable = true
                background = PanelTheme.pressableRoundedBg(
                    color = if (item.isActive) PanelTheme.accentSoft(tokens) else 0x00000000,
                    radiusDp = 10f,
                    density = d,
                    rippleColor = if (tokens.isDark) 0x2BFFFFFF else 0x1F000000,
                )
                setPadding(PanelTheme.dp(2, d), PanelTheme.dp(4, d), PanelTheme.dp(2, d), PanelTheme.dp(4, d))
                setOnClickListener {
                    controller.onTileClick(item.id)
                    if (item.id == QuickMenuItemId.CAPSULE) {
                        render()
                    }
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
                setMargins(PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(2, d))
            }
            addView(tile, lp)
        }
    }
}

/**
 * BYOK quick-switch option descriptor passed into [QuickSubPanelView].
 */
data class QuickByokProviderOption(
    val id: String,
    val name: String,
    val modelId: String,
    val isActiveThink: Boolean,
)

/**
 * Non-focusable phrases sub-panel view (zero EditText inside IME FLAG_NOT_FOCUSABLE window!).
 * Supports adding from system clipboard or current host draft/selection.
 */
class QuickPhrasesSubPanelView(
    context: Context,
    private val controller: QuickMenuController,
    private var tokens: ThemeTokens,
    private val systemClipboardProvider: (() -> String?)? = null,
    private val currentInputTextProvider: (() -> String?)? = null,
) : LinearLayout(context) {

    private val listContainer = LinearLayout(context).apply { orientation = VERTICAL }
    private val addClipBtn: Button
    private val addDraftBtn: Button
    private val undoBanner: LinearLayout
    private val undoLabel: TextView
    private val undoActionBtn: TextView
    private var undoExpireRunnable: Runnable? = null

    override fun onDetachedFromWindow() {
        clearUndoBanner(clearControllerState = false)
        super.onDetachedFromWindow()
    }

    private fun clearUndoBanner(clearControllerState: Boolean = true) {
        undoExpireRunnable?.let { removeCallbacks(it) }
        undoExpireRunnable = null
        if (clearControllerState) {
            controller.clearDeletedPhraseUndo()
        }
        undoBanner.visibility = View.GONE
    }

    private fun showUndoBanner(deletedPhrase: String) {
        undoExpireRunnable?.let { removeCallbacks(it) }
        val snippet = if (deletedPhrase.length > 14) deletedPhrase.take(14) + "…" else deletedPhrase
        undoLabel.text = "已删除「$snippet」"
        undoBanner.visibility = View.VISIBLE
        val r = Runnable {
            undoExpireRunnable = null
            controller.clearDeletedPhraseUndo()
            undoBanner.visibility = View.GONE
        }
        undoExpireRunnable = r
        postDelayed(r, 5000L)
    }

    init {
        val d = resources.displayMetrics.density
        orientation = VERTICAL
        background = PanelTheme.panelBackground(tokens)
        val pad = PanelTheme.dp(8, d)
        setPadding(pad, PanelTheme.dp(6, d), pad, PanelTheme.dp(6, d))

        val addRow = LinearLayout(context).apply {
            orientation = HORIZONTAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(6, d)
            }
        }
        addClipBtn = PanelTheme.flatButton(
            context = context,
            label = "+ 存剪贴板",
            textColor = PanelTheme.accent(tokens),
            bgColor = PanelTheme.accentSoft(tokens),
            radiusDp = 10f,
            density = d,
            textSizeSp = 12f,
            padHDp = 8,
        ) {
            val clip = systemClipboardProvider?.invoke()?.trim().orEmpty()
            if (clip.isEmpty()) {
                controller.showToast("剪贴板为空")
            } else {
                controller.addPhrase(clip)
                controller.showToast("已添加常用短语")
                render()
            }
        }.apply {
            layoutParams = LayoutParams(0, PanelTheme.dp(34, d), 1f).apply {
                marginEnd = PanelTheme.dp(6, d)
            }
        }
        addRow.addView(addClipBtn)
        addDraftBtn = PanelTheme.flatButton(
            context = context,
            label = "+ 存当前输入",
            textColor = PanelTheme.text(tokens),
            bgColor = PanelTheme.surface(tokens),
            radiusDp = 10f,
            density = d,
            textSizeSp = 12f,
            strokeColor = PanelTheme.border(tokens),
            strokeWidthDp = 0.5f,
            padHDp = 8,
        ) {
            val current = currentInputTextProvider?.invoke()?.trim().orEmpty()
            if (current.isEmpty()) {
                controller.showToast("当前输入框为空")
            } else {
                controller.addPhrase(current)
                controller.showToast("已添加常用短语")
                render()
            }
        }.apply {
            layoutParams = LayoutParams(0, PanelTheme.dp(34, d), 1f)
        }
        addRow.addView(addDraftBtn)
        addView(addRow)

        undoLabel = TextView(context).apply {
            textSize = 12f
            maxLines = 1
            ellipsize = android.text.TextUtils.TruncateAt.END
            setTextColor(PanelTheme.text(tokens))
            layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = PanelTheme.dp(8, d)
            }
        }
        undoActionBtn = TextView(context).apply {
            text = "撤销"
            textSize = 12f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            setTextColor(PanelTheme.accent(tokens))
            setPadding(PanelTheme.dp(10, d), PanelTheme.dp(4, d), PanelTheme.dp(10, d), PanelTheme.dp(4, d))
            background = PanelTheme.pressableRoundedBg(PanelTheme.accentSoft(tokens), 999f, d)
            setOnClickListener {
                if (controller.undoLastDeletedPhrase()) {
                    clearUndoBanner(clearControllerState = false)
                    controller.showToast("已恢复短语")
                    render()
                }
            }
        }
        undoBanner = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            visibility = View.GONE
            background = PanelTheme.roundedBg(
                PanelTheme.surface(tokens),
                12f,
                d,
                strokeColor = PanelTheme.accent(tokens),
                strokeWidthDp = 0.75f,
            )
            setPadding(PanelTheme.dp(10, d), PanelTheme.dp(6, d), PanelTheme.dp(8, d), PanelTheme.dp(6, d))
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(6, d)
            }
            addView(undoLabel)
            addView(undoActionBtn)
        }
        addView(undoBanner)

        val scroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f)
            addView(listContainer)
        }
        addView(scroll)
        render()
    }

    fun updateTokens(newTokens: ThemeTokens) {
        tokens = newTokens
        val d = resources.displayMetrics.density
        background = PanelTheme.panelBackground(tokens)
        addClipBtn.apply {
            setTextColor(PanelTheme.accent(tokens))
            background = PanelTheme.pressableRoundedBg(PanelTheme.accentSoft(tokens), 10f, d)
        }
        addDraftBtn.apply {
            setTextColor(PanelTheme.text(tokens))
            background = PanelTheme.pressableRoundedBg(
                PanelTheme.surface(tokens),
                10f,
                d,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.5f,
            )
        }
        undoBanner.background = PanelTheme.roundedBg(
            PanelTheme.surface(tokens),
            12f,
            d,
            strokeColor = PanelTheme.accent(tokens),
            strokeWidthDp = 0.75f,
        )
        undoLabel.setTextColor(PanelTheme.text(tokens))
        undoActionBtn.setTextColor(PanelTheme.accent(tokens))
        undoActionBtn.background = PanelTheme.pressableRoundedBg(PanelTheme.accentSoft(tokens), 999f, d)
        render()
    }

    fun render() {
        val d = resources.displayMetrics.density
        listContainer.removeAllViews()
        val phrases = controller.listPhrases()
        if (phrases.isEmpty()) {
            listContainer.addView(TextView(context).apply {
                text = "暂无常用短语，可从剪贴板或当前输入快速添加"
                textSize = 12f
                gravity = Gravity.CENTER
                setTextColor(PanelTheme.sub(tokens))
                setPadding(0, PanelTheme.dp(20, d), 0, PanelTheme.dp(20, d))
            })
            return
        }
        phrases.forEach { phrase ->
            val card = LinearLayout(context).apply {
                orientation = HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                isClickable = true
                isFocusable = true
                background = PanelTheme.pressableRoundedBg(
                    PanelTheme.surface(tokens),
                    14f,
                    d,
                    strokeColor = PanelTheme.border(tokens),
                    strokeWidthDp = 0.5f,
                )
                setPadding(PanelTheme.dp(12, d), PanelTheme.dp(9, d), PanelTheme.dp(10, d), PanelTheme.dp(9, d))
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = PanelTheme.dp(6, d)
                }
                setOnClickListener { controller.commitPhrase(phrase) }
            }
            card.addView(TextView(context).apply {
                text = phrase
                textSize = 13.5f
                setLineSpacing(0f, 1.32f)
                maxLines = 2
                ellipsize = android.text.TextUtils.TruncateAt.END
                setTextColor(PanelTheme.text(tokens))
                layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = PanelTheme.dp(8, d)
                }
            })
            card.addView(PanelTheme.flatButton(
                context = context,
                label = "删除",
                textColor = PanelTheme.sub(tokens),
                bgColor = PanelTheme.bg(tokens),
                radiusDp = 8f,
                density = d,
                textSizeSp = 11f,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.5f,
                padHDp = 8,
            ) {
                controller.deletePhrase(phrase)
                showUndoBanner(phrase)
                render()
            }.apply {
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(28, d))
            })
            listContainer.addView(card)
        }
    }
}

/**
 * Interactive scrollable sub-panel covering all 9 QuickMenu sub-views matching the HTML `quick-card` design.
 * Strictly zero EditText (safe inside FLAG_NOT_FOCUSABLE IME window).
 */
class QuickSubPanelView(
    context: Context,
    private val itemId: QuickMenuItemId,
    private val controller: QuickMenuController,
    private var tokens: ThemeTokens,
    private val activeThinkLabelProvider: () -> String = { "未配置" },
    private val configuredByokProviders: () -> List<QuickByokProviderOption> = { emptyList() },
    private val onSelectThinkProvider: (String) -> Unit = {},
    private val onOpenByokSettings: () -> Unit = {},
    private val systemClipboardProvider: (() -> String?)? = null,
    private val currentInputTextProvider: (() -> String?)? = null,
    private val soundVolumeProvider: () -> Float = { 0.55f },
    private val onSoundVolumeChanged: (Float) -> Unit = {},
    private val hapticStrengthProvider: () -> Float = { 0.32f },
    private val onHapticStrengthChanged: (Float) -> Unit = {},
    private val keyOpacityProvider: (() -> Float)? = null,
    private val onKeyOpacityChanged: ((Float) -> Unit)? = null,
    private val activeSkinIdProvider: () -> String = { KeyboardSkinCatalog.ID_CLOUD_MIST },
    private val onSelectSkin: (String) -> Unit = {},
    private val onOpenSkinSettings: () -> Unit = {},
) : LinearLayout(context) {

    private val body = LinearLayout(context).apply { orientation = VERTICAL }
    private var phrasesView: QuickPhrasesSubPanelView? = null
    private var isDraggingSlider = false
    internal data class SliderThemeKey(
        val isDark: Boolean,
        val bg: Int,
        val surface: Int,
        val border: Int,
        val text: Int,
        val accent: Int,
        val accentSoft: Int,
    )

    companion object {
        internal fun shouldReuseSoundSliders(
            itemId: QuickMenuItemId,
            cachedKey: SliderThemeKey?,
            currentKey: SliderThemeKey,
            hasAllSliders: Boolean,
        ): Boolean = itemId == QuickMenuItemId.SOUND && cachedKey == currentKey && hasAllSliders
    }

    private fun currentSliderThemeKey(t: ThemeTokens = tokens): SliderThemeKey =
        SliderThemeKey(
            isDark = t.isDark,
            bg = PanelTheme.bg(t),
            surface = PanelTheme.surface(t),
            border = PanelTheme.border(t),
            text = PanelTheme.text(t),
            accent = PanelTheme.accent(t),
            accentSoft = PanelTheme.accentSoft(t),
        )

    private var activeSoundSlider: CapsuleSliderView? = null
    private var activeSoundValueView: TextView? = null
    private var activeHapticSlider: CapsuleSliderView? = null
    private var activeHapticValueView: TextView? = null
    private var activeFontSlider: CapsuleSliderView? = null
    private var activeFontValueView: TextView? = null
    private var lastSliderThemeKey: SliderThemeKey? = null

    override fun onDetachedFromWindow() {
        isDraggingSlider = false
        super.onDetachedFromWindow()
    }

    init {
        val d = resources.displayMetrics.density
        orientation = VERTICAL
        background = PanelTheme.panelBackground(tokens)
        if (itemId == QuickMenuItemId.PHRASES) {
            val pv = QuickPhrasesSubPanelView(
                context = context,
                controller = controller,
                tokens = tokens,
                systemClipboardProvider = systemClipboardProvider,
                currentInputTextProvider = currentInputTextProvider,
            )
            phrasesView = pv
            addView(pv, LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT))
        } else {
            val pad = PanelTheme.dp(8, d)
            setPadding(pad, PanelTheme.dp(6, d), pad, PanelTheme.dp(6, d))
            val scroll = ScrollView(context).apply {
                isVerticalScrollBarEnabled = false
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.MATCH_PARENT)
                addView(body)
            }
            addView(scroll)
            render()
        }
    }

    fun updateTokens(newTokens: ThemeTokens) {
        val nextThemeKey = currentSliderThemeKey(newTokens)
        val visualThemeChanged = lastSliderThemeKey != nextThemeKey
        tokens = newTokens
        if (visualThemeChanged || itemId != QuickMenuItemId.SOUND) {
            background = PanelTheme.panelBackground(tokens)
            if (visualThemeChanged) {
                lastSliderThemeKey = null
            }
        }
        phrasesView?.let {
            it.updateTokens(newTokens)
            return
        }
        render()
    }

    fun render() {
        phrasesView?.let {
            it.render()
            return
        }
        if (isDraggingSlider) return
        val d = resources.displayMetrics.density
        val prefs = controller.currentPrefs()
        val themeKey = currentSliderThemeKey(tokens)
        val hasAllSliders = activeSoundSlider != null &&
            activeHapticSlider != null &&
            activeFontSlider != null
        if (!shouldReuseSoundSliders(itemId, lastSliderThemeKey, themeKey, hasAllSliders)) {
            body.removeAllViews()
            activeSoundSlider = null
            activeSoundValueView = null
            activeHapticSlider = null
            activeHapticValueView = null
            activeFontSlider = null
            activeFontValueView = null
            lastSliderThemeKey = null
        }

        when (itemId) {
            QuickMenuItemId.SKINS -> {
                val activeId = activeSkinIdProvider()
                val grid = GridLayout(context).apply {
                    columnCount = 3
                    rowCount = 2
                    layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT)
                }
                val accentColor = PanelTheme.accent(tokens)
                val borderColor = PanelTheme.border(tokens)
                val textColor = PanelTheme.text(tokens)
                val subColor = PanelTheme.sub(tokens)
                val tileMargin = PanelTheme.dp(3, d)
                val previewHeight = PanelTheme.dp(42, d)

                KeyboardSkinCatalog.PRESETS.forEachIndexed { idx, spec ->
                    val isCurrent = spec.id == activeId
                    val card = LinearLayout(context).apply {
                        orientation = VERTICAL
                        gravity = Gravity.CENTER_HORIZONTAL
                        isClickable = true
                        isFocusable = true
                        background = PanelTheme.pressableRoundedBg(
                            if (isCurrent) PanelTheme.accentSoft(tokens) else PanelTheme.surface(tokens),
                            11f,
                            d,
                            strokeColor = if (isCurrent) accentColor else borderColor,
                            strokeWidthDp = if (isCurrent) 1.6f else 0.7f,
                        )
                        setPadding(PanelTheme.dp(6, d), PanelTheme.dp(6, d), PanelTheme.dp(6, d), PanelTheme.dp(6, d))
                        setOnClickListener {
                            onSelectSkin(spec.id)
                            PanelTheme.syncSkin(
                                skin = spec,
                                customBgEnabled = false,
                                effectiveIsDark = spec.isDark,
                            )
                            updateTokens(tokens.copy(isDark = spec.isDark))
                        }
                    }

                    // Mini visual keyboard preview box
                    val previewBox = FrameLayout(context).apply {
                        background = android.graphics.drawable.GradientDrawable().apply {
                            if (spec.bgColors.size >= 2) {
                                orientation = android.graphics.drawable.GradientDrawable.Orientation.TOP_BOTTOM
                                colors = spec.bgColors.copyOf()
                            } else {
                                setColor(spec.bgColors.firstOrNull() ?: 0xFFEEF1F5.toInt())
                            }
                            cornerRadius = 8f * d
                            setStroke(PanelTheme.dp(1, d).coerceAtLeast(1), spec.topBarBorder)
                        }
                        layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, previewHeight).apply {
                            bottomMargin = PanelTheme.dp(5, d)
                        }
                    }

                    val keyRow = LinearLayout(context).apply {
                        orientation = HORIZONTAL
                        gravity = Gravity.CENTER
                        setPadding(PanelTheme.dp(6, d), 0, PanelTheme.dp(6, d), PanelTheme.dp(6, d))
                        layoutParams = FrameLayout.LayoutParams(
                            FrameLayout.LayoutParams.MATCH_PARENT,
                            FrameLayout.LayoutParams.WRAP_CONTENT,
                            Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL,
                        )
                    }
                    repeat(2) {
                        keyRow.addView(
                            View(context).apply {
                                background = PanelTheme.roundedBg(
                                    spec.keyNormal,
                                    3f,
                                    d,
                                    strokeColor = spec.keyStroke.takeIf { it != 0 },
                                    strokeWidthDp = 0.5f,
                                )
                                layoutParams = LinearLayout.LayoutParams(0, PanelTheme.dp(13, d), 1f).apply {
                                    marginEnd = PanelTheme.dp(3, d)
                                }
                            },
                        )
                    }
                    keyRow.addView(
                        View(context).apply {
                            val isObsidian = spec.id == KeyboardSkinCatalog.ID_OBSIDIAN_NIGHT
                            background = PanelTheme.roundedBg(
                                color = if (isObsidian) 0xFF181C28.toInt() else spec.accent,
                                radiusDp = 3f,
                                density = d,
                                strokeColor = if (isObsidian) spec.accent else null,
                                strokeWidthDp = if (isObsidian) 0.8f else 0f,
                            )
                            layoutParams = LinearLayout.LayoutParams(0, PanelTheme.dp(13, d), 1.15f)
                        },
                    )
                    previewBox.addView(keyRow)

                    if (isCurrent) {
                        previewBox.addView(
                            TextView(context).apply {
                                text = "✓"
                                textSize = 9f
                                typeface = Typeface.DEFAULT_BOLD
                                gravity = Gravity.CENTER
                                setTextColor(PanelTheme.onAccent(tokens))
                                background = android.graphics.drawable.GradientDrawable().apply {
                                    shape = android.graphics.drawable.GradientDrawable.OVAL
                                    setColor(accentColor)
                                }
                                layoutParams = FrameLayout.LayoutParams(
                                    PanelTheme.dp(15, d),
                                    PanelTheme.dp(15, d),
                                    Gravity.TOP or Gravity.END,
                                ).apply {
                                    topMargin = PanelTheme.dp(3, d)
                                    marginEnd = PanelTheme.dp(3, d)
                                }
                            },
                        )
                    }
                    card.addView(previewBox)

                    card.addView(TextView(context).apply {
                        text = spec.name
                        textSize = 11.5f
                        typeface = Typeface.DEFAULT_BOLD
                        gravity = Gravity.CENTER
                        maxLines = 1
                        ellipsize = TextUtils.TruncateAt.END
                        setTextColor(if (isCurrent) accentColor else textColor)
                        layoutParams = LinearLayout.LayoutParams(
                            LayoutParams.MATCH_PARENT,
                            LayoutParams.WRAP_CONTENT,
                        )
                    })
                    card.addView(TextView(context).apply {
                        text = if (isCurrent) "使用中" else if (spec.isDark) "暗色" else "浅色"
                        textSize = 9.5f
                        gravity = Gravity.CENTER
                        maxLines = 1
                        setTextColor(if (isCurrent) accentColor else subColor)
                        layoutParams = LinearLayout.LayoutParams(
                            LayoutParams.MATCH_PARENT,
                            LayoutParams.WRAP_CONTENT,
                        ).apply { topMargin = PanelTheme.dp(1, d) }
                    })

                    val lp = GridLayout.LayoutParams(
                        GridLayout.spec(idx / 3),
                        GridLayout.spec(idx % 3, 1f),
                    ).apply {
                        width = 0
                        height = LayoutParams.WRAP_CONTENT
                        setMargins(tileMargin, tileMargin, tileMargin, tileMargin)
                    }
                    grid.addView(card, lp)
                }

                // 6th tile: Custom background / opacity settings
                val customCard = LinearLayout(context).apply {
                    orientation = VERTICAL
                    gravity = Gravity.CENTER_HORIZONTAL
                    isClickable = true
                    isFocusable = true
                    background = PanelTheme.pressableRoundedBg(
                        PanelTheme.accentSoft(tokens),
                        11f,
                        d,
                        strokeColor = KeyboardSkinCatalog.applyAlpha(accentColor, 0.45f),
                        strokeWidthDp = 0.9f,
                    )
                    setPadding(PanelTheme.dp(6, d), PanelTheme.dp(6, d), PanelTheme.dp(6, d), PanelTheme.dp(6, d))
                    setOnClickListener { onOpenSkinSettings() }
                }
                val customIconBox = FrameLayout(context).apply {
                    layoutParams = LinearLayout.LayoutParams(LayoutParams.MATCH_PARENT, previewHeight).apply {
                        bottomMargin = PanelTheme.dp(5, d)
                    }
                }
                val paletteIcon = QuickMenuIconDrawable(QuickMenuItemId.SKINS, accentColor, density = d).apply {
                    val sz = PanelTheme.dp(24, d)
                    setBounds(0, 0, sz, sz)
                }
                customIconBox.addView(
                    ImageView(context).apply {
                        setImageDrawable(paletteIcon)
                        layoutParams = FrameLayout.LayoutParams(
                            PanelTheme.dp(24, d),
                            PanelTheme.dp(24, d),
                            Gravity.CENTER,
                        )
                    },
                )
                customCard.addView(customIconBox)
                customCard.addView(TextView(context).apply {
                    text = "自定义"
                    textSize = 11.5f
                    typeface = Typeface.DEFAULT_BOLD
                    gravity = Gravity.CENTER
                    maxLines = 1
                    setTextColor(accentColor)
                    layoutParams = LinearLayout.LayoutParams(
                        LayoutParams.MATCH_PARENT,
                        LayoutParams.WRAP_CONTENT,
                    )
                })
                customCard.addView(TextView(context).apply {
                    text = "背景/透明度"
                    textSize = 9.5f
                    gravity = Gravity.CENTER
                    maxLines = 1
                    setTextColor(subColor)
                    layoutParams = LinearLayout.LayoutParams(
                        LayoutParams.MATCH_PARENT,
                        LayoutParams.WRAP_CONTENT,
                    ).apply { topMargin = PanelTheme.dp(1, d) }
                })
                grid.addView(
                    customCard,
                    GridLayout.LayoutParams(
                        GridLayout.spec(1),
                        GridLayout.spec(2, 1f),
                    ).apply {
                        width = 0
                        height = LayoutParams.WRAP_CONTENT
                        setMargins(tileMargin, tileMargin, tileMargin, tileMargin)
                    },
                )

                body.addView(grid)
            }

            QuickMenuItemId.SIZE -> {
                addCard(
                    "键盘高度",
                    makeSegmented(
                        listOf(
                            KeyboardHeightTier.COMPACT to "紧凑",
                            KeyboardHeightTier.STANDARD to "标准",
                            KeyboardHeightTier.TALL to "舒适",
                        ),
                        prefs.heightTier,
                        d,
                    ) {
                        controller.updateHeightTier(it)
                    },
                    d,
                )
                val currentOp = keyOpacityProvider?.invoke() ?: prefs.opacity
                addCard(
                    "键盘透明度",
                    makeSegmented(
                        listOf(0.82f to "82%", 0.92f to "92%", 1.0f to "100%"),
                        listOf(0.82f, 0.92f, 1.0f).minByOrNull { kotlin.math.abs(it - currentOp) } ?: 1.0f,
                        d,
                    ) {
                        controller.updateOpacity(it)
                        onKeyOpacityChanged?.invoke(it)
                    },
                    d,
                )
                addCard(
                    "单手模式",
                    makeSegmented(
                        listOf(HandModePref.OFF to "全宽", HandModePref.LEFT to "左靠", HandModePref.RIGHT to "右靠"),
                        prefs.handMode,
                        d,
                    ) {
                        controller.updateHandMode(it)
                    },
                    d,
                )
            }

            QuickMenuItemId.SOUND -> {
                val rawSound = soundVolumeProvider()
                val safeSound = if (rawSound.isNaN()) 0.55f else rawSound.coerceIn(0f, 1f)
                val targetSoundPct = if (prefs.soundOn) (safeSound * 100f).roundToInt().coerceIn(0, 100) else 0
                val rawHaptic = hapticStrengthProvider()
                val safeHaptic = if (rawHaptic.isNaN()) 0.32f else rawHaptic.coerceIn(0f, 1f)
                val targetHapticPct = if (prefs.vibrateOn) (safeHaptic * 100f).roundToInt().coerceIn(0, 100) else 0
                val rawFont = prefs.keyFontScale
                val safeFont = if (rawFont.isFinite()) rawFont.coerceIn(0.80f, 1.30f) else 1.0f
                val targetFontPct = (safeFont * 100f).roundToInt().coerceIn(80, 130)
                val fontFormatter: (Int) -> String = { pct ->
                    if (pct == 100) "100% · 标准" else "${pct}%"
                }

                val sBar = activeSoundSlider
                val sVal = activeSoundValueView
                val hBar = activeHapticSlider
                val hVal = activeHapticValueView
                val fBar = activeFontSlider
                val fVal = activeFontValueView
                if (lastSliderThemeKey == themeKey &&
                    sBar != null && sVal != null &&
                    hBar != null && hVal != null &&
                    fBar != null && fVal != null
                ) {
                    if (sBar.value != targetSoundPct) sBar.value = targetSoundPct
                    sVal.text = if (targetSoundPct == 0) "关闭" else "${targetSoundPct}%"
                    if (hBar.value != targetHapticPct) hBar.value = targetHapticPct
                    hVal.text = if (targetHapticPct == 0) "关闭" else "${targetHapticPct}%"
                    if (fBar.value != targetFontPct) fBar.value = targetFontPct
                    fVal.text = fontFormatter(targetFontPct)
                    return
                }

                val (soundCard, soundBar, soundVal) = makeSliderCard(
                    title = "按键声音大小",
                    initialValue = targetSoundPct,
                    d = d,
                    defaultValue = 55,
                    onProgressChanged = { pct ->
                        onSoundVolumeChanged(pct / 100f)
                        val desiredOn = pct > 0
                        if (controller.currentPrefs().soundOn != desiredOn) {
                            controller.updateSoundOn(desiredOn)
                        }
                    },
                    onStopTracking = { pct ->
                        if (pct > 0) {
                            controller.playSoundSample()
                        }
                    },
                )
                body.addView(soundCard)

                val (hapticCard, hapticBar, hapticVal) = makeSliderCard(
                    title = "震动强度",
                    initialValue = targetHapticPct,
                    d = d,
                    defaultValue = 32,
                    onProgressChanged = { pct ->
                        onHapticStrengthChanged(pct / 100f)
                        val desiredOn = pct > 0
                        if (controller.currentPrefs().vibrateOn != desiredOn) {
                            controller.updateVibrateOn(desiredOn)
                        }
                    },
                    onStopTracking = { pct ->
                        onHapticStrengthChanged(pct / 100f)
                        if (pct > 0) {
                            controller.playHapticSample(KeyFeedbackKind.LETTER)
                        }
                    },
                )
                body.addView(hapticCard)

                val (fontCard, fontBar, fontVal) = makeSliderCard(
                    title = "键面字体大小",
                    initialValue = targetFontPct,
                    d = d,
                    minValue = 80,
                    maxValue = 130,
                    defaultValue = 100,
                    valueFormatter = fontFormatter,
                    onProgressChanged = { pct ->
                        controller.updateKeyFontScale(pct / 100f)
                    },
                    onStopTracking = { pct ->
                        val targetScale = pct / 100f
                        if (kotlin.math.abs(controller.currentPrefs().keyFontScale - targetScale) > 0.0005f) {
                            controller.updateKeyFontScale(targetScale)
                        }
                    },
                )
                body.addView(fontCard)

                activeSoundSlider = soundBar
                activeSoundValueView = soundVal
                activeHapticSlider = hapticBar
                activeHapticValueView = hapticVal
                activeFontSlider = fontBar
                activeFontValueView = fontVal
                lastSliderThemeKey = themeKey

                body.addView(PanelTheme.flatButton(
                    context = context,
                    label = "试听按键轻击手感",
                    textColor = PanelTheme.accent(tokens),
                    bgColor = PanelTheme.accentSoft(tokens),
                    radiusDp = 10f,
                    density = d,
                    textSizeSp = 12.5f,
                    padHDp = 12,
                    padVDp = 8,
                ) {
                    controller.playFeedbackSample()
                    controller.showToast("已触发按键反馈试听")
                }.apply {
                    layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, PanelTheme.dp(36, d)).apply {
                        topMargin = PanelTheme.dp(2, d)
                    }
                })
            }

            QuickMenuItemId.TOOLBAR -> {
                val toggleable = listOf(
                    "emoji" to "表情",
                    "cursor" to "光标编辑",
                    "clip" to "剪贴板",
                    "rewrite" to "帮写/改写",
                    "ask" to "问 AI",
                    "num" to "123 数字",
                    "sym" to "符号",
                )
                val grid = GridLayout(context).apply {
                    columnCount = 4
                    rowCount = 2
                    layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT)
                }
                val accentColor = PanelTheme.accent(tokens)
                val borderColor = PanelTheme.border(tokens)
                val subColor = PanelTheme.sub(tokens)
                val tileMargin = PanelTheme.dp(3, d)
                val tileHeight = PanelTheme.dp(70, d)

                toggleable.forEachIndexed { idx, (id, label) ->
                    val enabled = prefs.toolbarItemIds.contains(id)
                    val contentColor = if (enabled) accentColor else subColor
                    val contentAlpha = if (enabled) 1f else 0.75f

                    val tile = FrameLayout(context).apply {
                        isClickable = true
                        isFocusable = true
                        background = PanelTheme.pressableRoundedBg(
                            if (enabled) PanelTheme.accentSoft(tokens) else PanelTheme.surface(tokens),
                            10f,
                            d,
                            strokeColor = if (enabled) accentColor else borderColor,
                            strokeWidthDp = if (enabled) 1.3f else 0.7f,
                        )
                        setOnClickListener {
                            controller.toggleToolbarItem(id, !enabled)
                            render()
                        }
                    }

                    // Top-right selection badge
                    val badge = if (enabled) {
                        TextView(context).apply {
                            text = "✓"
                            textSize = 8.5f
                            typeface = Typeface.DEFAULT_BOLD
                            gravity = Gravity.CENTER
                            setTextColor(PanelTheme.onAccent(tokens))
                            background = android.graphics.drawable.GradientDrawable().apply {
                                shape = android.graphics.drawable.GradientDrawable.OVAL
                                setColor(accentColor)
                            }
                            layoutParams = FrameLayout.LayoutParams(
                                PanelTheme.dp(14, d),
                                PanelTheme.dp(14, d),
                                Gravity.TOP or Gravity.END,
                            ).apply {
                                topMargin = PanelTheme.dp(5, d)
                                marginEnd = PanelTheme.dp(5, d)
                            }
                        }
                    } else {
                        View(context).apply {
                            background = android.graphics.drawable.GradientDrawable().apply {
                                shape = android.graphics.drawable.GradientDrawable.OVAL
                                setColor(0x00000000)
                                setStroke(PanelTheme.dp(1, d).coerceAtLeast(1), borderColor)
                            }
                            layoutParams = FrameLayout.LayoutParams(
                                PanelTheme.dp(12, d),
                                PanelTheme.dp(12, d),
                                Gravity.TOP or Gravity.END,
                            ).apply {
                                topMargin = PanelTheme.dp(6, d)
                                marginEnd = PanelTheme.dp(6, d)
                            }
                        }
                    }
                    tile.addView(badge)

                    val centerCol = LinearLayout(context).apply {
                        orientation = VERTICAL
                        gravity = Gravity.CENTER
                        alpha = contentAlpha
                        setPadding(PanelTheme.dp(4, d), PanelTheme.dp(6, d), PanelTheme.dp(4, d), PanelTheme.dp(4, d))
                        layoutParams = FrameLayout.LayoutParams(
                            FrameLayout.LayoutParams.MATCH_PARENT,
                            FrameLayout.LayoutParams.MATCH_PARENT,
                        )
                    }
                    val iconDrawable = TopBarIconDrawable(id, contentColor, d).apply {
                        val sz = PanelTheme.dp(22, d)
                        setBounds(0, 0, sz, sz)
                    }
                    centerCol.addView(
                        ImageView(context).apply {
                            setImageDrawable(iconDrawable)
                            layoutParams = LinearLayout.LayoutParams(
                                PanelTheme.dp(22, d),
                                PanelTheme.dp(22, d),
                            )
                        },
                    )
                    centerCol.addView(
                        TextView(context).apply {
                            text = label
                            textSize = 11f
                            typeface = if (enabled) Typeface.DEFAULT_BOLD else Typeface.DEFAULT
                            gravity = Gravity.CENTER
                            maxLines = 1
                            ellipsize = TextUtils.TruncateAt.END
                            setTextColor(contentColor)
                            layoutParams = LinearLayout.LayoutParams(
                                LayoutParams.MATCH_PARENT,
                                LayoutParams.WRAP_CONTENT,
                            ).apply { topMargin = PanelTheme.dp(5, d) }
                        },
                    )
                    tile.addView(centerCol)

                    val lp = GridLayout.LayoutParams(
                        GridLayout.spec(idx / 4),
                        GridLayout.spec(idx % 4, 1f),
                    ).apply {
                        width = 0
                        height = tileHeight
                        setMargins(tileMargin, tileMargin, tileMargin, tileMargin)
                    }
                    grid.addView(tile, lp)
                }

                // 8th slot: balanced non-clickable hint card
                val hintTile = FrameLayout(context).apply {
                    background = PanelTheme.roundedBg(
                        PanelTheme.bg(tokens),
                        10f,
                        d,
                        strokeColor = borderColor,
                        strokeWidthDp = 0.6f,
                    )
                    isClickable = false
                    isFocusable = false
                }
                hintTile.addView(
                    TextView(context).apply {
                        text = "点击图标\n开关顶栏"
                        textSize = 10.5f
                        gravity = Gravity.CENTER
                        alpha = 0.75f
                        setTextColor(subColor)
                        layoutParams = FrameLayout.LayoutParams(
                            FrameLayout.LayoutParams.WRAP_CONTENT,
                            FrameLayout.LayoutParams.WRAP_CONTENT,
                            Gravity.CENTER,
                        )
                    },
                )
                grid.addView(
                    hintTile,
                    GridLayout.LayoutParams(
                        GridLayout.spec(1),
                        GridLayout.spec(3, 1f),
                    ).apply {
                        width = 0
                        height = tileHeight
                        setMargins(tileMargin, tileMargin, tileMargin, tileMargin)
                    },
                )
                body.addView(grid)
            }

            QuickMenuItemId.VOICE_CFG -> {
                addCard("原地松手默认口语顺句", makeSwitch(prefs.voiceDefaultPolishOn, d) {
                    controller.updateVoiceDefaultPolish(it)
                }, d)
                addCard(
                    "左滑直译语言",
                    makeSegmented(listOf("EN" to "EN", "KR" to "KR", "FR" to "FR"), prefs.voiceLeftLang, d) {
                        controller.updateVoiceLeftLang(it)
                    },
                    d,
                )
                addCard(
                    "右滑直译语言",
                    makeSegmented(listOf("JA" to "日", "EN" to "EN", "KR" to "KR"), prefs.voiceRightLang, d) {
                        controller.updateVoiceRightLang(it)
                    },
                    d,
                )
            }

            QuickMenuItemId.BYOK -> {
                val activeLabel = activeThinkLabelProvider()
                addCard(
                    "当前模型：$activeLabel",
                    PanelTheme.flatButton(
                        context = context,
                        label = "前往 AI 服务配置 ›",
                        textColor = PanelTheme.onAccent(tokens),
                        bgColor = PanelTheme.accent(tokens),
                        radiusDp = 10f,
                        density = d,
                        textSizeSp = 11.5f,
                        padHDp = 10,
                    ) { onOpenByokSettings() }.apply {
                        layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(30, d))
                    },
                    d,
                )
                val options = configuredByokProviders()
                if (options.isEmpty()) {
                    addCard(
                        "尚未配置推理服务商，点击上方按钮添加密钥",
                        View(context),
                        d,
                    )
                } else {
                    options.forEach { opt ->
                        addCard(
                            "${opt.name} · ${opt.modelId}",
                            PanelTheme.flatButton(
                                context = context,
                                label = if (opt.isActiveThink) "当前使用" else "切换",
                                textColor = if (opt.isActiveThink) PanelTheme.accent(tokens) else PanelTheme.text(tokens),
                                bgColor = if (opt.isActiveThink) PanelTheme.accentSoft(tokens) else PanelTheme.bg(tokens),
                                radiusDp = 8f,
                                density = d,
                                textSizeSp = 11.5f,
                                strokeColor = if (opt.isActiveThink) null else PanelTheme.border(tokens),
                                strokeWidthDp = 0.5f,
                                padHDp = 10,
                            ) {
                                onSelectThinkProvider(opt.id)
                                render()
                            }.apply {
                                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(28, d))
                            },
                            d,
                        )
                    }
                }
            }

            QuickMenuItemId.MODE -> {
                val extraStore = com.typeneo.di.TypeNeoAppGraph.get(context).extraPrefsStore
                addCard(
                    "键盘握持模式",
                    makeSegmented(
                        listOf(HandModePref.OFF to "全宽", HandModePref.LEFT to "左靠", HandModePref.RIGHT to "右靠"),
                        prefs.handMode,
                        d,
                    ) {
                        controller.updateHandMode(it)
                    },
                    d,
                )
                addCard(
                    "中文双拼布局",
                    makeSegmented(
                        listOf(LayoutPref.STANDARD_14 to "标准 14", LayoutPref.LOW_CONFLICT_14 to "低冲突 14"),
                        prefs.layout,
                        d,
                    ) {
                        controller.updateLayout(it)
                    },
                    d,
                )
                addCard(
                    "键面显示声母/韵母辅助",
                    makeSwitch(extraStore.showShuangpinHints.value, d) {
                        extraStore.setShowShuangpinHints(it)
                    },
                    d,
                )
            }

            else -> Unit
        }
    }

    private fun addCard(title: String, trailing: View, d: Float) {
        val card = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = PanelTheme.roundedBg(
                PanelTheme.surface(tokens),
                10f,
                d,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.6f,
            )
            setPadding(PanelTheme.dp(11, d), PanelTheme.dp(8, d), PanelTheme.dp(11, d), PanelTheme.dp(8, d))
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(6, d)
            }
        }
        card.addView(TextView(context).apply {
            text = title
            textSize = 12.5f
            setTextColor(PanelTheme.text(tokens))
            layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = PanelTheme.dp(8, d)
            }
        })
        card.addView(trailing)
        body.addView(card)
    }

    private fun makeSliderCard(
        title: String,
        initialValue: Int,
        d: Float,
        minValue: Int = 0,
        maxValue: Int = 100,
        defaultValue: Int? = null,
        valueFormatter: (Int) -> String = { if (it == 0) "关闭" else "${it}%" },
        onProgressChanged: (Int) -> Unit,
        onStopTracking: (Int) -> Unit = {},
    ): Triple<LinearLayout, CapsuleSliderView, TextView> {
        val safeMax = maxValue.coerceAtLeast(minValue + 1)
        val clampedInitial = initialValue.coerceIn(minValue, safeMax)
        val card = LinearLayout(context).apply {
            orientation = VERTICAL
            background = PanelTheme.roundedBg(
                PanelTheme.surface(tokens),
                12f,
                d,
                strokeColor = PanelTheme.border(tokens),
                strokeWidthDp = 0.6f,
            )
            setPadding(PanelTheme.dp(11, d), PanelTheme.dp(8, d), PanelTheme.dp(11, d), PanelTheme.dp(6, d))
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(6, d)
            }
        }
        val header = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(2, d)
            }
        }
        val valueView = TextView(context).apply {
            text = valueFormatter(clampedInitial)
            textSize = 12f
            fontFeatureSettings = "tnum"
            gravity = Gravity.END
            setTextColor(PanelTheme.accent(tokens))
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT)
        }
        header.addView(TextView(context).apply {
            text = title
            textSize = 12.5f
            setTextColor(PanelTheme.text(tokens))
            layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = PanelTheme.dp(8, d)
            }
        })
        header.addView(valueView)
        card.addView(header)

        val slider = CapsuleSliderView(
            context = context,
            minValue = minValue,
            maxValue = safeMax,
            initialValue = clampedInitial,
            activeColor = PanelTheme.accent(tokens),
            trackColor = PanelTheme.border(tokens),
            defaultValue = defaultValue,
            compact = true,
            onStartTracking = { isDraggingSlider = true },
            onValueChanged = { value ->
                valueView.text = valueFormatter(value)
                onProgressChanged(value)
            },
            onStopTracking = { value ->
                isDraggingSlider = false
                onStopTracking(value)
            },
        ).apply {
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT)
        }
        card.addView(slider)
        return Triple(card, slider, valueView)
    }

    private fun makeSwitch(checked: Boolean, d: Float, onToggle: (Boolean) -> Unit): View =
        JellySwitchView(
            context = context,
            initialChecked = checked,
            activeColor = PanelTheme.accent(tokens),
            inactiveColor = PanelTheme.border(tokens),
            compact = true,
            onCheckedChanged = { next -> onToggle(next) },
        ).apply {
            layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT)
        }

    private fun <T> makeSegmented(
        options: List<Pair<T, String>>,
        selected: T,
        d: Float,
        onSelect: (T) -> Unit,
    ): SpringSegmentedControl {
        val keys = options.mapIndexed { idx, (_, label) -> idx.toString() to label }
        val selectedIdx = options.indexOfFirst { it.first == selected }.coerceAtLeast(0)
        return SpringSegmentedControl(
            context = context,
            options = keys,
            initialSelectedKey = selectedIdx.toString(),
            trackBgColor = PanelTheme.bg(tokens),
            thumbBgColor = PanelTheme.surface(tokens),
            activeTextColor = PanelTheme.accent(tokens),
            inactiveTextColor = PanelTheme.sub(tokens),
            thumbStrokeColor = PanelTheme.border(tokens),
            compact = true,
            onSelected = { key ->
                val idx = key.toIntOrNull()
                if (idx != null && idx in options.indices) {
                    onSelect(options[idx].first)
                }
            },
        ).apply {
            val widthDp = if (options.size >= 3) 174 else 148
            layoutParams = LayoutParams(PanelTheme.dp(widthDp, d), LayoutParams.WRAP_CONTENT)
        }
    }
}
