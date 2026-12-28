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
import android.media.AudioAttributes
import android.media.AudioManager
import android.media.SoundPool
import android.os.Build
import android.os.VibrationAttributes
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.Log
import com.typeneo.ime.R
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.GridLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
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
import kotlin.math.pow
import kotlin.math.roundToInt

enum class QuickMenuItemId(val label: String) {
    DARK("夜间模式"),
    SIZE("键盘调节"),
    SOUND("音效与振动"),
    FONT("字体大小"),
    TOOLBAR("定制工具栏"),
    SWITCH_IME("切换输入法"),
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
    fun onOpenByokSettings() {}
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
                QuickMenuItemId.DARK -> prefs.darkMode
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

    fun showToast(message: String) {
        subPanelHost.showToast(message)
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
        setBackgroundColor(PanelTheme.bg(tokens))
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
                background = if (item.isActive) {
                    PanelTheme.roundedBg(PanelTheme.accentSoft(tokens), 10f, d)
                } else {
                    null
                }
                setPadding(PanelTheme.dp(2, d), PanelTheme.dp(4, d), PanelTheme.dp(2, d), PanelTheme.dp(4, d))
                setOnClickListener {
                    controller.onTileClick(item.id)
                    if (item.id == QuickMenuItemId.DARK || item.id == QuickMenuItemId.CAPSULE) {
                        tokens = tokens.copy(isDark = controller.currentPrefs().darkMode)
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
    private val tokens: ThemeTokens,
    private val systemClipboardProvider: (() -> String?)? = null,
    private val currentInputTextProvider: (() -> String?)? = null,
) : LinearLayout(context) {

    private val listContainer = LinearLayout(context).apply { orientation = VERTICAL }

    init {
        val d = resources.displayMetrics.density
        orientation = VERTICAL
        setBackgroundColor(PanelTheme.bg(tokens))
        val pad = PanelTheme.dp(8, d)
        setPadding(pad, PanelTheme.dp(6, d), pad, PanelTheme.dp(6, d))

        val addRow = LinearLayout(context).apply {
            orientation = HORIZONTAL
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = PanelTheme.dp(6, d)
            }
        }
        addRow.addView(PanelTheme.flatButton(
            context = context,
            label = "+ 从剪贴板添加",
            textColor = PanelTheme.accent(tokens),
            bgColor = PanelTheme.accentSoft(tokens),
            radiusDp = 8f,
            density = d,
            textSizeSp = 11.5f,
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
            layoutParams = LayoutParams(0, PanelTheme.dp(32, d), 1f).apply {
                marginEnd = PanelTheme.dp(6, d)
            }
        })
        addRow.addView(PanelTheme.flatButton(
            context = context,
            label = "+ 从当前输入添加",
            textColor = PanelTheme.text(tokens),
            bgColor = PanelTheme.surface(tokens),
            radiusDp = 8f,
            density = d,
            textSizeSp = 11.5f,
            strokeColor = PanelTheme.border(tokens),
            strokeWidthDp = 0.75f,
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
            layoutParams = LayoutParams(0, PanelTheme.dp(32, d), 1f)
        })
        addView(addRow)

        val scroll = ScrollView(context).apply {
            isVerticalScrollBarEnabled = false
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f)
            addView(listContainer)
        }
        addView(scroll)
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
                background = PanelTheme.roundedBg(
                    PanelTheme.surface(tokens),
                    10f,
                    d,
                    strokeColor = PanelTheme.border(tokens),
                    strokeWidthDp = 0.6f,
                )
                setPadding(PanelTheme.dp(10, d), PanelTheme.dp(8, d), PanelTheme.dp(10, d), PanelTheme.dp(8, d))
                layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, LayoutParams.WRAP_CONTENT).apply {
                    bottomMargin = PanelTheme.dp(6, d)
                }
                setOnClickListener { controller.commitPhrase(phrase) }
            }
            card.addView(TextView(context).apply {
                text = phrase
                textSize = 12.5f
                maxLines = 2
                setTextColor(PanelTheme.text(tokens))
                layoutParams = LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f).apply {
                    marginEnd = PanelTheme.dp(6, d)
                }
            })
            card.addView(PanelTheme.flatButton(
                context = context,
                label = "删",
                textColor = PanelTheme.sub(tokens),
                bgColor = PanelTheme.bg(tokens),
                radiusDp = 6f,
                density = d,
                textSizeSp = 11f,
                padHDp = 8,
            ) {
                controller.deletePhrase(phrase)
                render()
            }.apply {
                layoutParams = LayoutParams(PanelTheme.dp(40, d), PanelTheme.dp(26, d))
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
) : LinearLayout(context) {

    private val body = LinearLayout(context).apply { orientation = VERTICAL }
    private var phrasesView: QuickPhrasesSubPanelView? = null
    private var isDraggingSlider = false
    private var activeSoundSlider: SeekBar? = null
    private var activeSoundValueView: TextView? = null
    private var activeHapticSlider: SeekBar? = null
    private var activeHapticValueView: TextView? = null
    private var lastSliderTokens: ThemeTokens? = null

    override fun onDetachedFromWindow() {
        isDraggingSlider = false
        super.onDetachedFromWindow()
    }

    init {
        val d = resources.displayMetrics.density
        orientation = VERTICAL
        setBackgroundColor(PanelTheme.bg(tokens))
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

    fun render() {
        phrasesView?.let {
            it.render()
            return
        }
        if (isDraggingSlider) return
        val d = resources.displayMetrics.density
        val prefs = controller.currentPrefs()
        if (itemId != QuickMenuItemId.SOUND ||
            lastSliderTokens != tokens ||
            activeSoundSlider == null ||
            activeHapticSlider == null
        ) {
            body.removeAllViews()
            activeSoundSlider = null
            activeSoundValueView = null
            activeHapticSlider = null
            activeHapticValueView = null
            lastSliderTokens = null
        }

        when (itemId) {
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
                        render()
                    },
                    d,
                )
                addCard(
                    "键盘透明度",
                    makeSegmented(
                        listOf(0.82f to "82%", 0.92f to "92%", 1.0f to "100%"),
                        listOf(0.82f, 0.92f, 1.0f).minByOrNull { kotlin.math.abs(it - prefs.opacity) } ?: 1.0f,
                        d,
                    ) {
                        controller.updateOpacity(it)
                        render()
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
                        render()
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

                val sBar = activeSoundSlider
                val sVal = activeSoundValueView
                val hBar = activeHapticSlider
                val hVal = activeHapticValueView
                if (lastSliderTokens == tokens && sBar != null && sVal != null && hBar != null && hVal != null) {
                    if (sBar.progress != targetSoundPct) sBar.progress = targetSoundPct
                    sVal.text = if (targetSoundPct == 0) "关闭" else "${targetSoundPct}%"
                    if (hBar.progress != targetHapticPct) hBar.progress = targetHapticPct
                    hVal.text = if (targetHapticPct == 0) "关闭" else "${targetHapticPct}%"
                    return
                }

                val (soundCard, soundBar, soundVal) = makeSliderCard(
                    title = "按键声音大小",
                    initialPercent = targetSoundPct,
                    d = d,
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
                    initialPercent = targetHapticPct,
                    d = d,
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

                activeSoundSlider = soundBar
                activeSoundValueView = soundVal
                activeHapticSlider = hapticBar
                activeHapticValueView = hapticVal
                lastSliderTokens = tokens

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

            QuickMenuItemId.FONT -> {
                val options = listOf(0.88f to "小", 1.0f to "标准", 1.12f to "大", 1.22f to "特大")
                val nearest = options.minByOrNull { kotlin.math.abs(it.first - prefs.keyFontScale) }?.first ?: 1.0f
                addCard(
                    "键面字号",
                    makeSegmented(options, nearest, d) {
                        controller.updateKeyFontScale(it)
                        render()
                    },
                    d,
                )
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
                toggleable.forEach { (id, label) ->
                    val enabled = prefs.toolbarItemIds.contains(id)
                    addCard(label, makeSwitch(enabled, d) {
                        controller.toggleToolbarItem(id, it)
                        render()
                    }, d)
                }
            }

            QuickMenuItemId.VOICE_CFG -> {
                addCard("原地松手默认口语顺句", makeSwitch(prefs.voiceDefaultPolishOn, d) {
                    controller.updateVoiceDefaultPolish(it)
                    render()
                }, d)
                addCard(
                    "左滑直译语言",
                    makeSegmented(listOf("EN" to "EN", "KR" to "KR", "FR" to "FR"), prefs.voiceLeftLang, d) {
                        controller.updateVoiceLeftLang(it)
                        render()
                    },
                    d,
                )
                addCard(
                    "右滑直译语言",
                    makeSegmented(listOf("JA" to "日", "EN" to "EN", "KR" to "KR"), prefs.voiceRightLang, d) {
                        controller.updateVoiceRightLang(it)
                        render()
                    },
                    d,
                )
            }

            QuickMenuItemId.BYOK -> {
                val activeLabel = activeThinkLabelProvider()
                addCard(
                    "推理生效：$activeLabel",
                    PanelTheme.flatButton(
                        context = context,
                        label = "配置 Key & ASR ›",
                        textColor = 0xFFFFFFFF.toInt(),
                        bgColor = PanelTheme.accent(tokens),
                        radiusDp = 8f,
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
                        "暂无已配置供应商，点击上方按钮添加 API Key",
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
                        render()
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
                        render()
                    },
                    d,
                )
                addCard(
                    "键面显示声母/韵母辅助",
                    makeSwitch(extraStore.showShuangpinHints.value, d) {
                        extraStore.setShowShuangpinHints(it)
                        render()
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
        initialPercent: Int,
        d: Float,
        onProgressChanged: (Int) -> Unit,
        onStopTracking: (Int) -> Unit,
    ): Triple<LinearLayout, SeekBar, TextView> {
        val clampedInitial = initialPercent.coerceIn(0, 100)
        val card = LinearLayout(context).apply {
            orientation = VERTICAL
            background = PanelTheme.roundedBg(
                PanelTheme.surface(tokens),
                10f,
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
            text = if (clampedInitial == 0) "关闭" else "${clampedInitial}%"
            textSize = 12f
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

        val accentTint = ColorStateList.valueOf(PanelTheme.accent(tokens))
        val trackTint = ColorStateList.valueOf(PanelTheme.border(tokens))
        val seekBar = SeekBar(context).apply {
            max = 100
            progress = clampedInitial
            progressTintList = accentTint
            thumbTintList = accentTint
            progressBackgroundTintList = trackTint
            setPadding(PanelTheme.dp(6, d), PanelTheme.dp(2, d), PanelTheme.dp(6, d), PanelTheme.dp(2, d))
            layoutParams = LayoutParams(LayoutParams.MATCH_PARENT, PanelTheme.dp(28, d))
            setOnSeekBarChangeListener(
                object : SeekBar.OnSeekBarChangeListener {
                    override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                        val pct = progress.coerceIn(0, 100)
                        valueView.text = if (pct == 0) "关闭" else "${pct}%"
                        if (fromUser) {
                            onProgressChanged(pct)
                        }
                    }

                    override fun onStartTrackingTouch(seekBar: SeekBar?) {
                        isDraggingSlider = true
                    }

                    override fun onStopTrackingTouch(seekBar: SeekBar?) {
                        isDraggingSlider = false
                        val pct = (seekBar?.progress ?: 0).coerceIn(0, 100)
                        onStopTracking(pct)
                    }
                },
            )
        }
        card.addView(seekBar)
        return Triple(card, seekBar, valueView)
    }

    private fun makeSwitch(checked: Boolean, d: Float, onToggle: (Boolean) -> Unit): Button =
        PanelTheme.flatButton(
            context = context,
            label = if (checked) "开" else "关",
            textColor = if (checked) 0xFFFFFFFF.toInt() else PanelTheme.sub(tokens),
            bgColor = if (checked) PanelTheme.accent(tokens) else PanelTheme.bg(tokens),
            radiusDp = 999f,
            density = d,
            textSizeSp = 11.5f,
            strokeColor = if (checked) null else PanelTheme.border(tokens),
            strokeWidthDp = 0.75f,
            padHDp = 12,
        ) {
            onToggle(!checked)
        }.apply {
            layoutParams = LayoutParams(PanelTheme.dp(46, d), PanelTheme.dp(26, d))
        }

    private fun <T> makeSegmented(
        options: List<Pair<T, String>>,
        selected: T,
        d: Float,
        onSelect: (T) -> Unit,
    ): LinearLayout = LinearLayout(context).apply {
        orientation = HORIZONTAL
        background = PanelTheme.roundedBg(PanelTheme.bg(tokens), 8f, d)
        setPadding(PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(2, d), PanelTheme.dp(2, d))
        options.forEach { (value, label) ->
            val active = value == selected
            addView(PanelTheme.flatButton(
                context = context,
                label = label,
                textColor = if (active) PanelTheme.accent(tokens) else PanelTheme.sub(tokens),
                bgColor = if (active) PanelTheme.surface(tokens) else 0x00000000,
                radiusDp = 6f,
                density = d,
                textSizeSp = 11.5f,
                padHDp = 8,
            ) { onSelect(value) }.apply {
                layoutParams = LayoutParams(LayoutParams.WRAP_CONTENT, PanelTheme.dp(26, d))
            })
        }
    }
}
