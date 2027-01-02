package com.typeneo.settings

import android.content.Context
import android.content.SharedPreferences
import com.typeneo.ime.scene.AppSceneKind
import com.typeneo.ime.scene.AppSceneProfileResolver
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import org.json.JSONObject
import java.io.File

/**
 * Tracks recently used symbols persisted in `SharedPreferences` sorted by usage frequency
 * descending, breaking ties by most recent timestamp descending.
 */
class RecentSymbolStore(
    private val prefs: SharedPreferences? = null,
    private val maxCount: Int = 48,
    private val prefKey: String = KEY_RECENT_SYMBOLS,
) {
    private data class Entry(var count: Int, var lastUsedMs: Long)

    private val entries = LinkedHashMap<String, Entry>()

    init {
        loadFromPrefs()
    }

    @Synchronized
    fun recordUse(symbol: String, nowMs: Long = System.currentTimeMillis()) {
        if (symbol.isEmpty()) return
        val existing = entries[symbol]
        if (existing != null) {
            existing.count += 1
            existing.lastUsedMs = nowMs
        } else {
            entries[symbol] = Entry(count = 1, lastUsedMs = nowMs)
        }
        pruneLocked()
        persistLocked()
    }

    @Synchronized
    fun orderedSymbols(): List<String> =
        entries.entries
            .sortedWith(
                compareByDescending<Map.Entry<String, Entry>> { it.value.count }
                    .thenByDescending { it.value.lastUsedMs },
            )
            .map { it.key }

    private fun pruneLocked() {
        if (maxCount <= 0) {
            entries.clear()
            return
        }
        if (entries.size <= maxCount) return
        val keep = entries.entries
            .sortedWith(
                compareByDescending<Map.Entry<String, Entry>> { it.value.count }
                    .thenByDescending { it.value.lastUsedMs },
            )
            .take(maxCount)
            .associate { it.key to it.value }
        entries.clear()
        entries.putAll(keep)
    }

    private fun loadFromPrefs() {
        val raw = prefs?.getString(prefKey, null) ?: return
        runCatching {
            val obj = JSONObject(raw)
            val keys = obj.keys()
            while (keys.hasNext()) {
                val sym = keys.next()
                val item = obj.optJSONObject(sym) ?: continue
                val c = item.optInt("c", 0)
                val t = item.optLong("t", 0L)
                if (sym.isNotEmpty() && c > 0) {
                    entries[sym] = Entry(count = c, lastUsedMs = t)
                }
            }
            pruneLocked()
        }
    }

    private fun persistLocked() {
        val sp = prefs ?: return
        runCatching {
            val obj = JSONObject()
            for ((sym, entry) in entries) {
                obj.put(
                    sym,
                    JSONObject()
                        .put("c", entry.count)
                        .put("t", entry.lastUsedMs),
                )
            }
            sp.edit().putString(prefKey, obj.toString()).apply()
        }
    }

    companion object {
        const val KEY_RECENT_SYMBOLS = "recent_symbols_v1"
        const val KEY_RECENT_EMOJIS = "recent_emojis_v1"
    }
}

/**
 * Display placement for the composing pinyin strip.
 * - [FIXED_SLOT]: floats as a transparent overlay above TopBar via IME insets (flush with host editor, zero jump).
 * - [INLINE_TOPBAR]: collapses the floating zone and embeds composing pinyin inside the 42dp TopBar.
 */
enum class PinyinBarStyle(val label: String) {
    FIXED_SLOT("悬浮透明（贴合防跳动）"),
    INLINE_TOPBAR("内嵌进顶栏（省空间）"),
}

/**
 * Fuzzy pinyin configuration persisted identically to Rust `<data_dir>/fuzzy_pinyin.json`.
 * Defaults enable `in ↔ ing` per user preference.
 */
data class FuzzyPinyinConfig(
    val enabled: Boolean = true,
    val inIng: Boolean = true,
    val enEng: Boolean = false,
    val anAng: Boolean = false,
    val ianIang: Boolean = false,
    val uanUang: Boolean = false,
    val zZh: Boolean = false,
    val cCh: Boolean = false,
    val sSh: Boolean = false,
    val lN: Boolean = false,
    val fH: Boolean = false,
    val rL: Boolean = false,
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("enabled", enabled)
        put("in_ing", inIng)
        put("en_eng", enEng)
        put("an_ang", anAng)
        put("ian_iang", ianIang)
        put("uan_uang", uanUang)
        put("z_zh", zZh)
        put("c_ch", cCh)
        put("s_sh", sSh)
        put("l_n", lN)
        put("f_h", fH)
        put("r_l", rL)
    }

    companion object {
        const val FILE_NAME = "fuzzy_pinyin.json"

        fun fromJson(obj: JSONObject): FuzzyPinyinConfig = FuzzyPinyinConfig(
            enabled = obj.optBoolean("enabled", true),
            inIng = obj.optBoolean("in_ing", true),
            enEng = obj.optBoolean("en_eng", false),
            anAng = obj.optBoolean("an_ang", false),
            ianIang = obj.optBoolean("ian_iang", false),
            uanUang = obj.optBoolean("uan_uang", false),
            zZh = obj.optBoolean("z_zh", false),
            cCh = obj.optBoolean("c_ch", false),
            sSh = obj.optBoolean("s_sh", false),
            lN = obj.optBoolean("l_n", false),
            fH = obj.optBoolean("f_h", false),
            rL = obj.optBoolean("r_l", false),
        )
    }
}

/**
 * Local extended IME preferences kept outside frozen `contracts/ime_ui_ports.kt` `TypeNeoPrefs`.
 *
 * Syncs `fuzzy_pinyin.json` atomically into Rust `dataDir` so the decoder hot-reloads on next keystroke.
 */
class ExtraImePrefsStore(
    private val prefs: SharedPreferences? = null,
    private val fuzzyFile: File? = null,
) {
    private val _showShuangpinHints = MutableStateFlow(
        prefs?.getBoolean(KEY_SHOW_SP_HINTS, false) ?: false,
    )
    val showShuangpinHints: StateFlow<Boolean> = _showShuangpinHints.asStateFlow()

    private val _pinyinBarStyle = MutableStateFlow(
        runCatching {
            val raw = prefs?.getString(KEY_PINYIN_BAR_STYLE, null)
            if (raw != null) PinyinBarStyle.valueOf(raw) else PinyinBarStyle.FIXED_SLOT
        }.getOrDefault(PinyinBarStyle.FIXED_SLOT),
    )
    val pinyinBarStyle: StateFlow<PinyinBarStyle> = _pinyinBarStyle.asStateFlow()

    private val _fuzzyPinyin = MutableStateFlow(loadFuzzyConfig(fuzzyFile))
    val fuzzyPinyin: StateFlow<FuzzyPinyinConfig> = _fuzzyPinyin.asStateFlow()

    private val _soundVolume = MutableStateFlow(
        sanitizeUnit(prefs?.getFloat(KEY_SOUND_VOLUME, DEFAULT_SOUND_VOLUME) ?: DEFAULT_SOUND_VOLUME, DEFAULT_SOUND_VOLUME),
    )
    val soundVolume: StateFlow<Float> = _soundVolume.asStateFlow()

    private val _hapticStrength = MutableStateFlow(
        sanitizeUnit(prefs?.getFloat(KEY_HAPTIC_STRENGTH, DEFAULT_HAPTIC_STRENGTH) ?: DEFAULT_HAPTIC_STRENGTH, DEFAULT_HAPTIC_STRENGTH),
    )
    val hapticStrength: StateFlow<Float> = _hapticStrength.asStateFlow()

    private val _nextWordPredictionOn = MutableStateFlow(
        prefs?.getBoolean(KEY_NEXT_WORD_PREDICTION, true) ?: true,
    )
    val nextWordPredictionOn: StateFlow<Boolean> = _nextWordPredictionOn.asStateFlow()

    private val _dailyHotwordsEnabled = MutableStateFlow(
        prefs?.getBoolean(KEY_DAILY_HOTWORDS_ENABLED, false) ?: false,
    )
    val dailyHotwordsEnabled: StateFlow<Boolean> = _dailyHotwordsEnabled.asStateFlow()

    private val _dailyHotwordsLastUpdatedMs = MutableStateFlow(
        prefs?.getLong(KEY_DAILY_HOTWORDS_UPDATED_MS, 0L) ?: 0L,
    )
    val dailyHotwordsLastUpdatedMs: StateFlow<Long> = _dailyHotwordsLastUpdatedMs.asStateFlow()

    private val _dailyHotwordsWordCount = MutableStateFlow(
        prefs?.getInt(KEY_DAILY_HOTWORDS_COUNT, 0) ?: 0,
    )
    val dailyHotwordsWordCount: StateFlow<Int> = _dailyHotwordsWordCount.asStateFlow()

    private val _dailyHotwordsCustomUrl = MutableStateFlow(
        prefs?.getString(KEY_DAILY_HOTWORDS_URL, "") ?: "",
    )
    val dailyHotwordsCustomUrl: StateFlow<String> = _dailyHotwordsCustomUrl.asStateFlow()

    private val _offlineAsrMirrorBaseUrl = MutableStateFlow(
        prefs?.getString(KEY_OFFLINE_ASR_MIRROR_URL, "") ?: "",
    )

    private val _perAppSceneAutoOn = MutableStateFlow(
        prefs?.getBoolean(KEY_PER_APP_SCENE_AUTO_ON, true) ?: true,
    )
    val perAppSceneAutoOn: StateFlow<Boolean> = _perAppSceneAutoOn.asStateFlow()

    private val _perAppSceneOverrides = MutableStateFlow(
        loadSceneOverrides(prefs?.getString(KEY_PER_APP_SCENE_OVERRIDES, null)),
    )
    val perAppSceneOverrides: StateFlow<Map<String, AppSceneKind>> = _perAppSceneOverrides.asStateFlow()

    private val _recentHostPackages = MutableStateFlow(
        loadRecentPackages(prefs?.getString(KEY_RECENT_HOST_PACKAGES, null)),
    )
    val recentHostPackages: StateFlow<List<String>> = _recentHostPackages.asStateFlow()
    val offlineAsrMirrorBaseUrl: StateFlow<String> = _offlineAsrMirrorBaseUrl.asStateFlow()

    private val _whisperPickupOn = MutableStateFlow(
        prefs?.getBoolean(KEY_WHISPER_PICKUP_ON, false) ?: false,
    )
    val whisperPickupOn: StateFlow<Boolean> = _whisperPickupOn.asStateFlow()

    private val _allowMeetingWhileScreenOff = MutableStateFlow(
        prefs?.getBoolean(KEY_MEETING_ALLOW_SCREEN_OFF, false) ?: false,
    )
    val allowMeetingWhileScreenOff: StateFlow<Boolean> = _allowMeetingWhileScreenOff.asStateFlow()

    private val _otpAutoFillOn = MutableStateFlow(
        prefs?.getBoolean(KEY_OTP_AUTO_FILL_ON, true) ?: true,
    )
    val otpAutoFillOn: StateFlow<Boolean> = _otpAutoFillOn.asStateFlow()

    private val _otpSmsFallbackOn = MutableStateFlow(
        prefs?.getBoolean(KEY_OTP_SMS_FALLBACK_ON, false) ?: false,
    )
    val otpSmsFallbackOn: StateFlow<Boolean> = _otpSmsFallbackOn.asStateFlow()

    private val _skinId = MutableStateFlow(
        KeyboardSkinCatalog.byId(prefs?.getString(KEY_SKIN_ID, KeyboardSkinCatalog.ID_CLOUD_MIST)).id,
    )
    val skinId: StateFlow<String> = _skinId.asStateFlow()

    private val _lastLightSkinId = MutableStateFlow(
        KeyboardSkinCatalog.byId(prefs?.getString(KEY_LAST_LIGHT_SKIN_ID, KeyboardSkinCatalog.ID_CLOUD_MIST))
            .takeIf { !it.isDark }?.id ?: KeyboardSkinCatalog.ID_CLOUD_MIST,
    )
    val lastLightSkinId: StateFlow<String> = _lastLightSkinId.asStateFlow()

    private val _lastDarkSkinId = MutableStateFlow(
        KeyboardSkinCatalog.byId(prefs?.getString(KEY_LAST_DARK_SKIN_ID, KeyboardSkinCatalog.ID_OBSIDIAN_NIGHT))
            .takeIf { it.isDark }?.id ?: KeyboardSkinCatalog.ID_OBSIDIAN_NIGHT,
    )
    val lastDarkSkinId: StateFlow<String> = _lastDarkSkinId.asStateFlow()

    private val _customBgEnabled = MutableStateFlow(
        prefs?.getBoolean(KEY_CUSTOM_BG_ENABLED, false) ?: false,
    )
    val customBgEnabled: StateFlow<Boolean> = _customBgEnabled.asStateFlow()

    private val _customBgRevision = MutableStateFlow(
        prefs?.getLong(KEY_CUSTOM_BG_REVISION, 0L)?.coerceAtLeast(0L) ?: 0L,
    )
    val customBgRevision: StateFlow<Long> = _customBgRevision.asStateFlow()

    private val _customBgAvgLuma = MutableStateFlow(
        prefs?.getInt(KEY_CUSTOM_BG_AVG_LUMA, DEFAULT_CUSTOM_BG_LUMA)?.coerceIn(0, 255) ?: DEFAULT_CUSTOM_BG_LUMA,
    )
    val customBgAvgLuma: StateFlow<Int> = _customBgAvgLuma.asStateFlow()

    private val _keyOpacity = MutableStateFlow(
        sanitizeRange(
            prefs?.getFloat(KEY_KEY_OPACITY, KeyboardSkinCatalog.byId(_skinId.value).defaultKeyOpacity)
                ?: KeyboardSkinCatalog.byId(_skinId.value).defaultKeyOpacity,
            KeyboardSkinCatalog.MIN_KEY_OPACITY,
            KeyboardSkinCatalog.MAX_KEY_OPACITY,
            1.0f,
        ),
    )
    val keyOpacity: StateFlow<Float> = _keyOpacity.asStateFlow()

    private val _bgVeilOpacity = MutableStateFlow(
        sanitizeRange(
            prefs?.getFloat(KEY_BG_VEIL_OPACITY, DEFAULT_BG_VEIL_OPACITY) ?: DEFAULT_BG_VEIL_OPACITY,
            KeyboardSkinCatalog.MIN_BG_VEIL_OPACITY,
            KeyboardSkinCatalog.MAX_BG_VEIL_OPACITY,
            DEFAULT_BG_VEIL_OPACITY,
        ),
    )
    val bgVeilOpacity: StateFlow<Float> = _bgVeilOpacity.asStateFlow()

    private val _customBgTextPolarity = MutableStateFlow(
        prefs?.getString(KEY_CUSTOM_BG_TEXT_POLARITY, CustomBgTextPolarity.AUTO.name)
            ?.let { raw -> runCatching { CustomBgTextPolarity.valueOf(raw) }.getOrNull() }
            ?: CustomBgTextPolarity.AUTO,
    )
    val customBgTextPolarity: StateFlow<CustomBgTextPolarity> = _customBgTextPolarity.asStateFlow()

    private val _customFloatIconEnabled = MutableStateFlow(
        prefs?.getBoolean(KEY_CUSTOM_FLOAT_ICON_ENABLED, false) ?: false,
    )
    val customFloatIconEnabled: StateFlow<Boolean> = _customFloatIconEnabled.asStateFlow()

    private val _customFloatIconRevision = MutableStateFlow(
        prefs?.getLong(KEY_CUSTOM_FLOAT_ICON_REVISION, 0L)?.coerceAtLeast(0L) ?: 0L,
    )
    val customFloatIconRevision: StateFlow<Long> = _customFloatIconRevision.asStateFlow()

    val recentSymbolStore: RecentSymbolStore = RecentSymbolStore(prefs)
    val recentEmojiStore: RecentSymbolStore = RecentSymbolStore(
        prefs = prefs,
        maxCount = 36,
        prefKey = RecentSymbolStore.KEY_RECENT_EMOJIS,
    )

    init {
        // Ensure default fuzzy_pinyin.json exists on disk for Rust core on first run.
        fuzzyFile?.let { file ->
            if (!file.isFile) {
                persistFuzzyConfig(file, _fuzzyPinyin.value)
            }
        }
    }

    fun setShowShuangpinHints(enabled: Boolean) {
        _showShuangpinHints.value = enabled
        prefs?.edit()?.putBoolean(KEY_SHOW_SP_HINTS, enabled)?.apply()
    }

    fun setPinyinBarStyle(style: PinyinBarStyle) {
        _pinyinBarStyle.value = style
        prefs?.edit()?.putString(KEY_PINYIN_BAR_STYLE, style.name)?.apply()
    }

    fun setSoundVolume(value: Float) {
        val clamped = sanitizeUnit(value, DEFAULT_SOUND_VOLUME)
        _soundVolume.value = clamped
        prefs?.edit()?.putFloat(KEY_SOUND_VOLUME, clamped)?.apply()
    }

    fun setHapticStrength(value: Float) {
        val clamped = sanitizeUnit(value, DEFAULT_HAPTIC_STRENGTH)
        _hapticStrength.value = clamped
        prefs?.edit()?.putFloat(KEY_HAPTIC_STRENGTH, clamped)?.apply()
    }

    fun setNextWordPredictionOn(enabled: Boolean) {
        _nextWordPredictionOn.value = enabled
        prefs?.edit()?.putBoolean(KEY_NEXT_WORD_PREDICTION, enabled)?.apply()
    }

    fun setDailyHotwordsEnabled(enabled: Boolean) {
        _dailyHotwordsEnabled.value = enabled
        prefs?.edit()?.putBoolean(KEY_DAILY_HOTWORDS_ENABLED, enabled)?.apply()
    }

    fun recordDailyHotwordsSync(tsMs: Long, wordCount: Int) {
        val safeTs = tsMs.coerceAtLeast(0L)
        val safeCount = wordCount.coerceAtLeast(0)
        _dailyHotwordsLastUpdatedMs.value = safeTs
        _dailyHotwordsWordCount.value = safeCount
        prefs?.edit()
            ?.putLong(KEY_DAILY_HOTWORDS_UPDATED_MS, safeTs)
            ?.putInt(KEY_DAILY_HOTWORDS_COUNT, safeCount)
            ?.apply()
    }

    fun setDailyHotwordsCustomUrl(url: String) {
        val cleaned = url.trim()
        _dailyHotwordsCustomUrl.value = cleaned
        prefs?.edit()?.putString(KEY_DAILY_HOTWORDS_URL, cleaned)?.apply()
    }

    fun setOfflineAsrMirrorBaseUrl(url: String) {
        val cleaned = url.trim().trimEnd('/')
        _offlineAsrMirrorBaseUrl.value = cleaned
        prefs?.edit()?.putString(KEY_OFFLINE_ASR_MIRROR_URL, cleaned)?.apply()
    }

    fun setWhisperPickupOn(enabled: Boolean) {
        _whisperPickupOn.value = enabled
        prefs?.edit()?.putBoolean(KEY_WHISPER_PICKUP_ON, enabled)?.apply()
    }

    fun setAllowMeetingWhileScreenOff(enabled: Boolean) {
        _allowMeetingWhileScreenOff.value = enabled
        prefs?.edit()?.putBoolean(KEY_MEETING_ALLOW_SCREEN_OFF, enabled)?.apply()
    }

    fun setOtpAutoFillOn(enabled: Boolean) {
        _otpAutoFillOn.value = enabled
        prefs?.edit()?.putBoolean(KEY_OTP_AUTO_FILL_ON, enabled)?.apply()
    }

    fun setOtpSmsFallbackOn(enabled: Boolean) {
        _otpSmsFallbackOn.value = enabled
        prefs?.edit()?.putBoolean(KEY_OTP_SMS_FALLBACK_ON, enabled)?.apply()
    }

    fun currentSkinState(): KeyboardSkinState = KeyboardSkinState(
        skinId = _skinId.value,
        customBgEnabled = _customBgEnabled.value,
        customBgRevision = _customBgRevision.value,
        customBgAvgLuma = _customBgAvgLuma.value,
        keyOpacity = _keyOpacity.value,
        bgVeilOpacity = _bgVeilOpacity.value,
        customBgTextPolarity = _customBgTextPolarity.value,
        customFloatIconEnabled = _customFloatIconEnabled.value,
        customFloatIconRevision = _customFloatIconRevision.value,
    )

    fun setSkinId(id: String, applyDefaultKeyOpacity: Boolean = true): KeyboardSkinSpec {
        val spec = KeyboardSkinCatalog.byId(id)
        _skinId.value = spec.id
        val editor = prefs?.edit()?.putString(KEY_SKIN_ID, spec.id)
        if (spec.isDark) {
            _lastDarkSkinId.value = spec.id
            editor?.putString(KEY_LAST_DARK_SKIN_ID, spec.id)
        } else {
            _lastLightSkinId.value = spec.id
            editor?.putString(KEY_LAST_LIGHT_SKIN_ID, spec.id)
        }
        if (applyDefaultKeyOpacity) {
            val nextOpacity = spec.defaultKeyOpacity.coerceIn(
                KeyboardSkinCatalog.MIN_KEY_OPACITY,
                KeyboardSkinCatalog.MAX_KEY_OPACITY,
            )
            _keyOpacity.value = nextOpacity
            editor?.putFloat(KEY_KEY_OPACITY, nextOpacity)
        }
        editor?.apply()
        return spec
    }

    fun syncSkinForDarkMode(darkMode: Boolean): KeyboardSkinSpec {
        val nextId = KeyboardSkinCatalog.resolveCompanionSkinForDarkToggle(
            currentSkinId = _skinId.value,
            targetDark = darkMode,
            lastLightSkinId = _lastLightSkinId.value,
            lastDarkSkinId = _lastDarkSkinId.value,
        )
        return if (nextId != _skinId.value) {
            setSkinId(nextId, applyDefaultKeyOpacity = true)
        } else {
            KeyboardSkinCatalog.byId(_skinId.value)
        }
    }

    fun setCustomBgEnabled(enabled: Boolean) {
        _customBgEnabled.value = enabled
        prefs?.edit()?.putBoolean(KEY_CUSTOM_BG_ENABLED, enabled)?.apply()
    }

    fun recordCustomBgImported(avgLuma: Int, defaultKeyOpacityIfFull: Float = 0.68f) {
        val safeLuma = avgLuma.coerceIn(0, 255)
        val nextRev = _customBgRevision.value + 1L
        _customBgAvgLuma.value = safeLuma
        _customBgRevision.value = nextRev
        _customBgEnabled.value = true
        val editor = prefs?.edit()
            ?.putInt(KEY_CUSTOM_BG_AVG_LUMA, safeLuma)
            ?.putLong(KEY_CUSTOM_BG_REVISION, nextRev)
            ?.putBoolean(KEY_CUSTOM_BG_ENABLED, true)
        if (_keyOpacity.value >= 0.99f) {
            val nextOp = defaultKeyOpacityIfFull.coerceIn(
                KeyboardSkinCatalog.MIN_KEY_OPACITY,
                KeyboardSkinCatalog.MAX_KEY_OPACITY,
            )
            _keyOpacity.value = nextOp
            editor?.putFloat(KEY_KEY_OPACITY, nextOp)
        }
        editor?.apply()
    }

    fun clearCustomBg() {
        val nextRev = _customBgRevision.value + 1L
        _customBgEnabled.value = false
        _customBgRevision.value = nextRev
        val defaultOp = KeyboardSkinCatalog.byId(_skinId.value).defaultKeyOpacity
        _keyOpacity.value = defaultOp
        prefs?.edit()
            ?.putBoolean(KEY_CUSTOM_BG_ENABLED, false)
            ?.putLong(KEY_CUSTOM_BG_REVISION, nextRev)
            ?.putFloat(KEY_KEY_OPACITY, defaultOp)
            ?.apply()
    }

    fun setKeyOpacity(opacity: Float) {
        val clamped = sanitizeRange(
            opacity,
            KeyboardSkinCatalog.MIN_KEY_OPACITY,
            KeyboardSkinCatalog.MAX_KEY_OPACITY,
            1.0f,
        )
        _keyOpacity.value = clamped
        prefs?.edit()?.putFloat(KEY_KEY_OPACITY, clamped)?.apply()
    }

    fun setBgVeilOpacity(opacity: Float) {
        val clamped = sanitizeRange(
            opacity,
            KeyboardSkinCatalog.MIN_BG_VEIL_OPACITY,
            KeyboardSkinCatalog.MAX_BG_VEIL_OPACITY,
            DEFAULT_BG_VEIL_OPACITY,
        )
        _bgVeilOpacity.value = clamped
        prefs?.edit()?.putFloat(KEY_BG_VEIL_OPACITY, clamped)?.apply()
    }

    fun setCustomBgTextPolarity(polarity: CustomBgTextPolarity) {
        _customBgTextPolarity.value = polarity
        prefs?.edit()?.putString(KEY_CUSTOM_BG_TEXT_POLARITY, polarity.name)?.apply()
    }

    fun recordCustomFloatIconImported() {
        val nextRev = _customFloatIconRevision.value + 1L
        _customFloatIconRevision.value = nextRev
        _customFloatIconEnabled.value = true
        prefs?.edit()
            ?.putLong(KEY_CUSTOM_FLOAT_ICON_REVISION, nextRev)
            ?.putBoolean(KEY_CUSTOM_FLOAT_ICON_ENABLED, true)
            ?.apply()
    }

    fun clearCustomFloatIcon() {
        val nextRev = _customFloatIconRevision.value + 1L
        _customFloatIconRevision.value = nextRev
        _customFloatIconEnabled.value = false
        prefs?.edit()
            ?.putLong(KEY_CUSTOM_FLOAT_ICON_REVISION, nextRev)
            ?.putBoolean(KEY_CUSTOM_FLOAT_ICON_ENABLED, false)
            ?.apply()
    }

    fun setPerAppSceneAutoOn(enabled: Boolean) {
        _perAppSceneAutoOn.value = enabled
        prefs?.edit()?.putBoolean(KEY_PER_APP_SCENE_AUTO_ON, enabled)?.apply()
    }

    fun setSceneOverride(packageName: String, kind: AppSceneKind?) {
        val pkg = packageName.trim()
        if (pkg.isEmpty()) return
        val next = _perAppSceneOverrides.value.toMutableMap()
        if (kind == null) {
            next.remove(pkg)
        } else {
            next[pkg] = kind
        }
        _perAppSceneOverrides.value = next
        prefs?.edit()?.putString(KEY_PER_APP_SCENE_OVERRIDES, encodeSceneOverrides(next))?.apply()
    }

    fun clearSceneOverridesForKind(kind: AppSceneKind): Int {
        val current = _perAppSceneOverrides.value
        val next = current.filterValues { it != kind }
        val removed = current.size - next.size
        if (removed > 0) {
            _perAppSceneOverrides.value = next
            prefs?.edit()?.putString(KEY_PER_APP_SCENE_OVERRIDES, encodeSceneOverrides(next))?.apply()
        }
        return removed
    }

    fun recordRecentHostPackage(packageName: String?) {
        val current = _recentHostPackages.value
        val next = AppSceneProfileResolver.recordRecentPackage(current, packageName)
        if (next == current) return
        _recentHostPackages.value = next
        val arr = org.json.JSONArray()
        for (p in next) arr.put(p)
        prefs?.edit()?.putString(KEY_RECENT_HOST_PACKAGES, arr.toString())?.apply()
    }

    fun exportSceneOverridesJson(): String = encodeSceneOverrides(_perAppSceneOverrides.value)

    fun mergeSceneOverridesJson(json: String): Int {
        val incoming = loadSceneOverrides(json)
        if (incoming.isEmpty()) return 0
        val next = _perAppSceneOverrides.value.toMutableMap()
        var changed = 0
        for ((pkg, kind) in incoming) {
            if (next[pkg] != kind) {
                next[pkg] = kind
                changed++
            }
        }
        if (changed > 0) {
            _perAppSceneOverrides.value = next
            prefs?.edit()?.putString(KEY_PER_APP_SCENE_OVERRIDES, encodeSceneOverrides(next))?.apply()
        }
        return changed
    }

    fun updateFuzzyPinyin(transform: (FuzzyPinyinConfig) -> FuzzyPinyinConfig): FuzzyPinyinConfig {
        val next = transform(_fuzzyPinyin.value)
        _fuzzyPinyin.value = next
        fuzzyFile?.let { persistFuzzyConfig(it, next) }
        return next
    }

    companion object {
        const val PREFS_NAME = "typeneo_extra_prefs"
        private const val KEY_SHOW_SP_HINTS = "show_shuangpin_hints"
        private const val KEY_PINYIN_BAR_STYLE = "pinyin_bar_style"
        const val KEY_SOUND_VOLUME = "sound_volume"
        const val KEY_HAPTIC_STRENGTH = "haptic_strength"
        const val KEY_NEXT_WORD_PREDICTION = "next_word_prediction_on"
        const val KEY_DAILY_HOTWORDS_ENABLED = "daily_hotwords_enabled"
        const val KEY_DAILY_HOTWORDS_UPDATED_MS = "daily_hotwords_updated_ms"
        const val KEY_DAILY_HOTWORDS_COUNT = "daily_hotwords_count"
        const val KEY_DAILY_HOTWORDS_URL = "daily_hotwords_url"
        const val KEY_OFFLINE_ASR_MIRROR_URL = "offline_asr_mirror_base_url"
        const val KEY_WHISPER_PICKUP_ON = "whisper_pickup_on"
        const val KEY_MEETING_ALLOW_SCREEN_OFF = "extra_meeting_allow_screen_off"
        const val KEY_PER_APP_SCENE_AUTO_ON = "per_app_scene_auto_on"
        const val KEY_PER_APP_SCENE_OVERRIDES = "per_app_scene_overrides_json"
        const val KEY_RECENT_HOST_PACKAGES = "recent_host_packages_json"
        const val KEY_OTP_AUTO_FILL_ON = "otp_auto_fill_on"
        const val KEY_OTP_SMS_FALLBACK_ON = "otp_sms_fallback_on"
        const val KEY_SKIN_ID = "keyboard_skin_id"
        const val KEY_LAST_LIGHT_SKIN_ID = "keyboard_last_light_skin_id"
        const val KEY_LAST_DARK_SKIN_ID = "keyboard_last_dark_skin_id"
        const val KEY_CUSTOM_BG_ENABLED = "keyboard_custom_bg_enabled"
        const val KEY_CUSTOM_BG_REVISION = "keyboard_custom_bg_revision"
        const val KEY_CUSTOM_BG_AVG_LUMA = "keyboard_custom_bg_avg_luma"
        const val KEY_KEY_OPACITY = "keyboard_key_opacity"
        const val KEY_BG_VEIL_OPACITY = "keyboard_bg_veil_opacity"
        const val KEY_CUSTOM_BG_TEXT_POLARITY = "keyboard_custom_bg_text_polarity"
        const val KEY_CUSTOM_FLOAT_ICON_ENABLED = "custom_float_icon_enabled"
        const val KEY_CUSTOM_FLOAT_ICON_REVISION = "custom_float_icon_revision"
        const val DEFAULT_CUSTOM_BG_LUMA = 200
        const val DEFAULT_BG_VEIL_OPACITY = 0.24f
        const val DEFAULT_SOUND_VOLUME = 0.55f

        private fun encodeSceneOverrides(map: Map<String, AppSceneKind>): String {
            val obj = JSONObject()
            for ((pkg, kind) in map) obj.put(pkg, kind.name)
            return obj.toString()
        }

        private fun loadSceneOverrides(raw: String?): Map<String, AppSceneKind> {
            if (raw.isNullOrBlank()) return emptyMap()
            return runCatching {
                val obj = JSONObject(raw)
                val out = LinkedHashMap<String, AppSceneKind>()
                val keys = obj.keys()
                while (keys.hasNext()) {
                    val pkg = keys.next().trim()
                    val name = obj.optString(pkg)
                    val kind = runCatching { AppSceneKind.valueOf(name) }.getOrNull()
                    if (pkg.isNotEmpty() && kind != null) out[pkg] = kind
                }
                out
            }.getOrDefault(emptyMap())
        }

        private fun loadRecentPackages(raw: String?): List<String> {
            if (raw.isNullOrBlank()) return emptyList()
            return runCatching {
                val arr = org.json.JSONArray(raw)
                buildList {
                    for (i in 0 until arr.length()) {
                        val p = arr.optString(i).trim()
                        if (p.isNotEmpty()) add(p)
                    }
                }.take(AppSceneProfileResolver.MAX_RECENT_HOST_PACKAGES)
            }.getOrDefault(emptyList())
        }
        const val DEFAULT_HAPTIC_STRENGTH = 0.32f

        private fun sanitizeRange(value: Float, min: Float, max: Float, fallback: Float): Float =
            if (value.isFinite()) value.coerceIn(min, max) else fallback

        private fun sanitizeUnit(value: Float, fallback: Float): Float =
            if (value.isNaN()) fallback else value.coerceIn(0.0f, 1.0f)

        fun fromContext(context: Context, dataDir: File): ExtraImePrefsStore {
            val sp = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            return ExtraImePrefsStore(
                prefs = sp,
                fuzzyFile = File(dataDir, FuzzyPinyinConfig.FILE_NAME),
            )
        }

        private fun loadFuzzyConfig(file: File?): FuzzyPinyinConfig {
            if (file == null || !file.isFile) return FuzzyPinyinConfig()
            return runCatching {
                FuzzyPinyinConfig.fromJson(JSONObject(file.readText(Charsets.UTF_8)))
            }.getOrElse { FuzzyPinyinConfig() }
        }

        private fun persistFuzzyConfig(file: File, cfg: FuzzyPinyinConfig) {
            runCatching {
                file.parentFile?.mkdirs()
                val tmp = File(file.parentFile, "${file.name}.tmp")
                tmp.writeText(cfg.toJson().toString(2), Charsets.UTF_8)
                if (file.exists()) file.delete()
                tmp.renameTo(file)
            }
        }
    }
}
