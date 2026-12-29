package com.typeneo.settings

import android.content.Context
import android.content.SharedPreferences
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
        val raw = prefs?.getString(KEY_RECENT_SYMBOLS, null) ?: return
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
            sp.edit().putString(KEY_RECENT_SYMBOLS, obj.toString()).apply()
        }
    }

    companion object {
        const val KEY_RECENT_SYMBOLS = "recent_symbols_v1"
    }
}

/**
 * Display placement for the composing pinyin strip.
 * - [FIXED_SLOT]: reserves a constant 28dp slot at the top edge so the IME never jumps height.
 * - [INLINE_TOPBAR]: collapses the top slot permanently and embeds composing pinyin inside the 42dp TopBar.
 */
enum class PinyinBarStyle(val label: String) {
    FIXED_SLOT("固定留白（防跳动）"),
    INLINE_TOPBAR("内嵌进顶栏（省空间）"),
}

/**
 * Selectable on-device P3.5 ctx=24 FP16 neural reranker profile.
 * - [FULL_6X384]: default winning bundle (`eval_v4` +14.58 pp, P95 ~14.5 ms).
 * - [FAST_4X384]: optional lightweight bundle (`eval_v4` +10.42 pp, P95 ~6.6 ms).
 */
enum class RerankModelProfile(
    val id: String,
    val label: String,
    val shortLabel: String,
    val subtitle: String,
) {
    FULL_6X384(
        id = "full_6x384",
        label = "精准版 6×384（推荐）",
        shortLabel = "精准版 6×384 · 24字 FP16",
        subtitle = "24字长上下文精度 +14.58% · P95 ~14.5ms",
    ),
    FAST_4X384(
        id = "fast_4x384",
        label = "轻量版 4×384（极速）",
        shortLabel = "轻量版 4×384 · 24字 FP16",
        subtitle = "更低延迟与内存 · P95 ~6.6ms",
    );

    companion object {
        fun fromStored(raw: String?): RerankModelProfile =
            entries.firstOrNull { it.id == raw || it.name == raw } ?: FULL_6X384
    }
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
    val offlineAsrMirrorBaseUrl: StateFlow<String> = _offlineAsrMirrorBaseUrl.asStateFlow()

    private val _whisperPickupOn = MutableStateFlow(
        prefs?.getBoolean(KEY_WHISPER_PICKUP_ON, false) ?: false,
    )
    val whisperPickupOn: StateFlow<Boolean> = _whisperPickupOn.asStateFlow()

    private val _rerankModelProfile = MutableStateFlow(
        RerankModelProfile.fromStored(prefs?.getString(KEY_RERANK_MODEL_PROFILE, null)),
    )
    val rerankModelProfile: StateFlow<RerankModelProfile> = _rerankModelProfile.asStateFlow()

    val recentSymbolStore: RecentSymbolStore = RecentSymbolStore(prefs)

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

    fun setRerankModelProfile(profile: RerankModelProfile) {
        _rerankModelProfile.value = profile
        prefs?.edit()?.putString(KEY_RERANK_MODEL_PROFILE, profile.id)?.apply()
    }

    fun updateFuzzyPinyin(transform: (FuzzyPinyinConfig) -> FuzzyPinyinConfig): FuzzyPinyinConfig {
        val next = transform(_fuzzyPinyin.value)
        _fuzzyPinyin.value = next
        fuzzyFile?.let { persistFuzzyConfig(it, next) }
        return next
    }

    companion object {
        private const val PREFS_NAME = "typeneo_extra_prefs"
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
        const val KEY_RERANK_MODEL_PROFILE = "extra_rerank_model_profile"
        const val DEFAULT_SOUND_VOLUME = 0.55f
        const val DEFAULT_HAPTIC_STRENGTH = 0.32f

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
