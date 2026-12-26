package com.typeneo.di

import android.content.Context
import android.content.SharedPreferences
import com.typeneo.contracts.HandModePref
import com.typeneo.contracts.KeyboardHeightTier
import com.typeneo.contracts.LayoutPref
import com.typeneo.contracts.PrefStorePort
import com.typeneo.contracts.SylRailPolicy
import com.typeneo.contracts.TypeNeoPrefs
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.updateAndGet
import org.json.JSONArray
import org.json.JSONObject

class InMemoryPrefStore(
    initial: TypeNeoPrefs = TypeNeoPrefs(),
) : PrefStorePort {
    private val state = MutableStateFlow(initial)
    override val prefs: StateFlow<TypeNeoPrefs> = state.asStateFlow()

    override fun update(transform: (TypeNeoPrefs) -> TypeNeoPrefs): TypeNeoPrefs {
        return state.updateAndGet { current ->
            val next = transform(current)
            next.copy(prefRev = current.prefRev + 1L)
        }
    }
}

/**
 * JVM-testable persistence backing for [PersistentPrefStore].
 */
interface PrefPersistenceBacking {
    fun readJson(): String?
    fun writeJson(json: String)
}

/**
 * Android [SharedPreferences] backing using asynchronous atomic `apply()`.
 */
class SharedPreferencesBacking(
    private val sharedPrefs: SharedPreferences,
    private val key: String = DEFAULT_KEY,
) : PrefPersistenceBacking {
    override fun readJson(): String? = sharedPrefs.getString(key, null)

    override fun writeJson(json: String) {
        sharedPrefs.edit().putString(key, json).apply()
    }

    companion object {
        const val PREFS_FILE_NAME: String = "typeneo_prefs_v1"
        const val DEFAULT_KEY: String = "prefs_json"
    }
}

/**
 * Full-fidelity JSON codec covering all 27 fields of [TypeNeoPrefs] with safe fallback defaults.
 */
object TypeNeoPrefsCodec {
    fun encode(prefs: TypeNeoPrefs): String {
        val toolbar = JSONArray()
        prefs.toolbarItemIds.forEach { toolbar.put(it) }
        return JSONObject()
            .put("prefRev", prefs.prefRev)
            .put("darkMode", prefs.darkMode)
            .put("heightTier", prefs.heightTier.name)
            .put("opacity", prefs.opacity.toDouble())
            .put("keyFontScale", prefs.keyFontScale.toDouble())
            .put("handMode", prefs.handMode.name)
            .put("soundOn", prefs.soundOn)
            .put("vibrateOn", prefs.vibrateOn)
            .put("layout", prefs.layout.name)
            .put("sylRailPolicy", prefs.sylRailPolicy.name)
            .put("suffixSuggestOn", prefs.suffixSuggestOn)
            .put("autoCapsOn", prefs.autoCapsOn)
            .put("touchCalibOn", prefs.touchCalibOn)
            .put("enWhitelistOn", prefs.enWhitelistOn)
            .put("neuralRerankOn", prefs.neuralRerankOn)
            .put("learningWriteOn", prefs.learningWriteOn)
            .put("personalRankingOn", prefs.personalRankingOn)
            .put("hotwordToOfflineAsrOn", prefs.hotwordToOfflineAsrOn)
            .put("hotwordToCloudAsrOn", prefs.hotwordToCloudAsrOn)
            .put("autoFallbackOn", prefs.autoFallbackOn)
            .put("optionalEmailRedactionOn", prefs.optionalEmailRedactionOn)
            .put("voiceDefaultPolishOn", prefs.voiceDefaultPolishOn)
            .put("voiceLeftLang", prefs.voiceLeftLang)
            .put("voiceRightLang", prefs.voiceRightLang)
            .put("workerEnabled", prefs.workerEnabled)
            .put("floatCapsuleOn", prefs.floatCapsuleOn)
            .put("toolbarItemIds", toolbar)
            .toString()
    }

    fun decode(json: String, fallback: TypeNeoPrefs = TypeNeoPrefs()): TypeNeoPrefs {
        val obj = JSONObject(json)
        val toolbarArr = obj.optJSONArray("toolbarItemIds")
        val toolbarIds = if (toolbarArr != null && toolbarArr.length() > 0) {
            buildList(toolbarArr.length()) {
                for (i in 0 until toolbarArr.length()) {
                    val item = toolbarArr.optString(i, "")
                    if (item.isNotBlank()) add(item)
                }
            }.ifEmpty { fallback.toolbarItemIds }
        } else {
            fallback.toolbarItemIds
        }

        return TypeNeoPrefs(
            prefRev = obj.optLong("prefRev", fallback.prefRev).coerceAtLeast(1L),
            darkMode = obj.optBoolean("darkMode", fallback.darkMode),
            heightTier = enumOrDefault(obj.optString("heightTier", ""), fallback.heightTier),
            opacity = obj.optDouble("opacity", fallback.opacity.toDouble()).toFloat().coerceIn(0.6f, 1.0f),
            keyFontScale = obj.optDouble("keyFontScale", fallback.keyFontScale.toDouble()).toFloat().coerceIn(0.8f, 1.35f),
            handMode = enumOrDefault(obj.optString("handMode", ""), fallback.handMode),
            soundOn = obj.optBoolean("soundOn", fallback.soundOn),
            vibrateOn = obj.optBoolean("vibrateOn", fallback.vibrateOn),
            layout = enumOrDefault(obj.optString("layout", ""), fallback.layout),
            sylRailPolicy = enumOrDefault(obj.optString("sylRailPolicy", ""), fallback.sylRailPolicy),
            suffixSuggestOn = obj.optBoolean("suffixSuggestOn", fallback.suffixSuggestOn),
            autoCapsOn = obj.optBoolean("autoCapsOn", fallback.autoCapsOn),
            touchCalibOn = obj.optBoolean("touchCalibOn", fallback.touchCalibOn),
            enWhitelistOn = obj.optBoolean("enWhitelistOn", fallback.enWhitelistOn),
            neuralRerankOn = obj.optBoolean("neuralRerankOn", fallback.neuralRerankOn),
            learningWriteOn = obj.optBoolean("learningWriteOn", fallback.learningWriteOn),
            personalRankingOn = obj.optBoolean("personalRankingOn", fallback.personalRankingOn),
            hotwordToOfflineAsrOn = obj.optBoolean("hotwordToOfflineAsrOn", fallback.hotwordToOfflineAsrOn),
            hotwordToCloudAsrOn = obj.optBoolean("hotwordToCloudAsrOn", fallback.hotwordToCloudAsrOn),
            autoFallbackOn = obj.optBoolean("autoFallbackOn", fallback.autoFallbackOn),
            optionalEmailRedactionOn = obj.optBoolean("optionalEmailRedactionOn", fallback.optionalEmailRedactionOn),
            voiceDefaultPolishOn = obj.optBoolean("voiceDefaultPolishOn", fallback.voiceDefaultPolishOn),
            voiceLeftLang = obj.optString("voiceLeftLang", fallback.voiceLeftLang).ifBlank { fallback.voiceLeftLang },
            voiceRightLang = obj.optString("voiceRightLang", fallback.voiceRightLang).ifBlank { fallback.voiceRightLang },
            workerEnabled = obj.optBoolean("workerEnabled", fallback.workerEnabled),
            floatCapsuleOn = obj.optBoolean("floatCapsuleOn", fallback.floatCapsuleOn),
            toolbarItemIds = toolbarIds,
        )
    }

    private inline fun <reified E : Enum<E>> enumOrDefault(name: String, defaultValue: E): E {
        if (name.isBlank()) return defaultValue
        return enumValues<E>().firstOrNull { it.name == name } ?: defaultValue
    }
}

/**
 * Contract C-6 [PrefStorePort] backed by [PrefPersistenceBacking] with monotonic `prefRev`
 * and crash-safe corrupt-JSON fallback.
 */
class PersistentPrefStore(
    private val backing: PrefPersistenceBacking,
    defaultPrefs: TypeNeoPrefs = TypeNeoPrefs(),
) : PrefStorePort {

    private val lock = Any()
    private val state = MutableStateFlow(loadInitial(defaultPrefs))
    override val prefs: StateFlow<TypeNeoPrefs> = state.asStateFlow()

    override fun update(transform: (TypeNeoPrefs) -> TypeNeoPrefs): TypeNeoPrefs = synchronized(lock) {
        val current = state.value
        val next = transform(current).copy(prefRev = current.prefRev + 1L)
        state.value = next
        backing.writeJson(TypeNeoPrefsCodec.encode(next))
        next
    }

    private fun loadInitial(defaultPrefs: TypeNeoPrefs): TypeNeoPrefs {
        val raw = backing.readJson() ?: return defaultPrefs
        return runCatching { TypeNeoPrefsCodec.decode(raw, defaultPrefs) }.getOrDefault(defaultPrefs)
    }
}

/**
 * Convenience factory creating a [PersistentPrefStore] backed by Android private [SharedPreferences].
 */
@Suppress("FunctionName")
fun SharedPreferencesPrefStore(context: Context): PersistentPrefStore {
    val appCtx = context.applicationContext ?: context
    val sp = appCtx.getSharedPreferences(SharedPreferencesBacking.PREFS_FILE_NAME, Context.MODE_PRIVATE)
    val isDebuggable = (appCtx.applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0
    val defaultPrefs = if (isDebuggable) TypeNeoPrefs(neuralRerankOn = true) else TypeNeoPrefs()
    return PersistentPrefStore(SharedPreferencesBacking(sp), defaultPrefs = defaultPrefs)
}
