package com.typeneo.settings

import com.typeneo.contracts.PrefStorePort
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.di.TypeNeoPrefsCodec
import com.typeneo.dict.CustomEnWhitelistStore
import com.typeneo.ime.scene.AppSceneKind
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.Base64

data class PortableExtraPrefs(
    val showShuangpinHints: Boolean,
    val pinyinBarStyle: PinyinBarStyle,
    val fuzzyPinyin: FuzzyPinyinConfig,
    val soundVolume: Float,
    val hapticStrength: Float,
    val nextWordPredictionOn: Boolean,
    val dailyHotwordsEnabled: Boolean,
    val dailyHotwordsCustomUrl: String,
    val offlineAsrMirrorBaseUrl: String,
    val perAppSceneAutoOn: Boolean,
    val perAppSceneOverrides: Map<String, AppSceneKind>,
    val whisperPickupOn: Boolean,
    val allowMeetingWhileScreenOff: Boolean,
    val otpAutoFillOn: Boolean,
    val otpSmsFallbackOn: Boolean,
    val skinId: String,
    val lastLightSkinId: String,
    val lastDarkSkinId: String,
    val customBgEnabled: Boolean,
    val customBgAvgLuma: Int,
    val keyOpacity: Float,
    val bgVeilOpacity: Float,
    val customBgTextPolarity: CustomBgTextPolarity,
    val customFloatIconEnabled: Boolean,
)

/**
 * Non-secret portable snapshot of personalized settings (`.tnprefs`).
 *
 * Strictly excludes:
 * - API keys, BYOK providers, routing overrides, and credentials (use `.tnaicfg`).
 * - Device-local touch calibration (`touchCalibOn` and calibration matrices).
 * - Personal dictionaries / shards / learning data (use `.tnbak`).
 * - Ephemeral device counters (`dailyHotwordsLastUpdatedMs`, `dailyHotwordsWordCount`,
 *   `recentHostPackages`, `recentSymbols`, `prefRev`).
 */
data class SettingsPortabilityBundle(
    val schemaVersion: Int,
    val exportedAtEpochMs: Long,
    val appVersion: String,
    val corePrefsJson: String,
    val extraPrefs: PortableExtraPrefs,
    val customBgJpegB64: String? = null,
    val customFloatIconPngB64: String? = null,
    val rewriteStyles: List<RewriteStyleItem> = emptyList(),
    val customEnWords: List<String> = emptyList(),
    val updateMirrorPrefix: String? = null,
)

data class SettingsImportPreview(
    val exportedAtEpochMs: Long,
    val appVersion: String,
    val skinLabel: String,
    val hasCustomBg: Boolean,
    val hasCustomFloatIcon: Boolean,
    val sceneOverrideCount: Int,
    val rewriteStyleCount: Int,
    val customEnWordCount: Int,
    val hasUpdateMirror: Boolean,
    val toolbarCount: Int,
)

data class DecryptedSettingsBundle(
    val bundle: SettingsPortabilityBundle,
    val preview: SettingsImportPreview,
)

data class SettingsImportSummary(
    val skinApplied: String,
    val customBgRestored: Boolean,
    val customFloatIconRestored: Boolean,
    val sceneOverridesApplied: Int,
    val rewriteStylesApplied: Int,
    val customEnWordsAdded: Int,
    val updateMirrorApplied: Boolean,
)

object SettingsPortability {

    const val MAGIC_HEADER = "TNPREFS1\n"
    const val SCHEMA_VERSION = 1
    const val MAX_FILE_SIZE_BYTES = 8 * 1024 * 1024
    const val MAX_EMBEDDED_IMAGE_BYTES = 2 * 1024 * 1024
    const val EXPORTS_CACHE_SUBDIR = "exports"
    const val DEFAULT_FILE_NAME = "typeneo_settings.tnprefs"

    fun exportBundle(
        prefStore: PrefStorePort,
        extraPrefsStore: ExtraImePrefsStore,
        rewriteStyleStore: RewriteStyleStorePort? = null,
        customEnWhitelistStore: CustomEnWhitelistStore? = null,
        updateMirrorPrefix: String? = null,
        customBgFile: File? = null,
        customFloatIconFile: File? = null,
        appVersion: String,
        exportedAtEpochMs: Long = System.currentTimeMillis(),
    ): SettingsPortabilityBundle {
        val corePrefsObj = JSONObject(TypeNeoPrefsCodec.encode(prefStore.prefs.value)).apply {
            remove("prefRev")
            remove("touchCalibOn")
        }
        val extra = PortableExtraPrefs(
            showShuangpinHints = extraPrefsStore.showShuangpinHints.value,
            pinyinBarStyle = extraPrefsStore.pinyinBarStyle.value,
            fuzzyPinyin = extraPrefsStore.fuzzyPinyin.value,
            soundVolume = extraPrefsStore.soundVolume.value,
            hapticStrength = extraPrefsStore.hapticStrength.value,
            nextWordPredictionOn = extraPrefsStore.nextWordPredictionOn.value,
            dailyHotwordsEnabled = extraPrefsStore.dailyHotwordsEnabled.value,
            dailyHotwordsCustomUrl = extraPrefsStore.dailyHotwordsCustomUrl.value,
            offlineAsrMirrorBaseUrl = extraPrefsStore.offlineAsrMirrorBaseUrl.value,
            perAppSceneAutoOn = extraPrefsStore.perAppSceneAutoOn.value,
            perAppSceneOverrides = extraPrefsStore.perAppSceneOverrides.value,
            whisperPickupOn = extraPrefsStore.whisperPickupOn.value,
            allowMeetingWhileScreenOff = extraPrefsStore.allowMeetingWhileScreenOff.value,
            otpAutoFillOn = extraPrefsStore.otpAutoFillOn.value,
            otpSmsFallbackOn = extraPrefsStore.otpSmsFallbackOn.value,
            skinId = extraPrefsStore.skinId.value,
            lastLightSkinId = extraPrefsStore.lastLightSkinId.value,
            lastDarkSkinId = extraPrefsStore.lastDarkSkinId.value,
            customBgEnabled = extraPrefsStore.customBgEnabled.value,
            customBgAvgLuma = extraPrefsStore.customBgAvgLuma.value,
            keyOpacity = extraPrefsStore.keyOpacity.value,
            bgVeilOpacity = extraPrefsStore.bgVeilOpacity.value,
            customBgTextPolarity = extraPrefsStore.customBgTextPolarity.value,
            customFloatIconEnabled = extraPrefsStore.customFloatIconEnabled.value,
        )
        val encoder = Base64.getEncoder()
        val bgB64 = if (extra.customBgEnabled && customBgFile != null && customBgFile.isFile &&
            customBgFile.length() in 1L..MAX_EMBEDDED_IMAGE_BYTES.toLong()
        ) {
            runCatching { encoder.encodeToString(customBgFile.readBytes()) }.getOrNull()
        } else {
            null
        }
        val iconB64 = if (extra.customFloatIconEnabled && customFloatIconFile != null && customFloatIconFile.isFile &&
            customFloatIconFile.length() in 1L..MAX_EMBEDDED_IMAGE_BYTES.toLong()
        ) {
            runCatching { encoder.encodeToString(customFloatIconFile.readBytes()) }.getOrNull()
        } else {
            null
        }
        return SettingsPortabilityBundle(
            schemaVersion = SCHEMA_VERSION,
            exportedAtEpochMs = exportedAtEpochMs,
            appVersion = appVersion,
            corePrefsJson = corePrefsObj.toString(),
            extraPrefs = extra,
            customBgJpegB64 = bgB64,
            customFloatIconPngB64 = iconB64,
            rewriteStyles = rewriteStyleStore?.listAll().orEmpty(),
            customEnWords = customEnWhitelistStore?.words?.value.orEmpty(),
            updateMirrorPrefix = updateMirrorPrefix?.trim()?.takeIf { it.isNotEmpty() },
        )
    }

    fun encode(bundle: SettingsPortabilityBundle): Result<ByteArray> = runCatching {
        val coreObj = JSONObject(bundle.corePrefsJson).apply {
            remove("prefRev")
            remove("touchCalibOn")
        }
        val overridesObj = JSONObject()
        for ((pkg, kind) in bundle.extraPrefs.perAppSceneOverrides) {
            overridesObj.put(pkg, kind.name)
        }
        val ex = bundle.extraPrefs
        val extraObj = JSONObject()
            .put("showShuangpinHints", ex.showShuangpinHints)
            .put("pinyinBarStyle", ex.pinyinBarStyle.name)
            .put("fuzzyPinyin", ex.fuzzyPinyin.toJson())
            .put("soundVolume", ex.soundVolume.toDouble())
            .put("hapticStrength", ex.hapticStrength.toDouble())
            .put("nextWordPredictionOn", ex.nextWordPredictionOn)
            .put("dailyHotwordsEnabled", ex.dailyHotwordsEnabled)
            .put("dailyHotwordsCustomUrl", ex.dailyHotwordsCustomUrl)
            .put("offlineAsrMirrorBaseUrl", ex.offlineAsrMirrorBaseUrl)
            .put("perAppSceneAutoOn", ex.perAppSceneAutoOn)
            .put("perAppSceneOverrides", overridesObj)
            .put("whisperPickupOn", ex.whisperPickupOn)
            .put("allowMeetingWhileScreenOff", ex.allowMeetingWhileScreenOff)
            .put("otpAutoFillOn", ex.otpAutoFillOn)
            .put("otpSmsFallbackOn", ex.otpSmsFallbackOn)
            .put("skinId", ex.skinId)
            .put("lastLightSkinId", ex.lastLightSkinId)
            .put("lastDarkSkinId", ex.lastDarkSkinId)
            .put("customBgEnabled", ex.customBgEnabled)
            .put("customBgAvgLuma", ex.customBgAvgLuma)
            .put("keyOpacity", ex.keyOpacity.toDouble())
            .put("bgVeilOpacity", ex.bgVeilOpacity.toDouble())
            .put("customBgTextPolarity", ex.customBgTextPolarity.name)
            .put("customFloatIconEnabled", ex.customFloatIconEnabled)

        val stylesArr = JSONArray()
        for (s in bundle.rewriteStyles) {
            stylesArr.put(
                JSONObject()
                    .put("id", s.id)
                    .put("label", s.label)
                    .put("promptInstruction", s.promptInstruction)
                    .put("enabled", s.enabled)
                    .put("isBuiltin", s.isBuiltin),
            )
        }
        val enArr = JSONArray()
        bundle.customEnWords.forEach { enArr.put(it) }

        val root = JSONObject()
            .put("schemaVersion", bundle.schemaVersion)
            .put("exportedAtEpochMs", bundle.exportedAtEpochMs)
            .put("appVersion", bundle.appVersion)
            .put("corePrefs", coreObj)
            .put("extraPrefs", extraObj)
            .put("rewriteStyles", stylesArr)
            .put("customEnWords", enArr)

        if (!bundle.customBgJpegB64.isNullOrEmpty()) {
            root.put("customBgJpegB64", bundle.customBgJpegB64)
        }
        if (!bundle.customFloatIconPngB64.isNullOrEmpty()) {
            root.put("customFloatIconPngB64", bundle.customFloatIconPngB64)
        }
        if (!bundle.updateMirrorPrefix.isNullOrBlank()) {
            root.put("updateMirrorPrefix", bundle.updateMirrorPrefix.trim())
        }

        val bytes = (MAGIC_HEADER + root.toString()).toByteArray(Charsets.UTF_8)
        require(bytes.size <= MAX_FILE_SIZE_BYTES) {
            "配置文件超过 ${MAX_FILE_SIZE_BYTES / (1024 * 1024)} MB 上限"
        }
        bytes
    }

    fun decodeAndPreview(bytes: ByteArray): Result<DecryptedSettingsBundle> = runCatching {
        require(bytes.isNotEmpty() && bytes.size <= MAX_FILE_SIZE_BYTES) {
            "文件体积无效：请确保选择的是 .tnprefs 配置文件（不超过 8MB）"
        }
        val text = String(bytes, Charsets.UTF_8)
        require(text.startsWith(MAGIC_HEADER)) {
            "文件格式无效：不是有效的 .tnprefs 个性化配置文件"
        }
        val root = JSONObject(text.substring(MAGIC_HEADER.length))
        val schemaVersion = root.optInt("schemaVersion", -1)
        require(schemaVersion == SCHEMA_VERSION) {
            "不支持的配置版本：$schemaVersion"
        }
        val coreObj = root.optJSONObject("corePrefs") ?: error("缺少核心偏好字段 corePrefs")
        coreObj.remove("prefRev")
        coreObj.remove("touchCalibOn")
        val extraObj = root.optJSONObject("extraPrefs") ?: error("缺少扩展偏好字段 extraPrefs")

        val overrides = LinkedHashMap<String, AppSceneKind>()
        extraObj.optJSONObject("perAppSceneOverrides")?.let { ov ->
            val keys = ov.keys()
            while (keys.hasNext()) {
                val pkg = keys.next().trim()
                val kind = runCatching { AppSceneKind.valueOf(ov.optString(pkg)) }.getOrNull()
                if (pkg.isNotEmpty() && kind != null) {
                    overrides[pkg] = kind
                }
            }
        }
        val skinId = KeyboardSkinCatalog.byId(extraObj.optString("skinId", KeyboardSkinCatalog.ID_CLOUD_MIST)).id
        val lastLight = KeyboardSkinCatalog.byId(extraObj.optString("lastLightSkinId", KeyboardSkinCatalog.ID_CLOUD_MIST))
            .takeIf { !it.isDark }?.id ?: KeyboardSkinCatalog.ID_CLOUD_MIST
        val lastDark = KeyboardSkinCatalog.byId(extraObj.optString("lastDarkSkinId", KeyboardSkinCatalog.ID_OBSIDIAN_NIGHT))
            .takeIf { it.isDark }?.id ?: KeyboardSkinCatalog.ID_OBSIDIAN_NIGHT
        val pinyinBar = runCatching {
            PinyinBarStyle.valueOf(extraObj.optString("pinyinBarStyle", PinyinBarStyle.FIXED_SLOT.name))
        }.getOrDefault(PinyinBarStyle.FIXED_SLOT)
        val polarity = runCatching {
            CustomBgTextPolarity.valueOf(extraObj.optString("customBgTextPolarity", CustomBgTextPolarity.AUTO.name))
        }.getOrDefault(CustomBgTextPolarity.AUTO)
        val fuzzy = extraObj.optJSONObject("fuzzyPinyin")?.let { FuzzyPinyinConfig.fromJson(it) } ?: FuzzyPinyinConfig()

        val extra = PortableExtraPrefs(
            showShuangpinHints = extraObj.optBoolean("showShuangpinHints", false),
            pinyinBarStyle = pinyinBar,
            fuzzyPinyin = fuzzy,
            soundVolume = extraObj.optDouble("soundVolume", ExtraImePrefsStore.DEFAULT_SOUND_VOLUME.toDouble()).toFloat(),
            hapticStrength = extraObj.optDouble("hapticStrength", ExtraImePrefsStore.DEFAULT_HAPTIC_STRENGTH.toDouble()).toFloat(),
            nextWordPredictionOn = extraObj.optBoolean("nextWordPredictionOn", true),
            dailyHotwordsEnabled = extraObj.optBoolean("dailyHotwordsEnabled", false),
            dailyHotwordsCustomUrl = extraObj.optString("dailyHotwordsCustomUrl", ""),
            offlineAsrMirrorBaseUrl = extraObj.optString("offlineAsrMirrorBaseUrl", ""),
            perAppSceneAutoOn = extraObj.optBoolean("perAppSceneAutoOn", true),
            perAppSceneOverrides = overrides,
            whisperPickupOn = extraObj.optBoolean("whisperPickupOn", false),
            allowMeetingWhileScreenOff = extraObj.optBoolean("allowMeetingWhileScreenOff", false),
            otpAutoFillOn = extraObj.optBoolean("otpAutoFillOn", true),
            otpSmsFallbackOn = extraObj.optBoolean("otpSmsFallbackOn", false),
            skinId = skinId,
            lastLightSkinId = lastLight,
            lastDarkSkinId = lastDark,
            customBgEnabled = extraObj.optBoolean("customBgEnabled", false),
            customBgAvgLuma = extraObj.optInt("customBgAvgLuma", ExtraImePrefsStore.DEFAULT_CUSTOM_BG_LUMA).coerceIn(0, 255),
            keyOpacity = extraObj.optDouble("keyOpacity", KeyboardSkinCatalog.byId(skinId).defaultKeyOpacity.toDouble())
                .toFloat().coerceIn(KeyboardSkinCatalog.MIN_KEY_OPACITY, KeyboardSkinCatalog.MAX_KEY_OPACITY),
            bgVeilOpacity = extraObj.optDouble("bgVeilOpacity", ExtraImePrefsStore.DEFAULT_BG_VEIL_OPACITY.toDouble())
                .toFloat().coerceIn(KeyboardSkinCatalog.MIN_BG_VEIL_OPACITY, KeyboardSkinCatalog.MAX_BG_VEIL_OPACITY),
            customBgTextPolarity = polarity,
            customFloatIconEnabled = extraObj.optBoolean("customFloatIconEnabled", false),
        )

        val styles = buildList {
            val arr = root.optJSONArray("rewriteStyles") ?: JSONArray()
            for (i in 0 until arr.length()) {
                val o = arr.optJSONObject(i) ?: continue
                val id = o.optString("id").trim()
                val label = o.optString("label").trim()
                val prompt = o.optString("promptInstruction").trim()
                if (id.isNotEmpty() && label.isNotEmpty() && prompt.isNotEmpty()) {
                    add(
                        RewriteStyleItem(
                            id = id,
                            label = label,
                            promptInstruction = prompt,
                            enabled = o.optBoolean("enabled", true),
                            isBuiltin = o.optBoolean("isBuiltin", false),
                        ),
                    )
                }
            }
        }
        val enWords = buildList {
            val arr = root.optJSONArray("customEnWords") ?: JSONArray()
            for (i in 0 until arr.length()) {
                val w = arr.optString(i).trim()
                if (w.isNotEmpty()) add(w)
            }
        }

        val bgB64 = root.optString("customBgJpegB64", "").takeIf { it.isNotEmpty() }
        val iconB64 = root.optString("customFloatIconPngB64", "").takeIf { it.isNotEmpty() }
        val mirror = root.optString("updateMirrorPrefix", "").trim().takeIf { it.isNotEmpty() }
        val toolbarCount = coreObj.optJSONArray("toolbarItemIds")?.length() ?: 0

        val bundle = SettingsPortabilityBundle(
            schemaVersion = schemaVersion,
            exportedAtEpochMs = root.optLong("exportedAtEpochMs", 0L),
            appVersion = root.optString("appVersion", ""),
            corePrefsJson = coreObj.toString(),
            extraPrefs = extra,
            customBgJpegB64 = bgB64,
            customFloatIconPngB64 = iconB64,
            rewriteStyles = styles,
            customEnWords = enWords,
            updateMirrorPrefix = mirror,
        )
        val preview = SettingsImportPreview(
            exportedAtEpochMs = bundle.exportedAtEpochMs,
            appVersion = bundle.appVersion,
            skinLabel = KeyboardSkinCatalog.byId(extra.skinId).name,
            hasCustomBg = bgB64 != null,
            hasCustomFloatIcon = iconB64 != null,
            sceneOverrideCount = overrides.size,
            rewriteStyleCount = styles.size,
            customEnWordCount = enWords.size,
            hasUpdateMirror = mirror != null,
            toolbarCount = toolbarCount,
        )
        DecryptedSettingsBundle(bundle = bundle, preview = preview)
    }

    fun applyImport(
        bundle: SettingsPortabilityBundle,
        prefStore: PrefStorePort,
        extraPrefsStore: ExtraImePrefsStore,
        rewriteStyleStore: RewriteStyleStorePort? = null,
        customEnWhitelistStore: CustomEnWhitelistStore? = null,
        updateMirrorSetter: ((String) -> Unit)? = null,
        customBgFile: File? = null,
        customFloatIconFile: File? = null,
    ): SettingsImportSummary {
        // 1. Core prefs: strictly preserve local prefRev and touchCalibOn!
        val current = prefStore.prefs.value
        val decoded = TypeNeoPrefsCodec.decode(bundle.corePrefsJson, fallback = current)
        prefStore.update { cur ->
            decoded.copy(
                prefRev = cur.prefRev,
                touchCalibOn = cur.touchCalibOn,
            )
        }

        // 2. Extra prefs
        val ex = bundle.extraPrefs
        extraPrefsStore.setShowShuangpinHints(ex.showShuangpinHints)
        extraPrefsStore.setPinyinBarStyle(ex.pinyinBarStyle)
        extraPrefsStore.updateFuzzyPinyin { ex.fuzzyPinyin }
        extraPrefsStore.setSoundVolume(ex.soundVolume)
        extraPrefsStore.setHapticStrength(ex.hapticStrength)
        extraPrefsStore.setNextWordPredictionOn(ex.nextWordPredictionOn)
        extraPrefsStore.setDailyHotwordsEnabled(ex.dailyHotwordsEnabled)
        extraPrefsStore.setDailyHotwordsCustomUrl(ex.dailyHotwordsCustomUrl)
        extraPrefsStore.setOfflineAsrMirrorBaseUrl(ex.offlineAsrMirrorBaseUrl)
        extraPrefsStore.setPerAppSceneAutoOn(ex.perAppSceneAutoOn)
        var sceneCount = 0
        if (ex.perAppSceneOverrides.isNotEmpty()) {
            val ovObj = JSONObject()
            for ((pkg, kind) in ex.perAppSceneOverrides) {
                ovObj.put(pkg, kind.name)
            }
            sceneCount = extraPrefsStore.mergeSceneOverridesJson(ovObj.toString())
        }
        extraPrefsStore.setWhisperPickupOn(ex.whisperPickupOn)
        extraPrefsStore.setAllowMeetingWhileScreenOff(ex.allowMeetingWhileScreenOff)
        extraPrefsStore.setOtpAutoFillOn(ex.otpAutoFillOn)
        extraPrefsStore.setOtpSmsFallbackOn(ex.otpSmsFallbackOn)

        // Apply lastLight / lastDark implicitly via skinId + explicit opacity/polarity
        extraPrefsStore.setSkinId(ex.skinId, applyDefaultKeyOpacity = false)
        extraPrefsStore.setKeyOpacity(ex.keyOpacity)
        extraPrefsStore.setBgVeilOpacity(ex.bgVeilOpacity)
        extraPrefsStore.setCustomBgTextPolarity(ex.customBgTextPolarity)

        // 3. Embedded media (<= 2 MB each, atomic write)
        var bgRestored = false
        val decoder = Base64.getDecoder()
        if (ex.customBgEnabled && !bundle.customBgJpegB64.isNullOrEmpty() && customBgFile != null) {
            val raw = runCatching { decoder.decode(bundle.customBgJpegB64) }.getOrNull()
            if (raw != null && raw.size in 1..MAX_EMBEDDED_IMAGE_BYTES) {
                if (writeAtomic(customBgFile, raw)) {
                    extraPrefsStore.recordCustomBgImported(ex.customBgAvgLuma)
                    extraPrefsStore.setKeyOpacity(ex.keyOpacity)
                    bgRestored = true
                }
            }
        } else if (!ex.customBgEnabled) {
            extraPrefsStore.clearCustomBg()
            runCatching { customBgFile?.delete() }
        }

        var iconRestored = false
        if (ex.customFloatIconEnabled && !bundle.customFloatIconPngB64.isNullOrEmpty() && customFloatIconFile != null) {
            val raw = runCatching { decoder.decode(bundle.customFloatIconPngB64) }.getOrNull()
            if (raw != null && raw.size in 1..MAX_EMBEDDED_IMAGE_BYTES) {
                if (writeAtomic(customFloatIconFile, raw)) {
                    extraPrefsStore.recordCustomFloatIconImported()
                    iconRestored = true
                }
            }
        } else if (!ex.customFloatIconEnabled) {
            extraPrefsStore.clearCustomFloatIcon()
            runCatching { customFloatIconFile?.delete() }
        }

        // 4. Rewrite styles
        var stylesApplied = 0
        if (rewriteStyleStore != null && bundle.rewriteStyles.isNotEmpty()) {
            val existingList = rewriteStyleStore.listAll()
            val existingById = existingList.associateBy { it.id }
            val existingCustomByKey = existingList
                .filter { !it.isBuiltin }
                .associateBy { "${it.label}\u0000${it.promptInstruction}" }
            val importedOrder = ArrayList<String>(bundle.rewriteStyles.size)
            for (incoming in bundle.rewriteStyles) {
                val matchedExisting = existingById[incoming.id]
                    ?: existingCustomByKey["${incoming.label}\u0000${incoming.promptInstruction}"]
                if (matchedExisting != null) {
                    if (rewriteStyleStore.update(matchedExisting.id, incoming.label, incoming.promptInstruction)) {
                        rewriteStyleStore.setEnabled(matchedExisting.id, incoming.enabled)
                        importedOrder.add(matchedExisting.id)
                        stylesApplied++
                    }
                } else {
                    val created = rewriteStyleStore.addCustom(incoming.label, incoming.promptInstruction)
                    if (created != null) {
                        if (!incoming.enabled) rewriteStyleStore.setEnabled(created.id, false)
                        importedOrder.add(created.id)
                        stylesApplied++
                    }
                }
            }
            if (importedOrder.isNotEmpty()) {
                rewriteStyleStore.reorder(importedOrder)
            }
        }

        // 5. Custom English words
        var enAdded = 0
        if (customEnWhitelistStore != null && bundle.customEnWords.isNotEmpty()) {
            for (word in bundle.customEnWords) {
                if (customEnWhitelistStore.addWord(word)) enAdded++
            }
        }

        // 6. Optional update mirror
        var mirrorApplied = false
        if (!bundle.updateMirrorPrefix.isNullOrBlank() && updateMirrorSetter != null) {
            updateMirrorSetter(bundle.updateMirrorPrefix)
            mirrorApplied = true
        }

        return SettingsImportSummary(
            skinApplied = KeyboardSkinCatalog.byId(ex.skinId).name,
            customBgRestored = bgRestored,
            customFloatIconRestored = iconRestored,
            sceneOverridesApplied = sceneCount,
            rewriteStylesApplied = stylesApplied,
            customEnWordsAdded = enAdded,
            updateMirrorApplied = mirrorApplied,
        )
    }

    fun writeTempExportFile(cacheDir: File, bytes: ByteArray, fileName: String = DEFAULT_FILE_NAME): File {
        val dir = File(cacheDir, EXPORTS_CACHE_SUBDIR).apply { mkdirs() }
        val safeName = fileName.replace(Regex("[^a-zA-Z0-9._-]"), "_").ifBlank { DEFAULT_FILE_NAME }
        val target = File(dir, safeName)
        writeAtomic(target, bytes)
        return target
    }

    private fun writeAtomic(target: File, bytes: ByteArray): Boolean = runCatching {
        target.parentFile?.mkdirs()
        val tmp = File(target.parentFile ?: File("."), "${target.name}.tmp")
        tmp.writeBytes(bytes)
        if (target.exists()) target.delete()
        check(tmp.renameTo(target))
        true
    }.getOrDefault(false)
}
