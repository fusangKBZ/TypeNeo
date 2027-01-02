package com.typeneo.settings

import com.typeneo.contracts.HandModePref
import com.typeneo.contracts.KeyboardHeightTier
import com.typeneo.contracts.TypeNeoPrefs
import com.typeneo.di.InMemoryPrefStore
import com.typeneo.ime.scene.AppSceneKind
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class SettingsPortabilityTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun roundTripPreservesPreferencesMediaAndExcludesTouchCalibAndSecrets() {
        val srcDir = tempFolder.newFolder("src")
        val dstDir = tempFolder.newFolder("dst")
        val srcBg = srcDir.resolve("custom_bg.jpg").apply { writeBytes(byteArrayOf(1, 2, 3, 4, 5)) }
        val srcIcon = srcDir.resolve("custom_float_icon.png").apply { writeBytes(byteArrayOf(9, 8, 7, 6)) }

        val srcPrefs = InMemoryPrefStore(
            TypeNeoPrefs(
                prefRev = 42L,
                darkMode = true,
                heightTier = KeyboardHeightTier.TALL,
                opacity = 0.85f,
                keyFontScale = 1.15f,
                handMode = HandModePref.RIGHT,
                soundOn = false,
                vibrateOn = true,
                touchCalibOn = false, // must NOT overwrite destination touchCalibOn = true
                neuralRerankOn = false,
                floatCapsuleOn = true,
                toolbarItemIds = listOf("ask_ai", "clipboard", "skin"),
            ),
        )
        val srcExtra = ExtraImePrefsStore(fuzzyFile = srcDir.resolve("fuzzy.json")).apply {
            setShowShuangpinHints(true)
            setPinyinBarStyle(PinyinBarStyle.INLINE_TOPBAR)
            updateFuzzyPinyin { it.copy(enEng = true, zZh = true) }
            setSoundVolume(0.7f)
            setHapticStrength(0.6f)
            setPerAppSceneAutoOn(false)
            setSceneOverride("com.tencent.mm", AppSceneKind.CHAT)
            setSkinId(KeyboardSkinCatalog.ID_OBSIDIAN_NIGHT, applyDefaultKeyOpacity = false)
            recordCustomBgImported(avgLuma = 90)
            setKeyOpacity(0.72f)
            setBgVeilOpacity(0.35f)
            setCustomBgTextPolarity(CustomBgTextPolarity.LIGHT)
            recordCustomFloatIconImported()
        }
        val srcStyles = InMemoryRewriteStyleStore().apply {
            val custom = addCustom("毒舌", "用幽默简洁的方式重写")!!
            moveToTop(custom.id)
            setEnabled("short", false)
        }

        val bundle = SettingsPortability.exportBundle(
            prefStore = srcPrefs,
            extraPrefsStore = srcExtra,
            rewriteStyleStore = srcStyles,
            updateMirrorPrefix = "https://ghfast.top/",
            customBgFile = srcBg,
            customFloatIconFile = srcIcon,
            appVersion = "1.0.0",
        )
        val bytes = SettingsPortability.encode(bundle).getOrThrow()
        val rawText = String(bytes, Charsets.UTF_8)
        assertTrue(rawText.startsWith(SettingsPortability.MAGIC_HEADER))
        assertFalse(rawText.contains("touchCalibOn"))
        assertFalse(rawText.contains("apiKey"))
        assertFalse(rawText.contains("credRef"))
        assertFalse(rawText.contains("prefRev"))

        val decoded = SettingsPortability.decodeAndPreview(bytes).getOrThrow()
        assertTrue(decoded.preview.hasCustomBg)
        assertTrue(decoded.preview.hasCustomFloatIcon)
        assertEquals(1, decoded.preview.sceneOverrideCount)
        assertEquals(3, decoded.preview.toolbarCount)
        assertTrue(decoded.preview.hasUpdateMirror)

        val dstPrefs = InMemoryPrefStore(TypeNeoPrefs(prefRev = 7L, touchCalibOn = true))
        val dstExtra = ExtraImePrefsStore(fuzzyFile = dstDir.resolve("fuzzy.json"))
        val dstStyles = InMemoryRewriteStyleStore()
        val dstBg = dstDir.resolve("custom_bg.jpg")
        val dstIcon = dstDir.resolve("custom_float_icon.png")
        var importedMirror: String? = null

        val summary = SettingsPortability.applyImport(
            bundle = decoded.bundle,
            prefStore = dstPrefs,
            extraPrefsStore = dstExtra,
            rewriteStyleStore = dstStyles,
            updateMirrorSetter = { importedMirror = it },
            customBgFile = dstBg,
            customFloatIconFile = dstIcon,
        )

        assertTrue(summary.customBgRestored)
        assertTrue(summary.customFloatIconRestored)
        assertTrue(summary.updateMirrorApplied)
        assertEquals("https://ghfast.top/", importedMirror)
        // Device-local touchCalibOn preserved & prefRev bumped monotonically
        assertTrue(dstPrefs.prefs.value.touchCalibOn)
        assertEquals(8L, dstPrefs.prefs.value.prefRev)
        assertTrue(dstPrefs.prefs.value.darkMode)
        assertEquals(KeyboardHeightTier.TALL, dstPrefs.prefs.value.heightTier)
        assertEquals(1.15f, dstPrefs.prefs.value.keyFontScale, 0.001f)
        assertEquals(HandModePref.RIGHT, dstPrefs.prefs.value.handMode)
        assertFalse(dstPrefs.prefs.value.neuralRerankOn)
        assertEquals(listOf("ask_ai", "clipboard", "skin"), dstPrefs.prefs.value.toolbarItemIds)

        assertTrue(dstExtra.showShuangpinHints.value)
        assertEquals(PinyinBarStyle.INLINE_TOPBAR, dstExtra.pinyinBarStyle.value)
        assertTrue(dstExtra.fuzzyPinyin.value.enEng)
        assertTrue(dstExtra.fuzzyPinyin.value.zZh)
        assertEquals(0.7f, dstExtra.soundVolume.value, 0.001f)
        assertEquals(0.6f, dstExtra.hapticStrength.value, 0.001f)
        assertEquals(AppSceneKind.CHAT, dstExtra.perAppSceneOverrides.value["com.tencent.mm"])
        assertEquals(KeyboardSkinCatalog.ID_OBSIDIAN_NIGHT, dstExtra.skinId.value)
        assertEquals(0.72f, dstExtra.keyOpacity.value, 0.001f)
        assertEquals(0.35f, dstExtra.bgVeilOpacity.value, 0.001f)
        assertEquals(CustomBgTextPolarity.LIGHT, dstExtra.customBgTextPolarity.value)
        assertArrayEquals(srcBg.readBytes(), dstBg.readBytes())
        assertArrayEquals(srcIcon.readBytes(), dstIcon.readBytes())

        assertFalse(dstStyles.findById("short")!!.enabled)
        assertTrue(dstStyles.listAll().any { it.label == "毒舌" })
        assertEquals("毒舌", dstStyles.listAll().first().label)

        // Re-importing the same bundle must stay idempotent without duplicating custom styles
        SettingsPortability.applyImport(
            bundle = decoded.bundle,
            prefStore = dstPrefs,
            extraPrefsStore = dstExtra,
            rewriteStyleStore = dstStyles,
        )
        assertEquals(1, dstStyles.listAll().count { it.label == "毒舌" })
        assertEquals("毒舌", dstStyles.listAll().first().label)
    }

    @Test
    fun oversizedImagesAreSkippedWithoutFailingExport() {
        val dir = tempFolder.newFolder("big")
        val bigBg = dir.resolve("big.jpg").apply {
            writeBytes(ByteArray(SettingsPortability.MAX_EMBEDDED_IMAGE_BYTES + 1024))
        }
        val extra = ExtraImePrefsStore(fuzzyFile = dir.resolve("fuzzy.json")).apply {
            recordCustomBgImported(120)
        }
        val bundle = SettingsPortability.exportBundle(
            prefStore = InMemoryPrefStore(),
            extraPrefsStore = extra,
            customBgFile = bigBg,
            appVersion = "1.0.0",
        )
        assertNull(bundle.customBgJpegB64)
        val encoded = SettingsPortability.encode(bundle).getOrThrow()
        assertTrue(encoded.size < SettingsPortability.MAX_FILE_SIZE_BYTES)
    }

    @Test
    fun invalidHeaderOrCorruptPayloadIsRejected() {
        assertTrue(SettingsPortability.decodeAndPreview("WRONG\n{}".toByteArray()).isFailure)
        assertTrue(SettingsPortability.decodeAndPreview("TNPREFS1\nnot-json".toByteArray()).isFailure)
        assertTrue(SettingsPortability.decodeAndPreview("TNPREFS1\n{\"schemaVersion\":99}".toByteArray()).isFailure)
    }
}
