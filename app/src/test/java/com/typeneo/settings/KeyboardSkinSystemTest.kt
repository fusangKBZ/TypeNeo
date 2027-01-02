package com.typeneo.settings

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class KeyboardSkinSystemTest {

    @Test
    fun catalogHasFiveDistinctApprovedPresetSkinsWithValidDrawables() {
        val presets = KeyboardSkinCatalog.PRESETS
        assertEquals(5, presets.size)
        val ids = presets.map { it.id }.toSet()
        assertEquals(
            setOf(
                KeyboardSkinCatalog.ID_CLOUD_MIST,
                KeyboardSkinCatalog.ID_OBSIDIAN_NIGHT,
                KeyboardSkinCatalog.ID_MIDNIGHT_AURORA,
                KeyboardSkinCatalog.ID_BLUE_WHALE,
                KeyboardSkinCatalog.ID_GEMINI_VIOLET,
            ),
            ids,
        )
        for (spec in presets) {
            assertTrue("Empty name for ${spec.id}", spec.name.isNotBlank())
            assertTrue("Empty bgColors for ${spec.id}", spec.bgColors.isNotEmpty())
            assertTrue("Invalid defaultKeyOpacity for ${spec.id}", spec.defaultKeyOpacity in 0.15f..1.0f)
            assertNotEquals(0, spec.textColor)
            assertNotEquals(0, spec.accent)
            assertNotEquals(0, spec.floatIcon.strokeColor)
            assertNotEquals(0, spec.meetingCard.cardBg)
        }

        // Static drawable resource IDs must resolve non-zero (safe under shrinkResources=true)
        val expectedResNames = listOf(
            KeyboardSkinCatalog.RES_DEEPSEEK_KBD_CHAR,
            KeyboardSkinCatalog.RES_DEEPSEEK_AVATAR_IDLE,
            KeyboardSkinCatalog.RES_DEEPSEEK_AVATAR_REC,
            KeyboardSkinCatalog.RES_DEEPSEEK_WATERMARK,
            KeyboardSkinCatalog.RES_GEMINI_KBD_CHAR,
            KeyboardSkinCatalog.RES_GEMINI_AVATAR_IDLE,
            KeyboardSkinCatalog.RES_GEMINI_AVATAR_REC,
            KeyboardSkinCatalog.RES_GEMINI_WATERMARK,
        )
        for (name in expectedResNames) {
            assertNotEquals("Expected non-zero drawable id for $name", 0, KeyboardSkinCatalog.resolveDrawableResId(name))
        }
        assertEquals(0, KeyboardSkinCatalog.resolveDrawableResId("non_existent_res"))
        assertEquals(0, KeyboardSkinCatalog.resolveDrawableResId(null))

        // Unknown skin id gracefully falls back to Cloud Mist
        assertEquals(KeyboardSkinCatalog.ID_CLOUD_MIST, KeyboardSkinCatalog.byId("unknown_id").id)
    }

    @Test
    fun blueWhaleAndGeminiVioletUseAiryLightPalettesAndDualExpressionAvatars() {
        val whale = KeyboardSkinCatalog.byId(KeyboardSkinCatalog.ID_BLUE_WHALE)
        assertFalse(whale.isDark)
        assertEquals(3, whale.bgColors.size)
        // Warm airy pleated-skirt apricot (no blue background!)
        assertEquals(0xFFFDF8F1.toInt(), whale.bgColors[0])
        assertEquals(0xFFF4E0CA.toInt(), whale.bgColors[2])
        assertEquals(FloatIconStyle.AVATAR_DEEPSEEK, whale.floatIcon.style)
        assertEquals(KeyboardSkinCatalog.RES_DEEPSEEK_AVATAR_IDLE, whale.floatIcon.idleAvatarResName)
        assertEquals(KeyboardSkinCatalog.RES_DEEPSEEK_AVATAR_REC, whale.floatIcon.recordingAvatarResName)

        val gemini = KeyboardSkinCatalog.byId(KeyboardSkinCatalog.ID_GEMINI_VIOLET)
        assertFalse(gemini.isDark)
        assertEquals(3, gemini.bgColors.size)
        assertEquals(0xFFFAF6FF.toInt(), gemini.bgColors[0])
        assertEquals(0xFFE6D9FC.toInt(), gemini.bgColors[2])
        assertEquals(FloatIconStyle.AVATAR_GEMINI, gemini.floatIcon.style)
        assertEquals(KeyboardSkinCatalog.RES_GEMINI_AVATAR_IDLE, gemini.floatIcon.idleAvatarResName)
        assertEquals(KeyboardSkinCatalog.RES_GEMINI_AVATAR_REC, gemini.floatIcon.recordingAvatarResName)
    }

    @Test
    fun effectiveIsDarkAndCompanionToggleRespectPolarityAndHistory() {
        assertFalse(
            KeyboardSkinCatalog.resolveEffectiveIsDark(
                skin = KeyboardSkinCatalog.BLUE_WHALE,
                customBgEnabled = false,
                polarity = CustomBgTextPolarity.LIGHT,
                customBgAvgLuma = 20,
            ),
        )
        assertTrue(
            KeyboardSkinCatalog.resolveEffectiveIsDark(
                skin = KeyboardSkinCatalog.CLOUD_MIST,
                customBgEnabled = true,
                polarity = CustomBgTextPolarity.AUTO,
                customBgAvgLuma = 80,
            ),
        )
        assertFalse(
            KeyboardSkinCatalog.resolveEffectiveIsDark(
                skin = KeyboardSkinCatalog.OBSIDIAN_NIGHT,
                customBgEnabled = true,
                polarity = CustomBgTextPolarity.AUTO,
                customBgAvgLuma = 180,
            ),
        )
        assertTrue(
            KeyboardSkinCatalog.resolveEffectiveIsDark(
                skin = KeyboardSkinCatalog.CLOUD_MIST,
                customBgEnabled = true,
                polarity = CustomBgTextPolarity.LIGHT,
                customBgAvgLuma = 240,
            ),
        )
        assertFalse(
            KeyboardSkinCatalog.resolveEffectiveIsDark(
                skin = KeyboardSkinCatalog.OBSIDIAN_NIGHT,
                customBgEnabled = true,
                polarity = CustomBgTextPolarity.DARK,
                customBgAvgLuma = 20,
            ),
        )

        // Companion skin preserves last light/dark preset skin on dark mode toggle
        assertEquals(
            KeyboardSkinCatalog.ID_MIDNIGHT_AURORA,
            KeyboardSkinCatalog.resolveCompanionSkinForDarkToggle(
                currentSkinId = KeyboardSkinCatalog.ID_BLUE_WHALE,
                targetDark = true,
                lastLightSkinId = KeyboardSkinCatalog.ID_BLUE_WHALE,
                lastDarkSkinId = KeyboardSkinCatalog.ID_MIDNIGHT_AURORA,
            ),
        )
        assertEquals(
            KeyboardSkinCatalog.ID_GEMINI_VIOLET,
            KeyboardSkinCatalog.resolveCompanionSkinForDarkToggle(
                currentSkinId = KeyboardSkinCatalog.ID_MIDNIGHT_AURORA,
                targetDark = false,
                lastLightSkinId = KeyboardSkinCatalog.ID_GEMINI_VIOLET,
                lastDarkSkinId = KeyboardSkinCatalog.ID_MIDNIGHT_AURORA,
            ),
        )
    }

    @Test
    fun applyAlphaAndLuminanceHelpersWorkAccurately() {
        val white = 0xFFFFFFFF.toInt()
        val half = KeyboardSkinCatalog.applyAlpha(white, 0.5f)
        assertEquals(0x80, (half ushr 24) and 0xFF)
        assertEquals(0xFFFFFF, half and 0x00FFFFFF)

        // Clamped below MIN_KEY_OPACITY (0.15f)
        val minAlpha = KeyboardSkinCatalog.applyAlpha(white, 0.0f)
        assertEquals(38, (minAlpha ushr 24) and 0xFF)

        assertEquals(0, CustomSkinMediaStore.computeAverageLuminance(intArrayOf(0xFF000000.toInt())))
        assertEquals(255, CustomSkinMediaStore.computeAverageLuminance(intArrayOf(0xFFFFFFFF.toInt())))
        val midGray = CustomSkinMediaStore.computeAverageLuminance(
            intArrayOf(0xFF000000.toInt(), 0xFFFFFFFF.toInt()),
        )
        assertTrue("Expected ~128 midGray, got $midGray", midGray in 127..129)

        assertEquals(1, CustomSkinMediaStore.computeSampleSize(1080, 720, 1280))
        assertEquals(2, CustomSkinMediaStore.computeSampleSize(3000, 2000, 1280))
        assertEquals(4, CustomSkinMediaStore.computeSampleSize(6000, 4000, 1280))
    }

    @Test
    fun extraImePrefsStoreTracksSkinCustomBgAndFloatIconState() {
        val store = ExtraImePrefsStore(prefs = null, fuzzyFile = null)
        assertEquals(KeyboardSkinCatalog.ID_CLOUD_MIST, store.skinId.value)
        assertFalse(store.customBgEnabled.value)
        assertFalse(store.customFloatIconEnabled.value)
        assertEquals(CustomBgTextPolarity.AUTO, store.customBgTextPolarity.value)

        store.setSkinId(KeyboardSkinCatalog.ID_BLUE_WHALE)
        assertEquals(KeyboardSkinCatalog.ID_BLUE_WHALE, store.skinId.value)
        assertEquals(0.64f, store.keyOpacity.value, 1e-4f)
        assertEquals(KeyboardSkinCatalog.ID_BLUE_WHALE, store.lastLightSkinId.value)

        store.setSkinId(KeyboardSkinCatalog.ID_MIDNIGHT_AURORA)
        assertEquals(KeyboardSkinCatalog.ID_MIDNIGHT_AURORA, store.skinId.value)
        assertEquals(KeyboardSkinCatalog.ID_MIDNIGHT_AURORA, store.lastDarkSkinId.value)
        // Dark-mode sync returns remembered light skin
        assertEquals(KeyboardSkinCatalog.ID_BLUE_WHALE, store.syncSkinForDarkMode(false).id)

        // Custom bg import & clear
        store.setKeyOpacity(1.0f)
        store.recordCustomBgImported(avgLuma = 60)
        assertTrue(store.customBgEnabled.value)
        assertEquals(60, store.customBgAvgLuma.value)
        assertTrue(store.customBgRevision.value > 0L)
        assertEquals(0.68f, store.keyOpacity.value, 1e-4f)
        assertTrue(store.currentSkinState().effectiveIsDark)

        // Clamping checks
        store.setKeyOpacity(0.05f)
        assertEquals(KeyboardSkinCatalog.MIN_KEY_OPACITY, store.keyOpacity.value, 1e-4f)
        store.setKeyOpacity(1.5f)
        assertEquals(KeyboardSkinCatalog.MAX_KEY_OPACITY, store.keyOpacity.value, 1e-4f)
        store.setBgVeilOpacity(-0.2f)
        assertEquals(KeyboardSkinCatalog.MIN_BG_VEIL_OPACITY, store.bgVeilOpacity.value, 1e-4f)
        store.setBgVeilOpacity(0.95f)
        assertEquals(KeyboardSkinCatalog.MAX_BG_VEIL_OPACITY, store.bgVeilOpacity.value, 1e-4f)

        store.setCustomBgTextPolarity(CustomBgTextPolarity.DARK)
        assertFalse(store.currentSkinState().effectiveIsDark)

        store.clearCustomBg()
        assertFalse(store.customBgEnabled.value)
        assertEquals(0.64f, store.keyOpacity.value, 1e-4f)

        // Custom float icon
        store.recordCustomFloatIconImported()
        assertTrue(store.customFloatIconEnabled.value)
        val rev1 = store.customFloatIconRevision.value
        assertTrue(rev1 > 0L)
        store.clearCustomFloatIcon()
        assertFalse(store.customFloatIconEnabled.value)
        assertTrue(store.customFloatIconRevision.value > rev1)
    }

    @Test
    fun voiceOverlayPalettesMatchAllFiveSkinsAndCustomBackgroundPolarity() {
        val presets = KeyboardSkinCatalog.PRESETS
        assertEquals(5, presets.size)
        for (spec in presets) {
            val vo = spec.voiceOverlay
            assertEquals("voiceOverlay.isDark mismatch for ${spec.id}", spec.isDark, vo.isDark)
            assertTrue("Empty scrimColors for ${spec.id}", vo.scrimColors.isNotEmpty())
            assertNotEquals(0, vo.compactBarBg)
            assertNotEquals(0, vo.releasePadBg)
            assertNotEquals(0, vo.releasePadBorder)
            assertNotEquals(0, vo.releasePadText)
            assertNotEquals(0, vo.accentText)
            assertNotEquals(0, vo.orbBg)
            assertNotEquals(0, vo.orbBorder)
            assertNotEquals(0, vo.orbMainText)
            assertNotEquals(0, vo.orbSubText)
            assertNotEquals(0, vo.orbActiveBg)
            assertNotEquals(0, vo.orbActiveBorder)
            assertNotEquals(0, vo.orbActiveMainText)
            assertNotEquals(0, vo.orbActiveSubText)
            assertNotEquals(0, vo.cancelBg)
            assertNotEquals(0, vo.cancelActiveBg)
            assertNotEquals(0, vo.cancelPadText)
        }

        val whaleVo = KeyboardSkinCatalog.BLUE_WHALE.voiceOverlay
        val geminiVo = KeyboardSkinCatalog.GEMINI_VIOLET.voiceOverlay
        assertFalse(whaleVo.isDark)
        assertFalse(geminiVo.isDark)
        assertEquals(3, whaleVo.scrimColors.size)
        assertEquals(3, geminiVo.scrimColors.size)
        assertNotEquals(whaleVo.orbActiveBg, geminiVo.orbActiveBg)

        // Non-custom mode returns preset palette directly
        assertEquals(
            geminiVo,
            KeyboardSkinCatalog.resolveVoiceOverlayPalette(
                skin = KeyboardSkinCatalog.GEMINI_VIOLET,
                customBgEnabled = false,
                effectiveIsDark = false,
            ),
        )

        // Custom photo background returns distinct light/dark neutral translucent palettes
        val customLight = KeyboardSkinCatalog.resolveVoiceOverlayPalette(
            skin = KeyboardSkinCatalog.GEMINI_VIOLET,
            customBgEnabled = true,
            effectiveIsDark = false,
        )
        val customDark = KeyboardSkinCatalog.resolveVoiceOverlayPalette(
            skin = KeyboardSkinCatalog.CLOUD_MIST,
            customBgEnabled = true,
            effectiveIsDark = true,
        )
        assertFalse(customLight.isDark)
        assertTrue(customDark.isDark)
        assertNotEquals(customLight.orbBg, customDark.orbBg)
        assertNotEquals(customLight.releasePadBg, customDark.releasePadBg)
        // Custom scrims stay translucent so photo subtly shows through
        assertTrue(((customLight.scrimColors[0] ushr 24) and 0xFF) in 160..235)
        assertTrue(((customDark.scrimColors[0] ushr 24) and 0xFF) in 160..235)
    }

    @Test
    fun panelPalettesMatchAllFiveSkinsAndCustomBackgroundPolarity() {
        val presets = KeyboardSkinCatalog.PRESETS
        assertEquals(5, presets.size)
        for (spec in presets) {
            val p = spec.panel
            assertEquals("panel.isDark mismatch for ${spec.id}", spec.isDark, p.isDark)
            assertTrue("Empty bgColors for ${spec.id}", p.bgColors.isNotEmpty())
            assertNotEquals(0, p.bgSolid)
            assertNotEquals(0, p.railBg)
            assertNotEquals(0, p.surface)
            assertNotEquals(0, p.fnSurface)
            assertNotEquals(0, p.border)
            assertNotEquals(0, p.text)
            assertNotEquals(0, p.sub)
            assertNotEquals(0, p.accent)
            assertNotEquals(0, p.accentSoft)
            assertNotEquals(0, p.onAccent)
        }

        val aurora = KeyboardSkinCatalog.MIDNIGHT_AURORA.panel
        val whale = KeyboardSkinCatalog.BLUE_WHALE.panel
        val gemini = KeyboardSkinCatalog.GEMINI_VIOLET.panel
        assertEquals(3, aurora.bgColors.size)
        assertEquals(3, whale.bgColors.size)
        assertEquals(3, gemini.bgColors.size)
        assertNotEquals(aurora.accent, whale.accent)
        assertNotEquals(whale.accent, gemini.accent)
        assertNotEquals(aurora.accent, gemini.accent)

        // Non-custom mode returns preset panel palette directly
        assertEquals(
            gemini,
            KeyboardSkinCatalog.resolvePanelPalette(
                skin = KeyboardSkinCatalog.GEMINI_VIOLET,
                customBgEnabled = false,
                effectiveIsDark = false,
            ),
        )

        // Custom photo background returns distinct dark/light frosted palettes
        val customDark = KeyboardSkinCatalog.resolvePanelPalette(
            skin = KeyboardSkinCatalog.CLOUD_MIST,
            customBgEnabled = true,
            effectiveIsDark = true,
        )
        val customLight = KeyboardSkinCatalog.resolvePanelPalette(
            skin = KeyboardSkinCatalog.OBSIDIAN_NIGHT,
            customBgEnabled = true,
            effectiveIsDark = false,
        )
        assertTrue(customDark.isDark)
        assertFalse(customLight.isDark)
        assertNotEquals(customDark.surface, customLight.surface)
        assertNotEquals(customDark.railBg, customLight.railBg)
        assertTrue(((customDark.bgColors[0] ushr 24) and 0xFF) in 140..215)
        assertTrue(((customLight.bgColors[0] ushr 24) and 0xFF) in 140..215)
        assertTrue(((customDark.surface ushr 24) and 0xFF) in 220..250)
        assertTrue(((customLight.surface ushr 24) and 0xFF) in 220..250)

        // Verify value-based equals/hashCode compare bgColors content rather than array identity
        val geminiCopy = gemini.copy(bgColors = gemini.bgColors.copyOf())
        val geminiDiffBg = gemini.copy(bgColors = intArrayOf(0xFF000000.toInt(), 0xFF111111.toInt(), 0xFF222222.toInt()))
        assertEquals(gemini, geminiCopy)
        assertEquals(gemini.hashCode(), geminiCopy.hashCode())
        assertNotEquals(gemini, geminiDiffBg)
    }

    @Test
    fun normalizeJsonLineEndingsMatchesLfAndRerankManifestSha256() {
        // Empty input
        val empty = ByteArray(0)
        assertTrue(com.typeneo.di.TypeNeoAppGraph.normalizeJsonLineEndings(empty) === empty)

        // CRLF -> exact LF bytes
        val crlf = "{\r\n  \"a\": 1,\r\n  \"b\": \"你好\"\r\n}\r\n".toByteArray(Charsets.UTF_8)
        val expectedLf = "{\n  \"a\": 1,\n  \"b\": \"你好\"\n}\n".toByteArray(Charsets.UTF_8)
        assertArrayEquals(expectedLf, com.typeneo.di.TypeNeoAppGraph.normalizeJsonLineEndings(crlf))

        // Already LF-only returns exact same array reference
        assertTrue(com.typeneo.di.TypeNeoAppGraph.normalizeJsonLineEndings(expectedLf) === expectedLf)

        // Binary bytes including standalone CR and trailing CR stay untouched
        val binary = byteArrayOf(0x00, 0x0D, 0x00, 0xFF.toByte(), 0x0A, 0x0D)
        val normalizedBinary = com.typeneo.di.TypeNeoAppGraph.normalizeJsonLineEndings(binary)
        assertTrue(normalizedBinary === binary)
        assertArrayEquals(binary, normalizedBinary)

        // Mixed standalone CR + CRLF only normalizes CRLF pair
        val mixed = byteArrayOf(0x0D, 0x0D, 0x0A, 0x41, 0x0D)
        assertArrayEquals(
            byteArrayOf(0x0D, 0x0A, 0x41, 0x0D),
            com.typeneo.di.TypeNeoAppGraph.normalizeJsonLineEndings(mixed),
        )

        // If rerank_v5_ctx24 / rerank_v6_ctx24 assets are accessible, verify LF-normalized SHA-256 matches rerank_manifest.json
        for (relDir in listOf("assets-prebuilt/rerank_v5_ctx24", "assets-prebuilt/rerank_v6_ctx24")) {
            val candidates = listOf(
                java.io.File(relDir),
                java.io.File("../$relDir"),
            )
            val rerankDir = candidates.firstOrNull { java.io.File(it, "rerank_manifest.json").isFile }
            if (rerankDir != null) {
                val manifestText = java.io.File(rerankDir, "rerank_manifest.json").readText(Charsets.UTF_8)
                val manifest = org.json.JSONObject(manifestText)
                val expectedVocabSha = manifest.getJSONObject("tokenizer").getString("sha256")
                val vocabNormalized = com.typeneo.di.TypeNeoAppGraph.normalizeJsonLineEndings(
                    java.io.File(rerankDir, "char_vocab.json").readBytes(),
                )
                val actualVocabSha = java.security.MessageDigest.getInstance("SHA-256")
                    .digest(vocabNormalized)
                    .joinToString("") { "%02x".format(it) }
                assertEquals("$relDir char_vocab.json LF SHA-256 mismatch", expectedVocabSha, actualVocabSha)
                assertEquals(49788, vocabNormalized.size)

                val linearObj = manifest.getJSONObject("p35_unified_fusion")
                    .getJSONObject("fusion_head_unified_pmi_linear")
                val expectedLinearSha = linearObj.getString("sha256")
                val expectedLinearSize = linearObj.getInt("size_bytes")
                val linearNormalized = com.typeneo.di.TypeNeoAppGraph.normalizeJsonLineEndings(
                    java.io.File(rerankDir, "fusion_head_unified_pmi_linear.json").readBytes(),
                )
                val actualLinearSha = java.security.MessageDigest.getInstance("SHA-256")
                    .digest(linearNormalized)
                    .joinToString("") { "%02x".format(it) }
                assertEquals("$relDir fusion_head_unified_pmi_linear.json LF SHA-256 mismatch", expectedLinearSha, actualLinearSha)
                assertEquals(expectedLinearSize, linearNormalized.size)
            }
        }
    }

    @Test
    fun zeroClipThemeOfSkinMatchesAllFivePresetSkinsAndCustomBgPolarity() {
        val cloud = ZeroClipTheme.ofSkin(KeyboardSkinCatalog.CLOUD_MIST)
        val obsidian = ZeroClipTheme.ofSkin(KeyboardSkinCatalog.OBSIDIAN_NIGHT)
        val aurora = ZeroClipTheme.ofSkin(KeyboardSkinCatalog.MIDNIGHT_AURORA)
        val whale = ZeroClipTheme.ofSkin(KeyboardSkinCatalog.BLUE_WHALE)
        val gemini = ZeroClipTheme.ofSkin(KeyboardSkinCatalog.GEMINI_VIOLET)

        assertFalse(cloud.isDark)
        assertTrue(obsidian.isDark)
        assertTrue(aurora.isDark)
        assertFalse(whale.isDark)
        assertFalse(gemini.isDark)

        // Solid vs gradient bgColors
        assertEquals(1, cloud.bgColors.size)
        assertEquals(1, obsidian.bgColors.size)
        assertEquals(3, aurora.bgColors.size)
        assertEquals(3, whale.bgColors.size)
        assertEquals(3, gemini.bgColors.size)

        // Exact palette spot checks
        assertEquals(0xFFF3F5F9.toInt(), cloud.bg)
        assertEquals(0xFF07080C.toInt(), obsidian.bg)
        assertEquals(0xFFF4F6FA.toInt(), obsidian.primaryBtnBg)
        assertEquals(0xFF090B10.toInt(), obsidian.primaryBtnText)
        assertTrue(obsidian.useObsidianHairline)
        assertEquals(0xFF10162B.toInt(), aurora.bgColors[0])
        assertEquals(0xFF291D45.toInt(), aurora.bgColors[2])
        assertFalse(aurora.useObsidianHairline)
        assertEquals(aurora.accent, aurora.primaryBtnBg)
        assertEquals(0xFFFDF8F1.toInt(), whale.bgColors[0])
        assertEquals(0xFFF4E0CA.toInt(), whale.bgColors[2])
        assertEquals(0xFFFAF6FF.toInt(), gemini.bgColors[0])
        assertEquals(0xFFE6D9FC.toInt(), gemini.bgColors[2])

        // Distinct accent and headerBg across all 5 presets
        val allThemes = listOf(cloud, obsidian, aurora, whale, gemini)
        assertEquals(5, allThemes.map { it.accent }.toSet().size)
        assertEquals(5, allThemes.map { it.headerBg }.toSet().size)

        // Value-based equals/hashCode compare bgColors content rather than array identity
        val auroraCopy = aurora.copy(bgColors = aurora.bgColors.copyOf())
        val auroraDiffBg = aurora.copy(bgColors = intArrayOf(0xFF000000.toInt(), 0xFF111111.toInt(), 0xFF222222.toInt()))
        assertEquals(aurora, auroraCopy)
        assertEquals(aurora.hashCode(), auroraCopy.hashCode())
        assertNotEquals(aurora, auroraDiffBg)

        // customBgEnabled=true switches to neutral light/dark theme respecting effectiveIsDark
        val customLight = ZeroClipTheme.ofSkin(KeyboardSkinCatalog.MIDNIGHT_AURORA, customBgEnabled = true, effectiveIsDark = false)
        val customDark = ZeroClipTheme.ofSkin(KeyboardSkinCatalog.BLUE_WHALE, customBgEnabled = true, effectiveIsDark = true)
        assertEquals(ZeroClipTheme.of(false), customLight)
        assertEquals(ZeroClipTheme.of(true), customDark)
        assertFalse(customLight.isDark)
        assertTrue(customDark.isDark)
        assertNotEquals(0, customLight.bg)
        assertNotEquals(0, customDark.bg)
        assertNotEquals(customLight.accent, customDark.accent)
        assertArrayEquals(intArrayOf(customLight.bg), customLight.bgColors)
        assertArrayEquals(intArrayOf(customDark.bg), customDark.bgColors)

        // Prismatic Obsidian dark-mode isolation: enabled strictly for OBSIDIAN_NIGHT + dark custom-bg fallback,
        // NEVER leaking into MIDNIGHT_AURORA or any light skin
        assertEquals(4, KeyboardSkinCatalog.PRISMATIC_SPECTRUM_COLORS.size)
        assertEquals(5, KeyboardSkinCatalog.PRISMATIC_SPECTRUM_CLOSED.size)
        assertEquals(
            KeyboardSkinCatalog.PRISMATIC_SPECTRUM_CLOSED.first(),
            KeyboardSkinCatalog.PRISMATIC_SPECTRUM_CLOSED.last(),
        )
        assertTrue(KeyboardSkinCatalog.OBSIDIAN_NIGHT.voiceOverlay.usePrismaticDark)
        assertTrue(KeyboardSkinCatalog.OBSIDIAN_NIGHT.meetingCard.usePrismaticDark)
        assertEquals(0xFF090B10.toInt(), KeyboardSkinCatalog.OBSIDIAN_NIGHT.panel.onAccent)
        assertEquals(0xFFF4F6FA.toInt(), KeyboardSkinCatalog.OBSIDIAN_NIGHT.meetingCard.primaryBtnBg)
        assertEquals(0xFF090B10.toInt(), KeyboardSkinCatalog.OBSIDIAN_NIGHT.meetingCard.primaryBtnText)
        assertEquals(0xFFF4F6FA.toInt(), KeyboardSkinCatalog.OBSIDIAN_NIGHT.voiceOverlay.orbActiveBg)
        assertEquals(0xFF090B10.toInt(), KeyboardSkinCatalog.OBSIDIAN_NIGHT.voiceOverlay.orbActiveMainText)

        assertFalse(KeyboardSkinCatalog.MIDNIGHT_AURORA.voiceOverlay.usePrismaticDark)
        assertFalse(KeyboardSkinCatalog.MIDNIGHT_AURORA.meetingCard.usePrismaticDark)
        assertFalse(KeyboardSkinCatalog.CLOUD_MIST.voiceOverlay.usePrismaticDark)
        assertFalse(KeyboardSkinCatalog.BLUE_WHALE.voiceOverlay.usePrismaticDark)
        assertFalse(KeyboardSkinCatalog.GEMINI_VIOLET.voiceOverlay.usePrismaticDark)
        assertTrue(
            KeyboardSkinCatalog.resolveVoiceOverlayPalette(
                KeyboardSkinCatalog.BLUE_WHALE,
                customBgEnabled = true,
                effectiveIsDark = true,
            ).usePrismaticDark,
        )
        assertFalse(
            KeyboardSkinCatalog.resolveVoiceOverlayPalette(
                KeyboardSkinCatalog.OBSIDIAN_NIGHT,
                customBgEnabled = true,
                effectiveIsDark = false,
            ).usePrismaticDark,
        )
    }
}
