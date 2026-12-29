package com.typeneo.settings

import com.typeneo.ai.ByokGateway
import com.typeneo.ai.InMemoryCredentialVault
import com.typeneo.contracts.ActiveRestoreRecord
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.BackupCoordinatorPort
import com.typeneo.contracts.BackupRestoreMode
import com.typeneo.contracts.BackupResult
import com.typeneo.contracts.KeyboardHeightTier
import com.typeneo.contracts.LayoutPref
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.SylRailPolicy
import com.typeneo.di.InMemoryPrefStore
import com.typeneo.worker.DownloadResult
import com.typeneo.worker.ModelDownloader
import com.typeneo.worker.ModelPackKind
import com.typeneo.worker.ModelPackRegistry
import com.typeneo.worker.ModelPackSpec
import java.io.File
import java.nio.file.Files
import java.security.MessageDigest
import kotlinx.coroutines.test.runTest
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SettingsAndAuditTest {

    // ==================== 1. 1.3x Font Scale Zero-Clip Layout Audit ====================

    @Test
    fun allFourCanonicalSettingsViewsPassAuditAt13xAnd15xFontScale() {
        val reports13 = LayoutSpecAudit.auditAllSettingsViews(fontScale = 1.3f)
        assertEquals(4, reports13.size)
        for (report in reports13) {
            assertTrue(
                "${report.viewName} failed 1.3x audit: ${report.violations}",
                report.passed,
            )
            assertTrue(report.checkedNodes > 5)
        }

        val reports15 = LayoutSpecAudit.auditAllSettingsViews(fontScale = 1.5f)
        for (report in reports15) {
            assertTrue(
                "${report.viewName} failed 1.5x audit: ${report.violations}",
                report.passed,
            )
        }
    }

    @Test
    fun layoutAuditDetectsFixedHeightClippingSingleLineEllipsizeAndLowMinimums() {
        val badRoot = LayoutSpecNode(
            id = "bad_root",
            kind = LayoutElementKind.ROOT,
            heightMode = HeightMode.MATCH_PARENT,
            children = listOf(
                LayoutSpecNode(
                    id = "bad_scroll",
                    kind = LayoutElementKind.SCROLL_CONTAINER,
                    heightMode = HeightMode.WRAP_CONTENT,
                    paddingBottomDp = 16, // < 36dp
                    independentScroll = false,
                    children = listOf(
                        LayoutSpecNode(
                            id = "bad_row",
                            kind = LayoutElementKind.ROW,
                            heightMode = HeightMode.FIXED_DP,
                            fixedHeightDp = 32,
                            minHeightDp = 32, // < 54dp
                            children = listOf(
                                LayoutSpecNode(
                                    id = "bad_text",
                                    kind = LayoutElementKind.TEXT_SUB,
                                    heightMode = HeightMode.FIXED_DP,
                                    fixedHeightDp = 18,
                                    fontSizeSp = 14f,
                                    lineHeightMultiplier = 1.1f, // outside 1.45..1.50
                                    singleLine = true,
                                    hasEllipsizeClip = true,
                                    wrapsVertically = false,
                                    sampleLineCount = 2,
                                ),
                                LayoutSpecNode(
                                    id = "bad_btn",
                                    kind = LayoutElementKind.BUTTON,
                                    heightMode = HeightMode.WRAP_CONTENT,
                                    minHeightDp = 36, // < 44dp
                                    fontSizeSp = 14f,
                                    lineHeightMultiplier = 1.45f,
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )

        val report = LayoutSpecAudit.audit("BadView", badRoot, fontScale = 1.3f)
        assertFalse(report.passed)
        val rules = report.violations.map { it.rule }.toSet()
        assertTrue("Expected INDEPENDENT_SCROLL_REQUIRED in $rules", "INDEPENDENT_SCROLL_REQUIRED" in rules)
        assertTrue("Expected BOTTOM_SAFE_PADDING in $rules", "BOTTOM_SAFE_PADDING" in rules)
        assertTrue("Expected NO_FIXED_HEIGHT in $rules", "NO_FIXED_HEIGHT" in rules)
        assertTrue("Expected MIN_ROW_HEIGHT_54DP in $rules", "MIN_ROW_HEIGHT_54DP" in rules)
        assertTrue("Expected TEXT_CLIP_AT_FONT_SCALE in $rules", "TEXT_CLIP_AT_FONT_SCALE" in rules)
        assertTrue("Expected MULTI_LINE_WRAP_REQUIRED in $rules", "MULTI_LINE_WRAP_REQUIRED" in rules)
        assertTrue("Expected LINE_HEIGHT_MULT_RANGE in $rules", "LINE_HEIGHT_MULT_RANGE" in rules)
        assertTrue("Expected MIN_CONTROL_HEIGHT_44DP in $rules", "MIN_CONTROL_HEIGHT_44DP" in rules)
    }

    // ==================== 2. View 1 Overview Tests ====================

    @Test
    fun overviewEnforcesExperienceFirstNoSizeThresholdAndZeroSilentDownload() {
        val prefs = InMemoryPrefStore()
        val gateway = ByokGateway(prefsProvider = { prefs.prefs.value })
        val repo = InMemoryPersonalDictRepository(coreWordCount = 260_000)
        var reclaimCalled = false
        val controller = OverviewSettingsController(
            prefStore = prefs,
            byokGateway = gateway,
            dictRepository = repo,
            memoryReader = { MemoryMonitorSummary(pssMb = 42.5, nativeHeapMb = 18.2) },
            onWorkerReclaim = { reclaimCalled = true },
        )

        val initial = controller.state.value
        assertNull(initial.referenceConfig.modelSizeBlockingThresholdMb)
        assertTrue(initial.zeroSilentDownloadPolicy)
        assertEquals(5, initial.referenceConfig.firstPassP95TargetMs)
        assertEquals(8, initial.referenceConfig.firstPassP99TargetMs)
        assertEquals(15, initial.referenceConfig.rerankP95TargetMs)
        assertEquals(25, initial.referenceConfig.rerankP99TargetMs)
        assertEquals(16, initial.referenceConfig.frameP99TargetMs)
        assertFalse(initial.prefs.floatCapsuleOn)

        // Silent download must be rejected.
        assertFalse(controller.requestOfflinePackDownload("asr", userInitiated = false))
        assertFalse(controller.state.value.offlinePacks.first { it.id == "asr" }.downloading)

        // Explicit user download accepted.
        assertTrue(controller.requestOfflinePackDownload("asr", userInitiated = true))
        assertTrue(controller.state.value.offlinePacks.first { it.id == "asr" }.downloading)

        // Core toggles.
        controller.setLayout(LayoutPref.LOW_CONFLICT_14)
        controller.setSuffixSuggestOn(false)
        controller.setAutoCapsOn(false)
        controller.setSylRailPolicy(SylRailPolicy.ALWAYS_RESERVED)
        controller.setWorkerEnabled(true)
        controller.setDarkMode(true)
        controller.setFloatCapsuleOn(true)
        controller.setHeightTier(KeyboardHeightTier.TALL)
        controller.setOpacity(0.82f)
        controller.setKeyFontScale(1.12f)
        controller.setSoundOn(false)
        controller.setVibrateOn(false)

        val updated = prefs.prefs.value
        assertEquals(LayoutPref.LOW_CONFLICT_14, updated.layout)
        assertFalse(updated.suffixSuggestOn)
        assertFalse(updated.autoCapsOn)
        assertEquals(SylRailPolicy.ALWAYS_RESERVED, updated.sylRailPolicy)
        assertTrue(updated.workerEnabled)
        assertTrue(updated.darkMode)
        assertTrue(updated.floatCapsuleOn)
        assertEquals(KeyboardHeightTier.TALL, updated.heightTier)
        assertEquals(0.82f, updated.opacity, 1e-4f)
        assertEquals(1.12f, updated.keyFontScale, 1e-4f)
        assertFalse(updated.soundOn)
        assertFalse(updated.vibrateOn)

        // Clamping invariants
        controller.setOpacity(0.1f)
        assertEquals(0.6f, prefs.prefs.value.opacity, 1e-4f)
        controller.setKeyFontScale(5.0f)
        assertEquals(1.3f, prefs.prefs.value.keyFontScale, 1e-4f)

        controller.reclaimWorkerNow()
        assertTrue(reclaimCalled)
        assertFalse(prefs.prefs.value.workerEnabled)
    }

    @Test
    fun overviewControllerWithRealRegistryNeverSticksAt10PercentAndSupportsRealDownloadAndRemove() {
        val tempDir = Files.createTempDirectory("typeneo_overview_reg").toFile()
        val server = MockWebServer()
        server.start()
        try {
            val prefs = InMemoryPrefStore()
            val gateway = ByokGateway(
                vault = InMemoryCredentialVault(),
                prefsProvider = { prefs.prefs.value },
                offlinePackReadyProvider = { false },
            )
            val registry = ModelPackRegistry(tempDir)
            val downloader = ModelDownloader(registry)

            // 1. Without configured remote spec, NEVER fake a stuck 10% download!
            val noMirrorCtrl = OverviewSettingsController(
                prefStore = prefs,
                byokGateway = gateway,
                dictRepository = InMemoryPersonalDictRepository(),
                modelPackRegistry = registry,
                modelDownloader = downloader,
                packSpecsById = emptyMap(),
            )
            assertFalse(noMirrorCtrl.state.value.offlinePacks.first { it.id == "asr" }.downloaded)
            assertFalse(noMirrorCtrl.requestOfflinePackDownload("asr", userInitiated = true))
            val asrNoMirror = noMirrorCtrl.state.value.offlinePacks.first { it.id == "asr" }
            assertFalse(asrNoMirror.downloading)
            assertEquals(0, asrNoMirror.progressPercent)
            assertTrue(noMirrorCtrl.state.value.statusMessage.orEmpty().contains("暂未配置"))

            // 2. With a real MockWebServer spec, download -> ready -> remove cleans disk & state.
            val payload = "typeneo-sensevoice-test-payload-v1".toByteArray(Charsets.UTF_8)
            val sha256 = MessageDigest.getInstance("SHA-256")
                .digest(payload)
                .joinToString("") { "%02x".format(it) }
            server.enqueue(MockResponse().setResponseCode(200).setBody(okio.Buffer().write(payload)))
            val spec = ModelPackSpec(
                packId = "asr_test_v1",
                kind = ModelPackKind.OFFLINE_ASR,
                version = "1.0.0",
                downloadUrl = server.url("/asr.bin").toString(),
                fileName = "asr.bin",
                expectedSha256Hex = sha256,
                expectedBytes = payload.size.toLong(),
            )
            val ctrl = OverviewSettingsController(
                prefStore = prefs,
                byokGateway = gateway,
                dictRepository = InMemoryPersonalDictRepository(),
                modelPackRegistry = registry,
                modelDownloader = downloader,
                packSpecsById = mapOf("asr" to spec),
            )
            assertTrue(ctrl.requestOfflinePackDownload("asr", userInitiated = true))
            val dlResult = ctrl.downloadOfflinePack("asr", userInitiated = true)
            assertTrue(dlResult is DownloadResult.Success)
            assertTrue(registry.isKindReady(ModelPackKind.OFFLINE_ASR))
            assertTrue(ctrl.state.value.offlinePacks.first { it.id == "asr" }.downloaded)

            ctrl.removeOfflinePack("asr")
            assertFalse(registry.isKindReady(ModelPackKind.OFFLINE_ASR))
            assertFalse(ctrl.state.value.offlinePacks.first { it.id == "asr" }.downloaded)
        } finally {
            server.shutdown()
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun offlinePacksHaveProsConsAndNeverOverwriteOnlineBindingsOrSilentlyBreakOfflineOnly() {
        val tempDir = Files.createTempDirectory("typeneo_overview_conflict").toFile()
        val server = MockWebServer()
        server.start()
        try {
            val defaults = OverviewUiState.defaultOfflinePacks()
            assertEquals(4, defaults.size)
            assertEquals(listOf("asr", "streaming_asr", "speaker", "slm"), defaults.map { it.id })
            for (pack in defaults) {
                assertTrue("${pack.id} missing roleSummary", pack.roleSummary.isNotBlank())
                assertTrue("${pack.id} missing pros", pack.pros.isNotBlank())
                assertTrue("${pack.id} missing cons", pack.cons.isNotBlank())
            }

            val prefs = InMemoryPrefStore()
            val registry = ModelPackRegistry(tempDir)
            val downloader = ModelDownloader(registry)
            val gateway = ByokGateway(
                vault = InMemoryCredentialVault(),
                prefsProvider = { prefs.prefs.value },
                offlinePackReadyProvider = { scene ->
                    prefs.prefs.value.workerEnabled && when (scene) {
                        AiScene.ONLINE_ASR -> registry.isKindReady(ModelPackKind.OFFLINE_ASR)
                        AiScene.THINK_REWRITE_ASK, AiScene.VOICE_POST_PROCESS ->
                            registry.isKindReady(ModelPackKind.OFFLINE_SLM)
                    }
                },
            )
            gateway.saveProvider(
                gateway.listProviders().first { it.id == "deepseek" },
                rawApiKeyUpdate = "sk-keep-online-binding",
            )
            gateway.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.Provider("deepseek"))
            gateway.bindScene(AiScene.VOICE_POST_PROCESS, RouteBinding.Provider("deepseek"))

            val payload = "offline-asr-pack-content".toByteArray(Charsets.UTF_8)
            val sha256 = MessageDigest.getInstance("SHA-256")
                .digest(payload)
                .joinToString("") { "%02x".format(it) }
            server.enqueue(MockResponse().setResponseCode(200).setBody(okio.Buffer().write(payload)))
            val spec = ModelPackSpec(
                packId = "asr_conflict_test",
                kind = ModelPackKind.OFFLINE_ASR,
                version = "1.0.0",
                downloadUrl = server.url("/asr.bin").toString(),
                fileName = "asr.bin",
                expectedSha256Hex = sha256,
                expectedBytes = payload.size.toLong(),
            )

            val ctrl = OverviewSettingsController(
                prefStore = prefs,
                byokGateway = gateway,
                dictRepository = InMemoryPersonalDictRepository(),
                modelPackRegistry = registry,
                modelDownloader = downloader,
                packSpecsById = mapOf("asr" to spec),
            )

            // Downloading & enabling offline pack must NOT overwrite online Provider bindings
            assertTrue(ctrl.downloadOfflinePack("asr", userInitiated = true) is DownloadResult.Success)
            ctrl.setWorkerEnabled(true)
            assertEquals(RouteBinding.Provider("deepseek"), gateway.getBinding(AiScene.THINK_REWRITE_ASK))
            assertEquals(RouteBinding.Provider("deepseek"), gateway.getBinding(AiScene.VOICE_POST_PROCESS))
            assertNull(ctrl.state.value.offlineRouteConflictNotice)

            // Bind ONLINE_ASR to OfflineOnly while worker is ON and pack is ready -> no conflict notice
            gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.OfflineOnly)
            ctrl.refresh()
            assertNull(ctrl.state.value.offlineRouteConflictNotice)

            // Turning OFF workerEnabled produces conflict notice + warning statusMessage
            ctrl.setWorkerEnabled(false)
            assertNotNull(ctrl.state.value.offlineRouteConflictNotice)
            assertTrue(ctrl.state.value.offlineRouteConflictNotice!!.contains("语音识别"))
            assertTrue(ctrl.state.value.statusMessage.orEmpty().contains("仅离线"))

            // Re-enable worker, then remove pack -> warning statusMessage + conflict notice
            ctrl.setWorkerEnabled(true)
            assertNull(ctrl.state.value.offlineRouteConflictNotice)
            ctrl.removeOfflinePack("asr")
            assertNotNull(ctrl.state.value.offlineRouteConflictNotice)
            assertTrue(ctrl.state.value.statusMessage.orEmpty().contains("仅离线"))
            assertTrue(ctrl.state.value.statusMessage.orEmpty().contains("语音识别"))

            // Resolving conflict externally + refresh() clears stale OfflineOnly warning statusMessage
            gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.SystemNativeAsr)
            ctrl.refresh()
            assertNull(ctrl.state.value.offlineRouteConflictNotice)
            assertNull(ctrl.state.value.statusMessage)

            // reclaimWorkerNow() warns clearly when a scene is bound to OfflineOnly
            gateway.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.OfflineOnly)
            gateway.bindScene(AiScene.VOICE_POST_PROCESS, RouteBinding.OfflineOnly)
            ctrl.reclaimWorkerNow()
            assertFalse(prefs.prefs.value.workerEnabled)
            assertNotNull(ctrl.state.value.offlineRouteConflictNotice)
            assertTrue(ctrl.state.value.statusMessage.orEmpty().contains("仅离线"))
            assertTrue(ctrl.state.value.statusMessage.orEmpty().contains("帮写与问 AI"))
            assertTrue(ctrl.state.value.statusMessage.orEmpty().contains("语音后处理"))

            // Removing "slm" warns for SLM scenes without falsely flagging ONLINE_ASR
            ctrl.setWorkerEnabled(true)
            ctrl.removeOfflinePack("slm")
            assertTrue(ctrl.state.value.statusMessage.orEmpty().contains("帮写与问 AI"))
            assertTrue(ctrl.state.value.statusMessage.orEmpty().contains("语音后处理"))
            assertFalse(ctrl.state.value.statusMessage.orEmpty().contains("语音识别"))

            // Removing "asr" while only SLM scenes are OfflineOnly does NOT falsely mention them
            ctrl.removeOfflinePack("asr")
            assertFalse(ctrl.state.value.statusMessage.orEmpty().contains("仅离线"))

            // Restore online bindings check via separate scene
            gateway.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.Provider("deepseek"))
            gateway.bindScene(AiScene.VOICE_POST_PROCESS, RouteBinding.Provider("deepseek"))
            assertEquals(RouteBinding.Provider("deepseek"), gateway.getBinding(AiScene.THINK_REWRITE_ASK))
            assertEquals(RouteBinding.Provider("deepseek"), gateway.getBinding(AiScene.VOICE_POST_PROCESS))
        } finally {
            server.shutdown()
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun speakerPackDownloadsWithoutAutoEnablingWorkerAndInvokesCleanupOnRemove() {
        val tempDir = Files.createTempDirectory("typeneo_speaker_pack").toFile()
        val server = MockWebServer()
        server.start()
        try {
            val prefs = InMemoryPrefStore()
            assertFalse(prefs.prefs.value.workerEnabled)
            val registry = ModelPackRegistry(tempDir)
            val downloader = ModelDownloader(registry)
            val gateway = ByokGateway(
                vault = InMemoryCredentialVault(),
                prefsProvider = { prefs.prefs.value },
            )
            val payload = "campplus-onnx-fake".toByteArray(Charsets.UTF_8)
            val sha256 = MessageDigest.getInstance("SHA-256")
                .digest(payload)
                .joinToString("") { "%02x".format(it) }
            server.enqueue(MockResponse().setResponseCode(200).setBody(okio.Buffer().write(payload)))
            val spec = ModelPackSpec(
                packId = "3dspeaker_campplus_test",
                kind = ModelPackKind.OFFLINE_SPEAKER_ID,
                version = "1.0",
                downloadUrl = server.url("/campplus.onnx").toString(),
                fileName = "campplus.onnx",
                expectedSha256Hex = sha256,
                expectedBytes = payload.size.toLong(),
            )
            var removedCallbackCount = 0
            val ctrl = OverviewSettingsController(
                prefStore = prefs,
                byokGateway = gateway,
                dictRepository = InMemoryPersonalDictRepository(),
                modelPackRegistry = registry,
                modelDownloader = downloader,
                packSpecsById = mapOf("speaker" to spec),
                onSpeakerPackRemoved = { removedCallbackCount++ },
            )

            // Zero silent download policy blocks non-user initiated download
            assertFalse(ctrl.requestOfflinePackDownload("speaker", userInitiated = false))
            assertTrue(ctrl.downloadOfflinePack("speaker", userInitiated = false) is DownloadResult.Failed)
            assertEquals(0, server.requestCount)

            // User-initiated download succeeds and does NOT force workerEnabled = true
            assertTrue(ctrl.requestOfflinePackDownload("speaker", userInitiated = true))
            val res = ctrl.downloadOfflinePack("speaker", userInitiated = true)
            assertTrue(res is DownloadResult.Success)
            assertFalse("speaker pack must NOT auto-enable workerEnabled", prefs.prefs.value.workerEnabled)
            assertTrue(registry.isKindReady(ModelPackKind.OFFLINE_SPEAKER_ID))
            assertTrue(ctrl.state.value.offlinePacks.first { it.id == "speaker" }.downloaded)

            // Removing speaker pack deletes file and invokes release callback
            ctrl.removeOfflinePack("speaker")
            assertEquals(1, removedCallbackCount)
            assertFalse(registry.isKindReady(ModelPackKind.OFFLINE_SPEAKER_ID))
            assertFalse(ctrl.state.value.offlinePacks.first { it.id == "speaker" }.downloaded)
        } finally {
            server.shutdown()
            tempDir.deleteRecursively()
        }
    }

    // ==================== 3. View 2 BYOK Gateway Tests ====================

    @Test
    fun byokGatewayShowsSelectedVsActualUnbindsToUnconfiguredAndGuardsOfflineOnly() {
        val prefs = InMemoryPrefStore()
        var offlineReady = false
        val gateway = ByokGateway(
            vault = InMemoryCredentialVault(),
            prefsProvider = { prefs.prefs.value },
            offlinePackReadyProvider = { offlineReady },
        )
        val controller = ByokGatewayController(prefStore = prefs, byokGateway = gateway)

        // All 3 scenes start Unconfigured independently.
        val initRoutes = controller.state.value.sceneRoutes
        assertEquals(3, initRoutes.size)
        assertTrue(initRoutes.all { it.selectedBinding == RouteBinding.Unconfigured })
        assertTrue(initRoutes.all { it.actualLabel == "未配置" })
        assertTrue(initRoutes.all { !it.isAvailable })

        // Bind OfflineOnly without offline pack: must show explicit unavailable notice EVEN with autoFallbackOn = true!
        controller.setAutoFallbackOn(true)
        controller.bindScene(AiScene.ONLINE_ASR, RouteBinding.OfflineOnly)
        val offlineRoute = controller.state.value.sceneRoutes.first { it.scene == AiScene.ONLINE_ASR }
        assertEquals(RouteBinding.OfflineOnly, offlineRoute.selectedBinding)
        assertEquals("仅离线 (OfflineOnly)", offlineRoute.selectedLabel)
        assertFalse(offlineRoute.isAvailable)
        assertNotNull(offlineRoute.offlineUnavailableNotice)
        assertEquals(AsrScopeTag.OFFLINE_SENSEVOICE, offlineRoute.actualScope)

        // When cloud provider without ASR is bound and autoFallbackOn = true with offline ready, BOTH selected & actual are shown!
        offlineReady = true
        gateway.saveProvider(
            gateway.listProviders().first { it.id == "antdigital" },
            rawApiKeyUpdate = "sk-test-key",
        )
        controller.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.Provider("antdigital"))
        controller.bindScene(AiScene.ONLINE_ASR, RouteBinding.Provider("antdigital"))
        val asrFallback = controller.state.value.sceneRoutes.first { it.scene == AiScene.ONLINE_ASR }
        assertEquals("蚂蚁数科 DTMaaS", asrFallback.selectedLabel)
        assertTrue(asrFallback.actualLabel.contains("SenseVoice"))
        assertTrue(asrFallback.isFallbackActive)
        assertTrue(asrFallback.reason.contains("autoFallbackOn"))

        // Unbind THINK scene -> explicit Unconfigured, other scenes unaffected.
        controller.unbindScene(AiScene.THINK_REWRITE_ASK)
        val thinkAfter = controller.state.value.sceneRoutes.first { it.scene == AiScene.THINK_REWRITE_ASK }
        assertEquals(RouteBinding.Unconfigured, thinkAfter.selectedBinding)
        assertEquals("未配置", thinkAfter.actualLabel)
        assertEquals(
            RouteBinding.Provider("antdigital"),
            controller.state.value.sceneRoutes.first { it.scene == AiScene.ONLINE_ASR }.selectedBinding,
        )
    }

    // ==================== 4. View 3 Provider Editor & Re-Auth Gate Tests ====================

    @Test
    fun baseUrlChangeBlocksBothProbeAndSaveUntilReauthorized() = runTest {
        val server = MockWebServer()
        server.enqueue(
            MockResponse()
                .addHeader("Content-Type", "text/event-stream")
                .setBody(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n" +
                        "data: {\"choices\":[{\"delta\":{\"content\":\" there\"}}]}\n\n" +
                        "data: [DONE]\n\n",
                ),
        )
        server.start()
        try {
            val newBaseUrl = server.url("/v1").toString().trimEnd('/')
            val gateway = ByokGateway(vault = InMemoryCredentialVault())
            gateway.saveProvider(
                ProviderConfig(
                    id = "custom_1",
                    name = "My Custom",
                    isBuiltinPreset = false,
                    baseUrl = "https://original.example.com/v1",
                    authorizedBaseUrl = "https://original.example.com/v1",
                    credRef = null,
                    chatModelId = "gpt-4o-mini",
                    asrModelId = "whisper-1",
                    presetModels = emptyList(),
                ),
                rawApiKeyUpdate = "sk-secret-123",
            )

            val editor = ProviderEditorController(byokGateway = gateway)
            editor.openProvider("custom_1")
            assertFalse(editor.state.value.requiresEndpointReauth)

            // Modify baseUrl -> re-auth gate MUST activate!
            editor.updateBaseUrl(newBaseUrl)
            assertTrue(editor.state.value.requiresEndpointReauth)

            // Save blocked until confirmed.
            val saveBlocked = editor.requestSave()
            assertTrue(saveBlocked is SaveActionOutcome.ReauthRequired)
            assertEquals(PendingReauthAction.SAVE, (saveBlocked as SaveActionOutcome.ReauthRequired).dialog.pendingAction)
            assertEquals("https://original.example.com/v1", gateway.listProviders().first { it.id == "custom_1" }.baseUrl)

            // Dismiss keeps gate armed.
            editor.dismissEndpointReauth()
            assertNull(editor.state.value.reauthDialog)
            assertTrue(editor.state.value.requiresEndpointReauth)

            // Probe blocked until confirmed (zero requests sent to MockWebServer!).
            val probeBlocked = editor.requestProbe()
            assertTrue(probeBlocked is ProbeActionOutcome.ReauthRequired)
            assertEquals(PendingReauthAction.PROBE, (probeBlocked as ProbeActionOutcome.ReauthRequired).dialog.pendingAction)
            assertEquals(0, server.requestCount)

            // Confirm re-auth -> authorizes endpoint & executes real SSE probe returning itemized report!
            val confirmed = editor.confirmEndpointReauth()
            assertTrue(confirmed is ProbeActionOutcome.Completed)
            val report = (confirmed as ProbeActionOutcome.Completed).report
            assertTrue(report.chatOk)
            assertNotNull(report.streamTtftMs)
            assertNotNull(report.tokPerSec)
            assertTrue(report.asrCapable)
            assertEquals(ProbeErrorKind.NONE, report.errorKind)
            assertEquals(1, server.requestCount)
            assertFalse(editor.state.value.requiresEndpointReauth)

            // Now save succeeds without re-prompting.
            editor.setBindThink(true)
            val saved = editor.requestSave()
            assertTrue(saved is SaveActionOutcome.Saved)
            assertEquals(RouteBinding.Provider("custom_1"), gateway.getBinding(AiScene.THINK_REWRITE_ASK))

            // Delete custom provider destroys credential and unbinds scene to Unconfigured.
            assertTrue(editor.deleteCurrentProvider())
            assertEquals(RouteBinding.Unconfigured, gateway.getBinding(AiScene.THINK_REWRITE_ASK))
            assertTrue(gateway.listProviders().none { it.id == "custom_1" })
        } finally {
            server.shutdown()
        }
    }

    // ==================== 5. View 4 Dict Manager, Separation & .tnbak Tests ====================

    @Test
    fun learningWriteAndPersonalRankingTogglesAreStrictlySeparate() {
        val prefs = InMemoryPrefStore()
        val repo = InMemoryPersonalDictRepository()
        val controller = DictManagerController(
            prefStore = prefs,
            repository = repo,
            backupCoordinator = RecordingBackupCoordinator(),
        )

        assertTrue(controller.state.value.learningWriteOn)
        assertTrue(controller.state.value.personalRankingOn)

        controller.setLearningWriteOn(false)
        assertFalse(controller.state.value.learningWriteOn)
        assertTrue(controller.state.value.personalRankingOn)

        controller.setPersonalRankingOn(false)
        assertFalse(controller.state.value.learningWriteOn)
        assertFalse(controller.state.value.personalRankingOn)

        controller.setLearningWriteOn(true)
        assertTrue(controller.state.value.learningWriteOn)
        assertFalse(controller.state.value.personalRankingOn)
    }

    @Test
    fun dictPaginationCrudShardsAndSafFilterWorkProperly() {
        val prefs = InMemoryPrefStore()
        val unigrams = (1..25).map { UnigramRecord("词$it", freq = it) }
        val bigrams = listOf(BigramRecord("去见", "陈明轩", 3))
        val staging = listOf(StagingRecord("观察词", confirmCount = 1))
        val shards = listOf(
            DictShardItem("core", "核心词库", DictShardKind.CORE, 260_000, "内置", true, true, "CORE"),
            DictShardItem("contacts", "通讯录", DictShardKind.CONTACTS, 120, "本地", true, true, "LOCAL_ONLY"),
            DictShardItem("apps", "应用名", DictShardKind.APPS, 60, "本地", true, true, "LOCAL_ONLY"),
        )
        val repo = InMemoryPersonalDictRepository(
            initialUnigrams = unigrams,
            initialBigrams = bigrams,
            initialStaging = staging,
            initialShards = shards,
        )
        val controller = DictManagerController(
            prefStore = prefs,
            repository = repo,
            backupCoordinator = RecordingBackupCoordinator(),
            pageSize = 10,
        )

        // Pagination
        assertEquals(3, controller.state.value.unigramPage.totalPages)
        assertEquals(10, controller.state.value.unigramPage.items.size)
        controller.nextPage()
        assertEquals(1, controller.state.value.unigramPage.pageIndex)
        controller.prevPage()
        assertEquals(0, controller.state.value.unigramPage.pageIndex)

        // Hygiene blocks pure digits OTP-like entry
        assertFalse(controller.addUnigram("123456"))
        assertTrue(controller.addUnigram("人工智能"))
        assertEquals(26, controller.state.value.unigramCount)
        controller.deleteUnigram("人工智能")
        assertEquals(25, controller.state.value.unigramCount)

        // Bigram CRUD
        controller.selectTab(DictEntryTab.BIGRAMS)
        assertTrue(controller.addBigram("今天", "天气"))
        assertEquals(2, controller.state.value.bigramCount)
        controller.deleteBigram("今天", "天气")
        assertEquals(1, controller.state.value.bigramCount)

        // Staging CRUD
        controller.selectTab(DictEntryTab.STAGING)
        controller.deleteStaging("观察词")
        assertEquals(0, controller.state.value.stagingCount)

        // Independent contacts / apps uninstall
        controller.uninstallLocalShard(DictShardKind.CONTACTS)
        val afterContacts = controller.state.value.shards
        assertFalse(afterContacts.first { it.kind == DictShardKind.CONTACTS }.installed)
        assertTrue(afterContacts.first { it.kind == DictShardKind.APPS }.installed)

        // SAF import filter
        val scel = controller.importExternalDict("tech.scel", 500, "30 KB")
        assertTrue(scel is DictImportCheck.Supported && !scel.isExperimental)
        val yaml = controller.importExternalDict("rime_ice.dict.yaml", 1000, "80 KB")
        assertTrue(yaml is DictImportCheck.Supported && !yaml.isExperimental)
        val txt = controller.importExternalDict("words.txt", 200, "10 KB")
        assertTrue(txt is DictImportCheck.Supported && !txt.isExperimental)
        val csv = controller.importExternalDict("words.csv", 150, "8 KB")
        assertTrue(csv is DictImportCheck.Supported && !csv.isExperimental)
        val bdict = controller.importExternalDict("baidu.bdict", 300, "20 KB")
        assertTrue(bdict is DictImportCheck.Supported && bdict.isExperimental)
        val rejected = controller.importExternalDict("malware.exe", 10, "1 KB")
        assertTrue(rejected is DictImportCheck.Unsupported)
    }

    @Test
    fun tnbakRestoreDefaultsImportTouchCalibToFalseAndForwardsMode() = runTest {
        val prefs = InMemoryPrefStore()
        val repo = InMemoryPersonalDictRepository()
        val recorder = RecordingBackupCoordinator()
        val controller = DictManagerController(
            prefStore = prefs,
            repository = repo,
            backupCoordinator = recorder,
        )

        // Default restore dialog always has importTouchCalib = false
        controller.openRestoreDialog("/tmp/backup.tnbak")
        assertFalse(controller.state.value.backupRestoreDialog.importTouchCalib)
        assertEquals(BackupRestoreMode.MERGE, controller.state.value.backupRestoreDialog.mode)

        // Default restore call passes importTouchCalib = false
        val mergeRes = controller.restoreBackup("/tmp/backup.tnbak", "strong-pass")
        assertTrue(mergeRes is BackupResult.Success)
        assertEquals(BackupRestoreMode.MERGE, recorder.lastMode)
        assertFalse(recorder.lastImportTouchCalib!!)

        // Flip to OVERWRITE + importTouchCalib = true
        controller.setRestoreMode(BackupRestoreMode.OVERWRITE)
        controller.setImportTouchCalib(true)
        val overwriteRes = controller.restoreBackup("/tmp/backup.tnbak", "strong-pass")
        assertTrue(overwriteRes is BackupResult.Success)
        assertEquals(BackupRestoreMode.OVERWRITE, recorder.lastMode)
        assertTrue(recorder.lastImportTouchCalib!!)

        // Re-opening dialog MUST reset importTouchCalib back to false!
        controller.openRestoreDialog()
        assertFalse(controller.state.value.backupRestoreDialog.importTouchCalib)
        assertEquals(BackupRestoreMode.MERGE, controller.state.value.backupRestoreDialog.mode)
    }

    @Test
    fun overviewCancelOfflinePackDownloadResolvesSpecPackIdAndCleansState() {
        val tempDir = Files.createTempDirectory("typeneo_overview_cancel").toFile()
        val server = MockWebServer()
        server.start()
        val exec = java.util.concurrent.Executors.newSingleThreadExecutor()
        try {
            val largePayload = ByteArray(512 * 1024) { 0x5A }
            val sha256 = MessageDigest.getInstance("SHA-256")
                .digest(largePayload)
                .joinToString("") { "%02x".format(it) }
            server.enqueue(
                MockResponse()
                    .setResponseCode(200)
                    .setBody(okio.Buffer().write(largePayload))
                    .throttleBody(8 * 1024, 150, java.util.concurrent.TimeUnit.MILLISECONDS),
            )
            val resolvedSpec = ModelPackSpec(
                packId = "sensevoice_small_int8_2024_07_17",
                kind = ModelPackKind.OFFLINE_ASR,
                version = "2024-07-17",
                downloadUrl = server.url("/model.int8.onnx").toString(),
                fileName = "sensevoice_model.int8.onnx",
                expectedSha256Hex = sha256,
                expectedBytes = largePayload.size.toLong(),
            )
            val prefs = InMemoryPrefStore()
            val registry = ModelPackRegistry(tempDir)
            val downloader = ModelDownloader(registry)
            val gateway = ByokGateway(
                vault = InMemoryCredentialVault(),
                prefsProvider = { prefs.prefs.value },
                offlinePackReadyProvider = { false },
            )
            val ctrl = OverviewSettingsController(
                prefStore = prefs,
                byokGateway = gateway,
                dictRepository = InMemoryPersonalDictRepository(),
                modelPackRegistry = registry,
                modelDownloader = downloader,
                packSpecResolver = { packId -> if (packId == "asr") resolvedSpec else null },
            )

            assertTrue(ctrl.requestOfflinePackDownload("asr", userInitiated = true))
            val startedLatch = java.util.concurrent.CountDownLatch(1)
            val doneLatch = java.util.concurrent.CountDownLatch(1)
            val resultRef = java.util.concurrent.atomic.AtomicReference<DownloadResult>()
            exec.execute {
                startedLatch.countDown()
                resultRef.set(ctrl.downloadOfflinePack("asr", userInitiated = true))
                doneLatch.countDown()
            }
            assertTrue(startedLatch.await(3, java.util.concurrent.TimeUnit.SECONDS))
            val deadline = System.currentTimeMillis() + 3000L
            while (!downloader.isDownloading(resolvedSpec.packId) && System.currentTimeMillis() < deadline) {
                Thread.sleep(20L)
            }
            assertTrue("Expected downloader to track resolved spec.packId", downloader.isDownloading(resolvedSpec.packId))

            ctrl.cancelOfflinePackDownload("asr")
            val afterCancel = ctrl.state.value.offlinePacks.first { it.id == "asr" }
            assertFalse(afterCancel.downloading)
            assertEquals(0, afterCancel.progressPercent)

            assertTrue(doneLatch.await(5, java.util.concurrent.TimeUnit.SECONDS))
            assertTrue("Expected Cancelled, got ${resultRef.get()}", resultRef.get() is DownloadResult.Cancelled)
            val afterJoin = ctrl.state.value.offlinePacks.first { it.id == "asr" }
            assertFalse(afterJoin.downloading)
            assertFalse(afterJoin.downloaded)
            assertEquals(0, afterJoin.progressPercent)
            assertFalse(registry.tempFileFor(resolvedSpec).exists())
            assertFalse(registry.isKindReady(ModelPackKind.OFFLINE_ASR))
        } finally {
            exec.shutdownNow()
            server.shutdown()
            tempDir.deleteRecursively()
        }
    }

    private class RecordingBackupCoordinator : BackupCoordinatorPort {
        var lastMode: BackupRestoreMode? = null
        var lastImportTouchCalib: Boolean? = null

        override suspend fun exportTnbak(passphrase: String, dstPath: String): BackupResult =
            BackupResult.Success(restoreId = null, summary = "exported to $dstPath")

        override suspend fun restoreTnbak(
            srcPath: String,
            passphrase: String,
            mode: BackupRestoreMode,
            importTouchCalib: Boolean,
        ): BackupResult {
            lastMode = mode
            lastImportTouchCalib = importTouchCalib
            return BackupResult.Success(restoreId = "r-1", summary = "restored $mode")
        }

        override fun reconcileOnStartup(): ActiveRestoreRecord? = null
    }

    @Test
    fun byokGatewayExposesDownloadedSenseVoiceInPrimaryAndFallbackAndAutoEnablesWorker() {
        val tempDir = Files.createTempDirectory("typeneo_sensevoice_byok").toFile()
        try {
            val registry = ModelPackRegistry(tempDir)
            val payload = ByteArray(1024) { 0x42 }
            val sha256 = MessageDigest.getInstance("SHA-256")
                .digest(payload)
                .joinToString("") { "%02x".format(it) }
            val spec = ModelPackSpec(
                packId = "sensevoice_small_int8_2024_07_17",
                kind = ModelPackKind.OFFLINE_ASR,
                version = "2024-07-17",
                downloadUrl = "https://example.com/model.int8.onnx",
                fileName = "sensevoice_model.int8.onnx",
                expectedSha256Hex = sha256,
                expectedBytes = payload.size.toLong(),
            )
            val target = File(tempDir, spec.fileName)
            target.writeBytes(payload)
            registry.markPackReady(spec, target, sha256, payload.size.toLong())
            assertTrue(registry.isKindReady(ModelPackKind.OFFLINE_ASR))

            val prefs = InMemoryPrefStore()
            assertFalse(prefs.prefs.value.workerEnabled)
            val gateway = ByokGateway(
                vault = InMemoryCredentialVault(),
                prefsProvider = { prefs.prefs.value },
                offlinePackReadyProvider = {
                    prefs.prefs.value.workerEnabled && registry.isKindReady(ModelPackKind.OFFLINE_ASR)
                },
            )
            val routingStore = com.typeneo.ai.gateway.AiGatewayRoutingStore()
            val controller = ByokGatewayController(
                prefStore = prefs,
                byokGateway = gateway,
                routingStore = routingStore,
                modelPackRegistry = registry,
            )

            assertTrue(controller.state.value.offlineAsrDownloaded)
            assertFalse(controller.state.value.workerEnabled)

            // Binding ONLINE_ASR to OfflineOnly auto-enables workerEnabled and displays SenseVoice-Small INT8.
            controller.bindScene(AiScene.ONLINE_ASR, RouteBinding.OfflineOnly)
            assertTrue(prefs.prefs.value.workerEnabled)
            val asrRoute1 = controller.state.value.sceneRoutes.first { it.scene == AiScene.ONLINE_ASR }
            assertTrue(asrRoute1.isAvailable)
            assertEquals(
                com.typeneo.ai.gateway.AiGatewayRoutingStore.OFFLINE_ASR_MODEL_LABEL,
                asrRoute1.primaryModelId,
            )

            // Turn worker off again and select offline SenseVoice as fallback -> auto-enables workerEnabled.
            prefs.update { it.copy(workerEnabled = false) }
            controller.setFallback(
                AiScene.ONLINE_ASR,
                com.typeneo.ai.gateway.AiGatewayRoutingStore.OFFLINE_ASR_FALLBACK_PROVIDER_ID,
                com.typeneo.ai.gateway.AiGatewayRoutingStore.OFFLINE_ASR_MODEL_LABEL,
            )
            assertTrue(prefs.prefs.value.workerEnabled)
            val asrRoute2 = controller.state.value.sceneRoutes.first { it.scene == AiScene.ONLINE_ASR }
            assertEquals("离线 SenseVoice（端侧已下载）", asrRoute2.fallbackLabel)
            assertEquals(
                com.typeneo.ai.gateway.AiGatewayRoutingStore.OFFLINE_ASR_MODEL_LABEL,
                asrRoute2.fallbackModelId,
            )
            assertTrue(
                com.typeneo.ai.gateway.AiGatewayRoutingStore.isOfflineAsrFallback(
                    routingStore.getFallback(AiScene.ONLINE_ASR),
                ),
            )

            // Reject offline SenseVoice sentinel on non-ASR scenes so chat scenes cannot persist it.
            controller.setFallback(
                AiScene.THINK_REWRITE_ASK,
                com.typeneo.ai.gateway.AiGatewayRoutingStore.OFFLINE_ASR_FALLBACK_PROVIDER_ID,
                com.typeneo.ai.gateway.AiGatewayRoutingStore.OFFLINE_ASR_MODEL_LABEL,
            )
            assertNull(routingStore.getFallback(AiScene.THINK_REWRITE_ASK))
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun overviewDownloadOfflinePackAutoEnablesWorkerOnSuccess() {
        val tempDir = Files.createTempDirectory("typeneo_overview_auto_worker").toFile()
        val server = MockWebServer()
        server.start()
        try {
            val payload = ByteArray(2048) { 0x33 }
            val sha256 = MessageDigest.getInstance("SHA-256")
                .digest(payload)
                .joinToString("") { "%02x".format(it) }
            server.enqueue(
                MockResponse()
                    .setResponseCode(200)
                    .setBody(okio.Buffer().write(payload)),
            )
            val spec = ModelPackSpec(
                packId = "sensevoice_small_int8_2024_07_17",
                kind = ModelPackKind.OFFLINE_ASR,
                version = "2024-07-17",
                downloadUrl = server.url("/model.int8.onnx").toString(),
                fileName = "sensevoice_model.int8.onnx",
                expectedSha256Hex = sha256,
                expectedBytes = payload.size.toLong(),
            )
            val prefs = InMemoryPrefStore()
            assertFalse(prefs.prefs.value.workerEnabled)
            val registry = ModelPackRegistry(tempDir)
            val downloader = ModelDownloader(registry)
            val gateway = ByokGateway(
                vault = InMemoryCredentialVault(),
                prefsProvider = { prefs.prefs.value },
                offlinePackReadyProvider = {
                    prefs.prefs.value.workerEnabled && registry.isKindReady(ModelPackKind.OFFLINE_ASR)
                },
            )
            val ctrl = OverviewSettingsController(
                prefStore = prefs,
                byokGateway = gateway,
                dictRepository = InMemoryPersonalDictRepository(),
                modelPackRegistry = registry,
                modelDownloader = downloader,
                packSpecResolver = { packId -> if (packId == "asr") spec else null },
            )
            val res = ctrl.downloadOfflinePack("asr", userInitiated = true)
            assertTrue(res is DownloadResult.Success)
            assertTrue(prefs.prefs.value.workerEnabled)
            assertTrue(ctrl.state.value.statusMessage.orEmpty().contains("已自动开启独立离线进程"))
        } finally {
            server.shutdown()
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun overviewControllerListsAndMapsStreamingAsrPackAndTriggersReleaseOnRemove() {
        val tempDir = Files.createTempDirectory("typeneo_streaming_pack_ctrl").toFile()
        try {
            val prefs = InMemoryPrefStore()
            val gateway = ByokGateway(
                vault = InMemoryCredentialVault(),
                prefsProvider = { prefs.prefs.value },
            )
            val registry = ModelPackRegistry(tempDir)
            var releaseCalled = 0
            val ctrl = OverviewSettingsController(
                prefStore = prefs,
                byokGateway = gateway,
                dictRepository = InMemoryPersonalDictRepository(),
                modelPackRegistry = registry,
                onStreamingAsrPackRemoved = { releaseCalled++ },
            )

            val pack = ctrl.state.value.offlinePacks.firstOrNull { it.id == "streaming_asr" }
            assertNotNull("streaming_asr pack must be listed", pack)
            assertEquals("实时逐字流式包（Zipformer-14M INT8 · 24 MB）", pack!!.name)
            assertFalse(pack.downloaded)

            val modelFile = File(tempDir, "streaming_zipformer_encoder.int8.onnx").apply { writeBytes(byteArrayOf(1, 2, 3, 4)) }
            registry.markPackReady(
                spec = ModelPackSpec(
                    packId = "zipformer_zh_14m_int8_2023_02_23",
                    kind = ModelPackKind.OFFLINE_STREAMING_ASR,
                    version = "2023-02-23",
                    downloadUrl = "https://example.invalid/enc.onnx",
                    fileName = modelFile.name,
                    expectedSha256Hex = "0".repeat(64),
                ),
                targetFile = modelFile,
                sha256Hex = "0".repeat(64),
                sizeBytes = modelFile.length(),
            )
            ctrl.refresh()
            assertTrue(ctrl.state.value.offlinePacks.first { it.id == "streaming_asr" }.downloaded)

            ctrl.removeOfflinePack("streaming_asr")
            assertFalse(ctrl.state.value.offlinePacks.first { it.id == "streaming_asr" }.downloaded)
            assertEquals(1, releaseCalled)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun voiceSolutionPresetDetectionMissingAndApplyCoverAllFourModes() {
        val tempDir = Files.createTempDirectory("typeneo_voice_solutions").toFile()
        try {
            val prefs = InMemoryPrefStore()
            val gateway = ByokGateway(
                vault = InMemoryCredentialVault(),
                prefsProvider = { prefs.prefs.value },
            )
            gateway.saveProvider(
                ProviderConfig(
                    id = "cloud_asr_test",
                    name = "TestCloudASR",
                    isBuiltinPreset = false,
                    baseUrl = "https://example.invalid/v1",
                    authorizedBaseUrl = "https://example.invalid/v1",
                    credRef = null,
                    chatModelId = "chat-model",
                    asrModelId = "asr-model",
                    presetModels = emptyList(),
                ),
                rawApiKeyUpdate = "sk-test-key",
            )
            val registry = ModelPackRegistry(tempDir)
            val ctrl = OverviewSettingsController(
                prefStore = prefs,
                byokGateway = gateway,
                dictRepository = InMemoryPersonalDictRepository(),
                modelPackRegistry = registry,
            )

            // 1. Default -> SYSTEM_BUILTIN
            assertEquals(VoiceSolutionPreset.SYSTEM_BUILTIN, ctrl.state.value.activeVoiceSolution)
            assertEquals(
                listOf("streaming_asr", "speaker"),
                OverviewSettingsController.requiredPackIdsFor(VoiceSolutionPreset.HYBRID_FLAGSHIP),
            )
            assertEquals(
                listOf("streaming_asr", "asr", "speaker"),
                OverviewSettingsController.requiredPackIdsFor(VoiceSolutionPreset.LOCAL_ALL_IN_ONE),
            )
            assertEquals(
                listOf("streaming_asr", "speaker"),
                OverviewSettingsController.missingPackIdsFor(VoiceSolutionPreset.HYBRID_FLAGSHIP, ctrl.state.value.offlinePacks),
            )

            // 2. Apply HYBRID_FLAGSHIP with no packs yet -> binds cloud ASR + enables worker;
            //    without streaming pack yet, detected mode is CLOUD_LIGHTWEIGHT until pack downloaded.
            ctrl.applyVoiceSolutionPreset(VoiceSolutionPreset.HYBRID_FLAGSHIP)
            assertTrue(prefs.prefs.value.workerEnabled)
            assertEquals(RouteBinding.Provider("cloud_asr_test"), gateway.getBinding(AiScene.ONLINE_ASR))
            assertEquals(VoiceSolutionPreset.CLOUD_LIGHTWEIGHT, ctrl.state.value.activeVoiceSolution)

            // Mark streaming_asr ready -> detected mode flips automatically to HYBRID_FLAGSHIP
            val enc = File(tempDir, "streaming_zipformer_encoder.int8.onnx").apply { writeBytes(byteArrayOf(1, 2)) }
            registry.markPackReady(
                spec = ModelPackSpec(
                    packId = "zipformer_zh_14m_int8_2023_02_23",
                    kind = ModelPackKind.OFFLINE_STREAMING_ASR,
                    version = "2023-02-23",
                    downloadUrl = "https://example.invalid/enc.onnx",
                    fileName = enc.name,
                    expectedSha256Hex = "0".repeat(64),
                ),
                targetFile = enc,
                sha256Hex = "0".repeat(64),
                sizeBytes = enc.length(),
            )
            ctrl.refresh()
            assertEquals(VoiceSolutionPreset.HYBRID_FLAGSHIP, ctrl.state.value.activeVoiceSolution)
            assertEquals(
                listOf("speaker"),
                OverviewSettingsController.missingPackIdsFor(VoiceSolutionPreset.HYBRID_FLAGSHIP, ctrl.state.value.offlinePacks),
            )

            // 3. Apply LOCAL_ALL_IN_ONE -> binds OfflineOnly + workerEnabled
            ctrl.applyVoiceSolutionPreset(VoiceSolutionPreset.LOCAL_ALL_IN_ONE)
            assertTrue(prefs.prefs.value.workerEnabled)
            assertEquals(RouteBinding.OfflineOnly, gateway.getBinding(AiScene.ONLINE_ASR))
            assertEquals(VoiceSolutionPreset.LOCAL_ALL_IN_ONE, ctrl.state.value.activeVoiceSolution)

            // 4. Apply SYSTEM_BUILTIN -> binds SystemAsr
            ctrl.applyVoiceSolutionPreset(VoiceSolutionPreset.SYSTEM_BUILTIN)
            assertEquals(RouteBinding.SystemNativeAsr, gateway.getBinding(AiScene.ONLINE_ASR))
            assertEquals(VoiceSolutionPreset.SYSTEM_BUILTIN, ctrl.state.value.activeVoiceSolution)
        } finally {
            tempDir.deleteRecursively()
        }
    }
}
