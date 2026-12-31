package com.typeneo.ai

import com.typeneo.ai.gateway.AiGatewayRoutingStore
import com.typeneo.ai.gateway.SceneModelTarget
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RouteBinding
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.Base64

class AiConfigCryptoPortabilityTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private fun buildRichSourceState(): Triple<ByokGateway, AiGatewayRoutingStore, InMemoryCredentialVault> {
        val vault = InMemoryCredentialVault()
        val gateway = ByokGateway(vault = vault)
        val routing = AiGatewayRoutingStore()

        // Doubao single key
        val doubao = gateway.getProvider("doubao_asr")!!
        gateway.saveProvider(doubao, rawApiKeyUpdate = "doubao-single-secret-token-987654")

        // iFlytek 3-part credential (appId:apiKey:apiSecret)
        val xfyun = gateway.getProvider("xfyun_asr")!!
        gateway.saveProvider(xfyun, rawApiKeyUpdate = "xfAppId123:xfApiKey456:xfApiSecret789")

        // Builtin with key
        val deepseek = gateway.getProvider("deepseek")!!
        gateway.saveProvider(
            deepseek.copy(chatModelId = "deepseek-reasoner"),
            rawApiKeyUpdate = "sk-deepseek-plain-canary-11223344",
        )

        // Custom provider (authorized)
        gateway.saveProvider(
            ProviderConfig(
                id = "custom_relay",
                name = "My Relay Gateway",
                isBuiltinPreset = false,
                baseUrl = "https://relay.example.com/v1",
                authorizedBaseUrl = "https://relay.example.com/v1",
                credRef = null,
                chatModelId = "claude-3-7-sonnet",
                asrModelId = "whisper-large-v3",
                presetModels = listOf("claude-3-7-sonnet", "gpt-4.1"),
            ),
            rawApiKeyUpdate = "sk-custom-relay-secret-55667788",
        )

        gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.Provider("xfyun_asr"))
        gateway.bindScene(AiScene.VOICE_POST_PROCESS, RouteBinding.Provider("deepseek"))
        gateway.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.Provider("custom_relay"))

        routing.setPrimaryModelOverride(AiScene.VOICE_POST_PROCESS, "deepseek-chat")
        routing.setPrimaryModelOverride(AiScene.THINK_REWRITE_ASK, "claude-3-7-sonnet")
        routing.setFallback(AiScene.ONLINE_ASR, SceneModelTarget("doubao_asr", "seed-asr-realtime"))
        routing.setFallback(AiScene.THINK_REWRITE_ASK, SceneModelTarget("deepseek", "deepseek-chat"))
        routing.setAskAiEffort("high")

        return Triple(gateway, routing, vault)
    }

    @Test
    fun fullRoundTripWithDefaultIterationsAndZeroPlaintextLeak() {
        val (srcGateway, srcRouting, _) = buildRichSourceState()
        val bundle = AiConfigCryptoPortability.exportBundle(
            byokGateway = srcGateway,
            routingStore = srcRouting,
            appVersion = "1.0.0",
            exportedAtEpochMs = 1767150000000L,
        )

        val encryptedBytes = AiConfigCryptoPortability.encrypt(
            bundle = bundle,
            password = "StrongPassword#2026",
            // Explicitly exercise default 210,000 PBKDF2 iterations
        ).getOrThrow()

        val wireText = String(encryptedBytes, Charsets.UTF_8)
        assertTrue(wireText.startsWith(AiConfigCryptoPortability.MAGIC_HEADER))
        assertTrue(wireText.contains("\"iterations\":210000"))

        // Exported bytes MUST contain ZERO plaintext API keys
        val secretCanaries = listOf(
            "doubao-single-secret-token-987654",
            "xfAppId123:xfApiKey456:xfApiSecret789",
            "xfApiSecret789",
            "sk-deepseek-plain-canary-11223344",
            "sk-custom-relay-secret-55667788",
        )
        secretCanaries.forEach { canary ->
            assertFalse("Plaintext secret leaked in .tnaicfg: $canary", wireText.contains(canary))
        }

        val decrypted = AiConfigCryptoPortability.decryptAndPreview(
            bytes = encryptedBytes,
            password = "StrongPassword#2026",
        ).getOrThrow()

        // Preview MUST NEVER expose raw API keys
        val previewStr = decrypted.preview.toString()
        secretCanaries.forEach { canary ->
            assertFalse("Plaintext secret leaked in preview: $canary", previewStr.contains(canary))
        }
        assertEquals(4, decrypted.preview.providerCount)
        assertEquals(4, decrypted.preview.credentialCount)
        assertEquals(1, decrypted.preview.customProviderCount)
        assertEquals(3, decrypted.preview.sceneBindingCount)
        assertEquals(2, decrypted.preview.routingOverrideCount)
        assertEquals(2, decrypted.preview.fallbackCount)
        assertEquals("high", decrypted.preview.askAiEffort)

        // Apply to a clean target gateway & routing store
        val dstGateway = ByokGateway(vault = InMemoryCredentialVault())
        val dstRouting = AiGatewayRoutingStore()
        val summary = AiConfigCryptoPortability.applyImport(
            bundle = decrypted.bundle,
            byokGateway = dstGateway,
            routingStore = dstRouting,
            mode = AiConfigImportMode.MERGE,
        )
        assertEquals(4, summary.providersImported)
        assertEquals(4, summary.credentialsImported)
        assertEquals(3, summary.scenesBound)
        assertEquals(2, summary.overridesApplied)
        assertEquals(2, summary.fallbacksApplied)

        // Verify lossless credential restoration (re-encrypted into target vault)
        assertEquals("doubao-single-secret-token-987654", dstGateway.exportSecretFor("doubao_asr"))
        assertEquals("xfAppId123:xfApiKey456:xfApiSecret789", dstGateway.exportSecretFor("xfyun_asr"))
        assertEquals("sk-deepseek-plain-canary-11223344", dstGateway.exportSecretFor("deepseek"))
        assertEquals("sk-custom-relay-secret-55667788", dstGateway.exportSecretFor("custom_relay"))

        // Verify custom provider details + authorization state
        val importedCustom = dstGateway.getProvider("custom_relay")
        assertNotNull(importedCustom)
        assertFalse(importedCustom!!.isBuiltinPreset)
        assertEquals("https://relay.example.com/v1", importedCustom.baseUrl)
        assertEquals("https://relay.example.com/v1", importedCustom.authorizedBaseUrl)
        assertFalse(importedCustom.requiresEndpointReauth)
        assertEquals(listOf("claude-3-7-sonnet", "gpt-4.1"), importedCustom.presetModels)
        assertEquals("whisper-large-v3", importedCustom.asrModelId)

        // Verify bindings & routing
        assertEquals(RouteBinding.Provider("xfyun_asr"), dstGateway.getBinding(AiScene.ONLINE_ASR))
        assertEquals(RouteBinding.Provider("deepseek"), dstGateway.getBinding(AiScene.VOICE_POST_PROCESS))
        assertEquals(RouteBinding.Provider("custom_relay"), dstGateway.getBinding(AiScene.THINK_REWRITE_ASK))
        assertEquals("deepseek-chat", dstRouting.getPrimaryModelOverride(AiScene.VOICE_POST_PROCESS))
        assertEquals("claude-3-7-sonnet", dstRouting.getPrimaryModelOverride(AiScene.THINK_REWRITE_ASK))
        assertEquals(SceneModelTarget("doubao_asr", "seed-asr-realtime"), dstRouting.getFallback(AiScene.ONLINE_ASR))
        assertEquals(SceneModelTarget("deepseek", "deepseek-chat"), dstRouting.getFallback(AiScene.THINK_REWRITE_ASK))
        assertEquals("high", dstRouting.askAiEffort())
    }

    @Test
    fun wrongPasswordAndShortPasswordFail() {
        val (srcGateway, srcRouting, _) = buildRichSourceState()
        val bundle = AiConfigCryptoPortability.exportBundle(srcGateway, srcRouting, "1.0.0")

        assertTrue(AiConfigCryptoPortability.encrypt(bundle, "12345", iterations = 10_000).isFailure)

        val encrypted = AiConfigCryptoPortability.encrypt(bundle, "correct-pwd", iterations = 10_000).getOrThrow()
        assertTrue(AiConfigCryptoPortability.decryptAndPreview(encrypted, "wrong-pwd").isFailure)
        assertTrue(AiConfigCryptoPortability.decryptAndPreview(encrypted, "12345").isFailure)
    }

    @Test
    fun tamperedCiphertextHeaderAadAndMagicFail() {
        val (srcGateway, srcRouting, _) = buildRichSourceState()
        val bundle = AiConfigCryptoPortability.exportBundle(srcGateway, srcRouting, "1.0.0")
        val encrypted = AiConfigCryptoPortability.encrypt(bundle, "good-password", iterations = 10_000).getOrThrow()
        val text = String(encrypted, Charsets.UTF_8)

        // 1. Tamper ciphertext
        val parts = text.removePrefix(AiConfigCryptoPortability.MAGIC_HEADER).split("\n", limit = 2)
        val header = parts[0]
        val ctBytes = Base64.getDecoder().decode(parts[1])
        ctBytes[0] = (ctBytes[0].toInt() xor 0xFF).toByte()
        val tamperedCt = (AiConfigCryptoPortability.MAGIC_HEADER + header + "\n" + Base64.getEncoder().encodeToString(ctBytes))
            .toByteArray(Charsets.UTF_8)
        assertTrue(AiConfigCryptoPortability.decryptAndPreview(tamperedCt, "good-password").isFailure)

        // 2. Tamper header JSON (AAD mismatch even with valid JSON structure)
        val tamperedHeader = header.replace("\"iterations\":10000", "\"iterations\":10001")
        val tamperedAad = (AiConfigCryptoPortability.MAGIC_HEADER + tamperedHeader + "\n" + parts[1])
            .toByteArray(Charsets.UTF_8)
        assertTrue(AiConfigCryptoPortability.decryptAndPreview(tamperedAad, "good-password").isFailure)

        // 3. Tamper magic prefix
        val badMagic = text.replaceFirst("TNAICFG1", "TNBAK001").toByteArray(Charsets.UTF_8)
        assertTrue(AiConfigCryptoPortability.decryptAndPreview(badMagic, "good-password").isFailure)
    }

    @Test
    fun mergePreservesUnrelatedTargetStateWhileOverwriteReplacesIt() {
        val (srcGateway, srcRouting, _) = buildRichSourceState()
        val bundle = AiConfigCryptoPortability.exportBundle(srcGateway, srcRouting, "1.0.0")

        // Prepare target with existing custom provider, builtin key, and routing override
        fun createTarget(): Pair<ByokGateway, AiGatewayRoutingStore> {
            val gw = ByokGateway(vault = InMemoryCredentialVault())
            val rs = AiGatewayRoutingStore()
            gw.saveProvider(
                ProviderConfig(
                    id = "target_only",
                    name = "Target Only",
                    isBuiltinPreset = false,
                    baseUrl = "https://target.example.com/v1",
                    authorizedBaseUrl = "https://target.example.com/v1",
                    credRef = null,
                    chatModelId = "target-model",
                    asrModelId = null,
                    presetModels = listOf("target-model"),
                ),
                rawApiKeyUpdate = "sk-target-only-key",
            )
            gw.saveProvider(gw.getProvider("zhipu")!!, rawApiKeyUpdate = "sk-target-zhipu-key")
            rs.setPrimaryModelOverride(AiScene.ONLINE_ASR, "old-asr-override")
            return gw to rs
        }

        // MERGE keeps target_only, zhipu key, and unrelated override
        val (mergeGw, mergeRs) = createTarget()
        AiConfigCryptoPortability.applyImport(bundle, mergeGw, mergeRs, AiConfigImportMode.MERGE)
        assertNotNull(mergeGw.getProvider("target_only"))
        assertEquals("sk-target-only-key", mergeGw.exportSecretFor("target_only"))
        assertEquals("sk-target-zhipu-key", mergeGw.exportSecretFor("zhipu"))
        assertEquals("old-asr-override", mergeRs.getPrimaryModelOverride(AiScene.ONLINE_ASR))
        assertEquals("sk-custom-relay-secret-55667788", mergeGw.exportSecretFor("custom_relay"))

        // OVERWRITE removes target_only, clears zhipu key, clears old override
        val (overGw, overRs) = createTarget()
        AiConfigCryptoPortability.applyImport(bundle, overGw, overRs, AiConfigImportMode.OVERWRITE)
        assertNull(overGw.getProvider("target_only"))
        assertNull(overGw.exportSecretFor("zhipu"))
        assertNull(overRs.getPrimaryModelOverride(AiScene.ONLINE_ASR))
        assertEquals("sk-custom-relay-secret-55667788", overGw.exportSecretFor("custom_relay"))
        assertEquals(RouteBinding.Provider("xfyun_asr"), overGw.getBinding(AiScene.ONLINE_ASR))
    }

    @Test
    fun unauthorizedEndpointInBundleStaysUnauthorizedOnImport() {
        val srcGw = ByokGateway(vault = InMemoryCredentialVault())
        val srcRs = AiGatewayRoutingStore()
        srcGw.saveProvider(
            ProviderConfig(
                id = "custom_reauth",
                name = "Reauth Needed",
                isBuiltinPreset = false,
                baseUrl = "https://new-endpoint.example.com/v1",
                authorizedBaseUrl = null,
                credRef = null,
                chatModelId = "m1",
                asrModelId = null,
                presetModels = listOf("m1"),
            ),
            rawApiKeyUpdate = "sk-reauth-test-key",
        )
        val bundle = AiConfigCryptoPortability.exportBundle(srcGw, srcRs, "1.0.0")
        val dstGw = ByokGateway(vault = InMemoryCredentialVault())
        AiConfigCryptoPortability.applyImport(bundle, dstGw, AiGatewayRoutingStore(), AiConfigImportMode.MERGE)
        val restored = dstGw.getProvider("custom_reauth")!!
        assertNull(restored.authorizedBaseUrl)
        assertTrue(restored.requiresEndpointReauth)
    }

    @Test
    fun writeTempExportFileCleansOldExports() {
        val cacheDir = tempFolder.newFolder("cache")
        val first = AiConfigCryptoPortability.writeTempExportFile(cacheDir, "one".toByteArray(), "old.tnaicfg")
        assertTrue(first.isFile)
        val second = AiConfigCryptoPortability.writeTempExportFile(cacheDir, "two".toByteArray(), "new.tnaicfg")
        assertFalse(first.exists())
        assertTrue(second.isFile)
        assertEquals(File(cacheDir, "exports/new.tnaicfg").canonicalPath, second.canonicalPath)
    }

    @Test
    fun lineWrappedBase64CiphertextDecryptsAndOversizedFileFails() {
        val (srcGateway, srcRouting, _) = buildRichSourceState()
        val bundle = AiConfigCryptoPortability.exportBundle(srcGateway, srcRouting, "1.0.0")
        val encrypted = AiConfigCryptoPortability.encrypt(bundle, "wrap-password", iterations = 10_000).getOrThrow()
        val text = String(encrypted, Charsets.UTF_8)
        val parts = text.removePrefix(AiConfigCryptoPortability.MAGIC_HEADER).split("\n", limit = 2)
        val wrappedCt = parts[1].chunked(64).joinToString("\r\n")
        val wrappedBytes = (AiConfigCryptoPortability.MAGIC_HEADER + parts[0] + "\n" + wrappedCt)
            .toByteArray(Charsets.UTF_8)
        val decrypted = AiConfigCryptoPortability.decryptAndPreview(wrappedBytes, "wrap-password").getOrThrow()
        assertEquals(4, decrypted.preview.providerCount)

        val oversized = ByteArray(AiConfigCryptoPortability.MAX_FILE_SIZE_BYTES + 1)
        assertTrue(AiConfigCryptoPortability.decryptAndPreview(oversized, "wrap-password").isFailure)
    }

    @Test
    fun overwriteRemovesUnknownBuiltinPrunesCachedModelsAndDropsDanglingBinding() {
        val dstGw = ByokGateway(vault = InMemoryCredentialVault())
        val dstRs = AiGatewayRoutingStore()

        // Seed an unknown provider flagged isBuiltinPreset = true (e.g. from a newer app version)
        dstGw.restoreProviderForImport(
            config = ProviderConfig(
                id = "future_builtin_xyz",
                name = "Future Builtin",
                isBuiltinPreset = true,
                baseUrl = "https://future.example.com/v1",
                authorizedBaseUrl = "https://future.example.com/v1",
                credRef = null,
                chatModelId = "future-1",
                asrModelId = null,
                presetModels = listOf("future-1"),
            ),
            rawApiKey = "sk-future-key",
            overwriteMissingKey = true,
        )
        dstRs.cacheFetchedModels(
            "future_builtin_xyz",
            listOf(
                com.typeneo.ai.gateway.ModelOption(
                    id = "future-1",
                    displayName = "Future 1",
                    providerId = "future_builtin_xyz",
                    capability = com.typeneo.ai.gateway.ModelCapability.CHAT,
                ),
            ),
        )
        assertEquals(1, dstRs.cachedModelCount("future_builtin_xyz"))

        val bundle = AiConfigBundle(
            schemaVersion = 1,
            exportedAtEpochMs = 1L,
            appVersion = "1.0.0",
            providers = emptyList(),
            bindings = mapOf(AiScene.ONLINE_ASR to RouteBinding.Provider("nonexistent_provider_id")),
            routing = ExportedAiRouting(),
        )
        AiConfigCryptoPortability.applyImport(bundle, dstGw, dstRs, AiConfigImportMode.OVERWRITE)

        assertNull(dstGw.getProvider("future_builtin_xyz"))
        assertNull(dstGw.exportSecretFor("future_builtin_xyz"))
        assertEquals(0, dstRs.cachedModelCount("future_builtin_xyz"))
        assertEquals(RouteBinding.Unconfigured, dstGw.getBinding(AiScene.ONLINE_ASR))
    }
}
