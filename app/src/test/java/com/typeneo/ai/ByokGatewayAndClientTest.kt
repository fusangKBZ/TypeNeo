package com.typeneo.ai

import com.typeneo.contracts.AiActionTxn
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RedactionRuleKind
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.ScopedRead
import com.typeneo.contracts.TypeNeoPrefs
import kotlinx.coroutines.runBlocking
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

class ByokGatewayAndClientTest {

    private lateinit var server: MockWebServer
    private lateinit var vault: InMemoryCredentialVault
    private lateinit var revocationStore: InMemoryLegacyRevocationStore
    private lateinit var sanitizer: PrivacySanitizer

    @Before
    fun setUp() {
        server = MockWebServer()
        server.start()
        vault = InMemoryCredentialVault()
        revocationStore = InMemoryLegacyRevocationStore()
        sanitizer = PrivacySanitizer()
    }

    @After
    fun tearDown() {
        server.shutdown()
    }

    private fun baseUrl(): String = server.url("/v1").toString().trimEnd('/')

    @Test
    fun builtinPresetsContainAllFourProviders() {
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        val ids = gateway.listProviders().map { it.id }.toSet()
        assertEquals(setOf("deepseek", "doubao", "zhipu", "minimax"), ids)
        assertTrue(gateway.listProviders().all { it.isBuiltinPreset })
        assertEquals(RouteBinding.Unconfigured, gateway.getBinding(AiScene.THINK_REWRITE_ASK))
        assertEquals(RouteBinding.Unconfigured, gateway.getBinding(AiScene.VOICE_POST_PROCESS))
        assertEquals(RouteBinding.Unconfigured, gateway.getBinding(AiScene.ONLINE_ASR))
    }

    @Test
    fun probeProviderStreamsSseAndReportsTtftAndTokPerSec() = runBlocking {
        val sseBody = buildString {
            append("data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n")
            append("data: {\"choices\":[{\"delta\":{\"content\":\"lo \"}}]}\n\n")
            append("data: {\"choices\":[{\"delta\":{\"content\":\"world\"}}]}\n\n")
            append("data: [DONE]\n\n")
        }
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .setHeader("Content-Type", "text/event-stream; charset=utf-8")
                .setBody(sseBody),
        )

        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        val url = baseUrl()
        gateway.saveProvider(
            ProviderConfig(
                id = "custom-1",
                name = "TestProvider",
                isBuiltinPreset = false,
                baseUrl = url,
                authorizedBaseUrl = url,
                credRef = null,
                chatModelId = "test-chat",
                asrModelId = "test-asr",
                presetModels = listOf("test-chat"),
            ),
            rawApiKeyUpdate = "sk-test-1234567890abcdef",
        )

        val report = gateway.probeProvider("custom-1")
        assertTrue("Expected chatOk=true, got $report", report.chatOk)
        assertEquals(ProbeErrorKind.NONE, report.errorKind)
        assertNotNull(report.streamTtftMs)
        assertTrue(report.streamTtftMs!! >= 0L)
        assertNotNull(report.tokPerSec)
        assertTrue(report.tokPerSec!! > 0.0)
        assertTrue(report.asrCapable)

        val req = server.takeRequest(2, TimeUnit.SECONDS)
        assertNotNull(req)
        assertEquals("/v1/chat/completions", req!!.path)
        assertEquals("Bearer sk-test-1234567890abcdef", req.getHeader("Authorization"))
    }

    @Test
    fun probeProviderMapsAuthFailure() = runBlocking {
        server.enqueue(MockResponse().setResponseCode(401).setBody("{\"error\":\"unauthorized\"}"))
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        val url = baseUrl()
        gateway.saveProvider(
            ProviderConfig(
                id = "auth-fail",
                name = "AuthFail",
                isBuiltinPreset = false,
                baseUrl = url,
                authorizedBaseUrl = url,
                credRef = null,
                chatModelId = "m",
                asrModelId = null,
                presetModels = emptyList(),
            ),
            rawApiKeyUpdate = "sk-bad-1234567890abcdef",
        )
        val report = gateway.probeProvider("auth-fail")
        assertFalse(report.chatOk)
        assertEquals(ProbeErrorKind.AUTH_FAILED, report.errorKind)
        assertFalse(report.asrCapable)
    }

    @Test
    fun changingBaseUrlBlocksBothProbeAndLiveCallsUntilReauthorized() = runBlocking {
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        val client = AiTextClient(gateway = gateway, sanitizer = sanitizer)
        val oldUrl = baseUrl()
        val newUrl = server.url("/v2").toString().trimEnd('/')

        gateway.saveProvider(
            ProviderConfig(
                id = "reauth-p",
                name = "ReauthProvider",
                isBuiltinPreset = false,
                baseUrl = oldUrl,
                authorizedBaseUrl = oldUrl,
                credRef = null,
                chatModelId = "chat-m",
                asrModelId = null,
                presetModels = listOf("chat-m"),
            ),
            rawApiKeyUpdate = "sk-live-1234567890abcdef",
        )
        gateway.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.Provider("reauth-p"))

        // Change baseUrl (even passing stale authorizedBaseUrl) -> must clear authorizedBaseUrl!
        val existing = gateway.getProvider("reauth-p")!!
        gateway.saveProvider(existing.copy(baseUrl = newUrl), rawApiKeyUpdate = null)
        val updated = gateway.getProvider("reauth-p")!!
        assertNull(updated.authorizedBaseUrl)
        assertTrue(updated.requiresEndpointReauth)

        // 1. probeProvider MUST fail with ENDPOINT_REAUTH_REQUIRED and send ZERO HTTP requests.
        val probeReport = gateway.probeProvider("reauth-p")
        assertFalse(probeReport.chatOk)
        assertEquals(ProbeErrorKind.ENDPOINT_REAUTH_REQUIRED, probeReport.errorKind)
        assertEquals(0, server.requestCount)

        // 2. streamRewrite MUST fail with ENDPOINT_REAUTH_REQUIRED and send ZERO HTTP requests.
        val rewriteErr = AtomicReference<ProbeErrorKind>()
        val rewriteLatch = CountDownLatch(1)
        client.streamRewrite(
            txn = makeTxn(1L, "你好"),
            styleId = "formal",
            onDelta = { _, _ -> },
            onComplete = { _, _ -> rewriteLatch.countDown() },
            onError = { _, kind, _ ->
                rewriteErr.set(kind)
                rewriteLatch.countDown()
            },
        )
        assertTrue(rewriteLatch.await(2, TimeUnit.SECONDS))
        assertEquals(ProbeErrorKind.ENDPOINT_REAUTH_REQUIRED, rewriteErr.get())
        assertEquals(0, server.requestCount)

        // 3. streamAsk MUST fail with ENDPOINT_REAUTH_REQUIRED and send ZERO HTTP requests.
        val askErr = AtomicReference<ProbeErrorKind>()
        val askLatch = CountDownLatch(1)
        client.streamAsk(
            txn = makeTxn(2L, "问题"),
            historyPairs = emptyList(),
            onDelta = { _, _ -> },
            onComplete = { _, _ -> askLatch.countDown() },
            onError = { _, kind, _ ->
                askErr.set(kind)
                askLatch.countDown()
            },
        )
        assertTrue(askLatch.await(2, TimeUnit.SECONDS))
        assertEquals(ProbeErrorKind.ENDPOINT_REAUTH_REQUIRED, askErr.get())
        assertEquals(0, server.requestCount)

        // 4. After authorizeEndpointChange -> BOTH probe and live stream succeed!
        gateway.authorizeEndpointChange("reauth-p", newUrl)
        assertFalse(gateway.getProvider("reauth-p")!!.requiresEndpointReauth)

        val okSse = "data: {\"choices\":[{\"delta\":{\"content\":\"OK\"}}]}\n\ndata: [DONE]\n\n"
        server.enqueue(MockResponse().setResponseCode(200).setHeader("Content-Type", "text/event-stream").setBody(okSse))
        server.enqueue(MockResponse().setResponseCode(200).setHeader("Content-Type", "text/event-stream").setBody(okSse))

        val probeAfter = gateway.probeProvider("reauth-p")
        assertTrue(probeAfter.chatOk)
        assertEquals(ProbeErrorKind.NONE, probeAfter.errorKind)

        val completed = AtomicReference<String>()
        val liveLatch = CountDownLatch(1)
        client.streamRewrite(
            txn = makeTxn(3L, "你好"),
            styleId = "casual",
            onDelta = { _, _ -> },
            onComplete = { _, full ->
                completed.set(full)
                liveLatch.countDown()
            },
            onError = { _, _, _ -> liveLatch.countDown() },
        )
        assertTrue(liveLatch.await(2, TimeUnit.SECONDS))
        assertEquals("OK", completed.get())
        assertEquals(2, server.requestCount)
    }

    @Test
    fun deleteProviderDestroysCredRefAndResetsBoundScenesToUnconfigured() {
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        val url = baseUrl()
        gateway.saveProvider(
            ProviderConfig(
                id = "del-p",
                name = "DeleteMe",
                isBuiltinPreset = false,
                baseUrl = url,
                authorizedBaseUrl = url,
                credRef = null,
                chatModelId = "m",
                asrModelId = "a",
                presetModels = emptyList(),
            ),
            rawApiKeyUpdate = "sk-secret-1234567890abcdef",
        )
        val credRef = gateway.getProvider("del-p")!!.credRef!!
        assertTrue(vault.contains(credRef))

        gateway.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.Provider("del-p"))
        gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.Provider("del-p"))
        gateway.bindScene(AiScene.VOICE_POST_PROCESS, RouteBinding.OfflineOnly)

        gateway.deleteProvider("del-p")

        assertNull(gateway.getProvider("del-p"))
        assertFalse("credRef must be destroyed in vault", vault.contains(credRef))
        assertNull(vault.getSecret(credRef))
        assertTrue(revocationStore.isRevoked("del-p"))
        assertEquals(RouteBinding.Unconfigured, gateway.getBinding(AiScene.THINK_REWRITE_ASK))
        assertEquals(RouteBinding.Unconfigured, gateway.getBinding(AiScene.ONLINE_ASR))
        // Unrelated scene binding remains independent & untouched
        assertEquals(RouteBinding.OfflineOnly, gateway.getBinding(AiScene.VOICE_POST_PROCESS))
    }

    @Test
    fun offlineOnlyNeverSilentlyCrossesToCloudOrSystemEvenWithAutoFallbackOn() {
        val gateway = ByokGateway(
            vault = vault,
            prefsProvider = { TypeNeoPrefs(autoFallbackOn = true) },
            offlinePackReadyProvider = { false },
            legacyRevocationStore = revocationStore,
        )
        val url = baseUrl()
        gateway.saveProvider(
            ProviderConfig(
                id = "cloud-p",
                name = "Cloud",
                isBuiltinPreset = false,
                baseUrl = url,
                authorizedBaseUrl = url,
                credRef = null,
                chatModelId = "m",
                asrModelId = "a",
                presetModels = emptyList(),
            ),
            rawApiKeyUpdate = "sk-cloud-1234567890abcdef",
        )
        gateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.OfflineOnly)
        gateway.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.OfflineOnly)

        val asrRoute = gateway.resolveEffectiveRoute(AiScene.ONLINE_ASR)
        assertEquals(RouteBinding.OfflineOnly, asrRoute.selected)
        assertEquals(AsrScopeTag.OFFLINE_SENSEVOICE, asrRoute.actualScope)
        assertFalse(asrRoute.isAvailable)

        val textRoute = gateway.resolveEffectiveRoute(AiScene.THINK_REWRITE_ASK)
        assertEquals(RouteBinding.OfflineOnly, textRoute.selected)
        assertNull(textRoute.actualScope)
        assertFalse(textRoute.isAvailable)

        // Live client must also NOT hit MockWebServer when bound to OfflineOnly
        val client = AiTextClient(gateway = gateway, sanitizer = sanitizer)
        val errRef = AtomicReference<ProbeErrorKind>()
        val latch = CountDownLatch(1)
        client.streamAsk(
            txn = makeTxn(99L, "hello"),
            historyPairs = emptyList(),
            onDelta = { _, _ -> },
            onComplete = { _, _ -> latch.countDown() },
            onError = { _, kind, _ ->
                errRef.set(kind)
                latch.countDown()
            },
        )
        assertTrue(latch.await(2, TimeUnit.SECONDS))
        assertEquals(ProbeErrorKind.NETWORK_UNREACHABLE, errRef.get())
        assertEquals(0, server.requestCount)
    }

    @Test
    fun streamAskSanitizesOutboundPromptAndHistoryBeforeHttpSend() {
        val sse = "data: {\"choices\":[{\"delta\":{\"content\":\"收到\"}}]}\n\ndata: [DONE]\n\n"
        server.enqueue(MockResponse().setResponseCode(200).setHeader("Content-Type", "text/event-stream").setBody(sse))

        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        val url = baseUrl()
        gateway.saveProvider(
            ProviderConfig(
                id = "san-p",
                name = "San",
                isBuiltinPreset = false,
                baseUrl = url,
                authorizedBaseUrl = url,
                credRef = null,
                chatModelId = "m",
                asrModelId = null,
                presetModels = emptyList(),
            ),
            rawApiKeyUpdate = "sk-auth-1234567890abcdef",
        )
        gateway.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.Provider("san-p"))

        val client = AiTextClient(
            gateway = gateway,
            sanitizer = sanitizer,
            enabledOptionalRulesProvider = { setOf(RedactionRuleKind.EMAIL) },
        )

        val latch = CountDownLatch(1)
        val fullRef = AtomicReference<String>()
        client.streamAsk(
            txn = makeTxn(7L, "我的手机是13800138000，密钥sk-leak1234567890abcdef"),
            historyPairs = listOf("邮箱alice@example.com" to "好的"),
            onDelta = { _, _ -> },
            onComplete = { _, full ->
                fullRef.set(full)
                latch.countDown()
            },
            onError = { _, _, _ -> latch.countDown() },
        )
        assertTrue(latch.await(2, TimeUnit.SECONDS))
        assertEquals("收到", fullRef.get())

        val sentBody = server.takeRequest(2, TimeUnit.SECONDS)!!.body.readUtf8()
        assertFalse("Raw phone must never leave device", sentBody.contains("13800138000"))
        assertFalse("Raw api key must never leave device", sentBody.contains("sk-leak1234567890abcdef"))
        assertFalse("Raw email must never leave device", sentBody.contains("alice@example.com"))
        assertTrue(sentBody.contains("[PHONE_1]"))
        assertTrue(sentBody.contains("[API_KEY_1]"))
        assertTrue(sentBody.contains("[EMAIL_1]"))
    }

    @Test
    fun migrateLegacyCredentialStoresSecretAndRecordsMarker() {
        val gateway = ByokGateway(vault = vault, legacyRevocationStore = revocationStore)
        val ref = gateway.migrateLegacyCredential("deepseek", "sk-legacy-1234567890abcdef")
        assertEquals("sk-legacy-1234567890abcdef", vault.getSecret(ref))
        assertEquals(ref, gateway.getProvider("deepseek")!!.credRef)
    }

    private fun makeTxn(id: Long, rawText: String): AiActionTxn {
        val payload = sanitizer.sanitize(rawText, setOf(RedactionRuleKind.EMAIL))
        return AiActionTxn(
            aiTxnId = id,
            target = InputTarget.HOST_EDITOR,
            sessionId = 1L,
            conversationId = 10L,
            editVersion = 1L,
            policyRev = 1L,
            readScope = ScopedRead.FullText(rawText, 123L),
            sanitizedRequest = payload,
        )
    }
}
