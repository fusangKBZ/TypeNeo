package com.typeneo.settings

import com.typeneo.ai.AiTextClient
import com.typeneo.ai.ByokGateway
import com.typeneo.ai.PrivacySanitizer
import com.typeneo.contracts.AiActionTxn
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.SanitizedPayload
import com.typeneo.contracts.ScopedRead
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

class RewriteStyleStoreTest {

    @Test
    fun seedsSixBuiltinsAndSupportsCustomCrud() {
        val store = InMemoryRewriteStyleStore()
        val initial = store.listAll()
        assertEquals(6, initial.size)
        assertTrue(initial.all { it.enabled && it.isBuiltin })
        assertEquals(listOf("polish", "short", "formal", "eq", "cont", "en"), initial.map { it.id })

        val added = store.addCustom("小红书风", "用轻松活泼、带emoji的种草口吻改写")
        assertNotNull(added)
        added!!
        assertFalse(added.isBuiltin)
        assertTrue(added.enabled)
        assertEquals(7, store.listAll().size)

        assertTrue(store.update(added.id, "种草风", "用真诚简洁的测评口吻改写"))
        assertEquals("种草风", store.findById(added.id)?.label)
        assertEquals("用真诚简洁的测评口吻改写", store.findById(added.id)?.promptInstruction)

        // Builtin cannot be deleted, only disabled
        assertFalse(store.deleteCustom("polish"))
        assertTrue(store.setEnabled("polish", false))
        assertFalse(store.listEnabled().any { it.id == "polish" })

        // Custom can be deleted
        assertTrue(store.deleteCustom(added.id))
        assertNull(store.findById(added.id))

        store.resetDefaults()
        assertEquals(6, store.listAll().size)
        assertTrue(store.listAll().all { it.enabled && it.isBuiltin })
    }

    @Test
    fun preventsDisablingLastEnabledStyle() {
        val store = InMemoryRewriteStyleStore()
        val ids = store.listAll().map { it.id }
        for (i in 0 until ids.size - 1) {
            assertTrue(store.setEnabled(ids[i], false))
        }
        assertEquals(1, store.listEnabled().size)
        assertFalse(store.setEnabled(ids.last(), false))
        assertEquals(1, store.listEnabled().size)
    }

    @Test
    fun fileStorePersistsAcrossReload() {
        val dir = Files.createTempDirectory("typeneo_style_test").toFile()
        try {
            val file = File(dir, "rewrite_styles.json")
            val writer = FileRewriteStyleStore(file)
            val custom = writer.addCustom("会议纪要", "提炼关键结论、待办与责任人")!!
            writer.setEnabled("short", false)

            val reader = FileRewriteStyleStore(file)
            assertEquals(7, reader.listAll().size)
            assertFalse(reader.findById("short")!!.enabled)
            val loaded = reader.findById(custom.id)
            assertNotNull(loaded)
            assertEquals("会议纪要", loaded!!.label)
            assertEquals("提炼关键结论、待办与责任人", loaded.promptInstruction)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun aiTextClientInjectsCustomPromptInstructionIntoSystemPrompt() {
        val capturedBody = AtomicReference<String>()
        val clientHttp = OkHttpClient.Builder()
            .addInterceptor { chain ->
                val req = chain.request()
                val buf = okio.Buffer()
                req.body?.writeTo(buf)
                capturedBody.set(buf.readUtf8())
                val body = JSONObject()
                    .put(
                        "choices",
                        org.json.JSONArray().put(
                            JSONObject().put("message", JSONObject().put("content", "改写完成")),
                        ),
                    )
                    .toString()
                    .toResponseBody("application/json".toMediaType())
                Response.Builder()
                    .request(req)
                    .protocol(Protocol.HTTP_1_1)
                    .code(200)
                    .message("OK")
                    .body(body)
                    .build()
            }
            .build()

        val gateway = ByokGateway()
        val provider = ProviderConfig(
            id = "test_p",
            name = "Test",
            isBuiltinPreset = false,
            baseUrl = "https://example.com/v1",
            authorizedBaseUrl = "https://example.com/v1",
            chatModelId = "gpt-test",
            credRef = null,
            asrModelId = null,
            presetModels = emptyList(),
        )
        gateway.saveProvider(provider, rawApiKeyUpdate = "sk-test-123456")
        gateway.bindScene(AiScene.THINK_REWRITE_ASK, RouteBinding.Provider("test_p"))

        val styleStore = InMemoryRewriteStyleStore()
        val custom = styleStore.addCustom("极简要点", "用三条编号短句总结核心要点")!!

        val aiClient = AiTextClient(
            gateway = gateway,
            sanitizer = PrivacySanitizer(),
            httpClient = clientHttp,
            rewritePromptResolver = { id -> styleStore.findById(id)?.promptInstruction },
        )

        val latch = CountDownLatch(1)
        var completed = ""
        val errRef = AtomicReference<ProbeErrorKind?>()
        val txn = AiActionTxn(
            aiTxnId = 42L,
            target = InputTarget.HOST_EDITOR,
            sessionId = 1L,
            conversationId = null,
            editVersion = 1L,
            policyRev = 1L,
            readScope = ScopedRead.Unreadable("test"),
            sanitizedRequest = SanitizedPayload(
                sanitizedText = "明天上午十点开项目复盘会",
                redactions = emptyList(),
                disclaimer = "",
            ),
        )

        aiClient.streamRewrite(
            txn = txn,
            styleId = custom.id,
            onDelta = { _, _ -> },
            onComplete = { _, full ->
                completed = full
                latch.countDown()
            },
            onError = { _, kind, _ ->
                errRef.set(kind)
                latch.countDown()
            },
        )

        assertTrue(latch.await(5, TimeUnit.SECONDS))
        assertNull(errRef.get())
        assertEquals("改写完成", completed)
        val payload = JSONObject(capturedBody.get())
        val systemMsg = payload.getJSONArray("messages").getJSONObject(0).getString("content")
        assertTrue("Expected custom instruction in system prompt: $systemMsg", systemMsg.contains("用三条编号短句总结核心要点"))
    }

    @Test
    fun supportsMoveByMoveToTopReorderAndPersistsOrderAcrossReload() {
        val dir = Files.createTempDirectory("typeneo_style_order_test").toFile()
        try {
            val file = File(dir, "rewrite_styles.json")
            val store = FileRewriteStyleStore(file)
            val custom = store.addCustom("职场精炼", "用简洁干练的职场表达重写")!!

            // Boundary checks
            assertFalse(store.moveBy("polish", -1))
            assertFalse(store.moveToTop("polish"))
            assertFalse(store.moveBy(custom.id, +1))
            assertFalse(store.moveBy(custom.id, 0))

            // Move custom style to #1 (top)
            assertTrue(store.moveToTop(custom.id))
            assertEquals(custom.id, store.listAll().first().id)
            assertEquals(custom.id, store.listEnabled().first().id)

            // Move down by 1 -> index 1
            assertTrue(store.moveBy(custom.id, +1))
            assertEquals(listOf("polish", custom.id), store.listAll().take(2).map { it.id })

            // Move back up by 1 -> index 0
            assertTrue(store.moveBy(custom.id, -1))
            assertEquals(custom.id, store.listAll().first().id)

            // Reload from disk preserves exact order
            val reloaded = FileRewriteStyleStore(file)
            assertEquals(store.listAll().map { it.id }, reloaded.listAll().map { it.id })

            // Explicit reorder places listed IDs first and preserves remaining relative order
            assertTrue(reloaded.reorder(listOf("en", custom.id)))
            assertEquals(
                listOf("en", custom.id, "polish", "short", "formal", "eq", "cont"),
                reloaded.listAll().map { it.id },
            )
            // Idempotent reorder returns false
            assertFalse(reloaded.reorder(listOf("en", custom.id, "polish", "short", "formal", "eq", "cont")))
        } finally {
            dir.deleteRecursively()
        }
    }
}
