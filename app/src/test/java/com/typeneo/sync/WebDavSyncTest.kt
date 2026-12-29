package com.typeneo.sync

import com.typeneo.ai.InMemoryCredentialVault
import com.typeneo.contracts.ActiveRestoreRecord
import com.typeneo.contracts.BackupCoordinatorPort
import com.typeneo.contracts.BackupRestoreMode
import com.typeneo.contracts.BackupResult
import com.typeneo.dict.CustomEnWhitelistStore
import kotlinx.coroutines.test.runTest
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class WebDavSyncTest {
    private class FakeBackupPort : BackupCoordinatorPort {
        override suspend fun exportTnbak(passphrase: String, dstPath: String): BackupResult {
            File(dstPath).writeBytes("ENCRYPTED_TNBAK_PAYLOAD".toByteArray())
            return BackupResult.Success("r1", "ok")
        }

        override suspend fun restoreTnbak(
            srcPath: String,
            passphrase: String,
            mode: BackupRestoreMode,
            importTouchCalib: Boolean,
        ): BackupResult = BackupResult.Success("r2", "ok")

        override fun reconcileOnStartup(): ActiveRestoreRecord? = null
    }

    @Test
    fun sidecarRoundTripsAndRejectsWrongPassphrase() {
        val plain = """{"custom_en_whitelist_json":"DeepSeek"}""".toByteArray(Charsets.UTF_8)
        val sealed = WebDavSyncManager.sealSidecar(plain, "pass-1234")
        assertFalse(String(sealed, Charsets.ISO_8859_1).contains("DeepSeek"))
        assertArrayEquals(plain, WebDavSyncManager.openSidecar(sealed, "pass-1234"))

        var threw = false
        try {
            WebDavSyncManager.openSidecar(sealed, "wrong-pass")
        } catch (_: Exception) {
            threw = true
        }
        assertTrue(threw)
    }

    @Test
    fun enforcesHttpsByDefaultAndPerformsEncryptedUploadDownload() = runTest {
        val server = MockWebServer()
        server.start()
        val tmpDir = File(System.getProperty("java.io.tmpdir"), "typeneo_dav_test_${System.nanoTime()}").apply { mkdirs() }
        try {
            val vault = InMemoryCredentialVault()
            val enStore = CustomEnWhitelistStore(File(tmpDir, "custom_en.json")).apply { addWord("DeepSeek") }
            val mgr = WebDavSyncManager(
                vault = vault,
                backupPort = FakeBackupPort(),
                tempDir = File(tmpDir, "tmp"),
                knownVoicesFile = null,
                customEnStore = enStore,
                sceneOverridesExporter = { """{"com.termux":"CODE_TERMINAL"}""" },
                statusFile = File(tmpDir, "status.json"),
            )
            val baseUrl = server.url("/dav").toString().trimEnd('/')

            // Plain HTTP blocked unless explicitly allowed
            val blocked = mgr.testConnection(WebDavCredentials(baseUrl, "u", "p", "secret", allowInsecureHttp = false))
            assertTrue(blocked is WebDavSyncManager.SyncOpResult.Err)

            // Upload flow with allowInsecureHttp = true (MockWebServer)
            server.enqueue(MockResponse().setResponseCode(207)) // PROPFIND
            server.enqueue(MockResponse().setResponseCode(201)) // MKCOL
            server.enqueue(MockResponse().setResponseCode(201)) // PUT .tnbak
            server.enqueue(MockResponse().setResponseCode(201)) // PUT sidecar

            val creds = WebDavCredentials(baseUrl, "user", "app-pass", "e2e-passphrase", allowInsecureHttp = true)
            assertTrue(mgr.testConnection(creds) is WebDavSyncManager.SyncOpResult.Ok)
            assertTrue(mgr.uploadNow(creds) is WebDavSyncManager.SyncOpResult.Ok)

            val propReq = server.takeRequest()
            assertEquals("PROPFIND", propReq.method)
            assertTrue(propReq.getHeader("Authorization")!!.startsWith("Basic "))

            val mkcolReq = server.takeRequest()
            assertEquals("MKCOL", mkcolReq.method)

            val putMain = server.takeRequest()
            assertEquals("PUT", putMain.method)

            val putSidecar = server.takeRequest()
            assertEquals("PUT", putSidecar.method)
            val uploadedSidecar = putSidecar.body.readByteArray()
            // ZERO plaintext leaves device!
            assertFalse(String(uploadedSidecar, Charsets.ISO_8859_1).contains("DeepSeek"))
            assertFalse(String(uploadedSidecar, Charsets.ISO_8859_1).contains("com.termux"))

            // Download & merge flow (into a receiver with existing known_voices + custom EN + scene overrides)
            val kvFile = File(tmpDir, "known_voices_index.tsv").apply {
                writeText("v1\t本地张三\n", Charsets.UTF_8)
            }
            val mergedScenes = mutableListOf<String>()
            val receiverEnStore = CustomEnWhitelistStore(File(tmpDir, "receiver_en.json")).apply {
                addWord("API")
            }
            val receiverMgr = WebDavSyncManager(
                vault = vault,
                backupPort = FakeBackupPort(),
                tempDir = File(tmpDir, "tmp2"),
                knownVoicesFile = kvFile,
                customEnStore = receiverEnStore,
                sceneOverridesMerger = { mergedScenes.add(it) },
                statusFile = File(tmpDir, "status2.json"),
            )
            val sidecarWithVoices = WebDavSyncManager.sealSidecar(
                """{"schema_version":1,"known_voices_json":"v1\t远端覆盖应忽略\nv2\t远端李四\n","custom_en_whitelist_json":"{\"schema_version\":1,\"words\":[\"DeepSeek\",\"API\"]}","per_app_scene_overrides_json":"{\"com.termux\":\"CODE_TERMINAL\"}"}"""
                    .toByteArray(Charsets.UTF_8),
                "e2e-passphrase",
            )
            server.enqueue(MockResponse().setResponseCode(200).setBody("ENCRYPTED_TNBAK_PAYLOAD"))
            server.enqueue(MockResponse().setResponseCode(200).setBody(okio.Buffer().write(sidecarWithVoices)))
            assertTrue(receiverMgr.downloadAndMergeNow(creds) is WebDavSyncManager.SyncOpResult.Ok)
            val kvLines = kvFile.readLines(Charsets.UTF_8).filter { it.isNotBlank() }
            assertEquals(listOf("v1\t本地张三", "v2\t远端李四"), kvLines)
            assertTrue(receiverEnStore.words.value.containsAll(listOf("API", "DeepSeek")))
            assertEquals(listOf("""{"com.termux":"CODE_TERMINAL"}"""), mergedScenes)

            // Also verify original mgr round-trip
            server.enqueue(MockResponse().setResponseCode(200).setBody("ENCRYPTED_TNBAK_PAYLOAD"))
            server.enqueue(MockResponse().setResponseCode(200).setBody(okio.Buffer().write(uploadedSidecar)))
            assertTrue(mgr.downloadAndMergeNow(creds) is WebDavSyncManager.SyncOpResult.Ok)
        } finally {
            server.shutdown()
            tmpDir.deleteRecursively()
        }
    }
}
