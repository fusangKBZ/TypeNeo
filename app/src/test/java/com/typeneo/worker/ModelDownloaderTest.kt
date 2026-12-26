package com.typeneo.worker

import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okio.Buffer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

class ModelDownloaderTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun zeroSilentDownloadRejectsNonUserInitiatedAndMakesNoNetworkRequests() {
        val server = MockWebServer()
        server.start()
        try {
            val modelsDir = tempFolder.newFolder("models-silent")
            val registry = ModelPackRegistry(modelsDir)
            val downloader = ModelDownloader(registry)
            val spec = ModelPackSpec(
                packId = "sensevoice-test",
                kind = ModelPackKind.OFFLINE_ASR,
                version = "1.0.0",
                downloadUrl = server.url("/model.bin").toString(),
                fileName = "sensevoice.bin",
                expectedSha256Hex = ModelDownloader.sha256Hex("hello".toByteArray()),
            )

            assertFalse(registry.isPackReady(spec))
            assertFalse(registry.isKindReady(ModelPackKind.OFFLINE_ASR))

            val res = downloader.downloadPack(spec, userInitiated = false)
            assertTrue(res is DownloadResult.Failed)
            assertTrue((res as DownloadResult.Failed).reason.startsWith("USER_INITIATION_REQUIRED"))
            assertEquals(0, server.requestCount)
            assertFalse(registry.targetFileFor(spec).exists())
            assertFalse(registry.tempFileFor(spec).exists())
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun downloadVerifiesSha256ReportsProgressRenamesAtomicallyAndEnablesManifestBackend() {
        val server = MockWebServer()
        server.start()
        try {
            val payload = ByteArray(1024 * 64) { (it * 31 and 0xFF).toByte() }
            val expectedSha = ModelDownloader.sha256Hex(payload)
            server.enqueue(
                MockResponse()
                    .setResponseCode(200)
                    .setBody(Buffer().write(payload)),
            )

            val modelsDir = tempFolder.newFolder("models-ok")
            val registry = ModelPackRegistry(modelsDir)
            val downloader = ModelDownloader(registry)
            val spec = ModelPackSpec(
                packId = "sensevoice-int8",
                kind = ModelPackKind.OFFLINE_ASR,
                version = "1.2.3",
                downloadUrl = server.url("/sensevoice.onnx").toString(),
                fileName = "sensevoice.onnx",
                expectedSha256Hex = expectedSha,
                expectedBytes = payload.size.toLong(),
            )

            val delegateCreated = AtomicInteger(0)
            val backend = ManifestCheckedAsrBackend(
                registry = registry,
                spec = spec,
                delegateFactory = { modelFile ->
                    delegateCreated.incrementAndGet()
                    object : WorkerAsrBackend {
                        override val isReady: Boolean = modelFile.isFile
                        override fun finalizeSession(
                            voiceTxnId: Long,
                            captureId: Long,
                            pcmBytes: ByteArray,
                            hotwords: List<String>,
                            droppedFramesAck: Long,
                        ): String = "loaded:${modelFile.name}:${pcmBytes.size}"
                    }
                },
            )

            // Before download: gracefully unavailable, zero delegate instantiation.
            assertFalse(backend.isReady)
            assertEquals(0, delegateCreated.get())

            val progressCalls = AtomicInteger(0)
            var lastDownloaded = -1L
            val result = downloader.downloadPack(
                spec = spec,
                userInitiated = true,
                listener = { _, downloaded, total ->
                    progressCalls.incrementAndGet()
                    lastDownloaded = downloaded
                    assertEquals(payload.size.toLong(), total)
                },
            )

            assertTrue(result is DownloadResult.Success)
            val success = result as DownloadResult.Success
            assertEquals(expectedSha, success.sha256Hex)
            assertEquals(payload.size.toLong(), success.sizeBytes)
            assertTrue(progressCalls.get() >= 1)
            assertEquals(payload.size.toLong(), lastDownloaded)
            assertFalse("Temp file must be renamed away", registry.tempFileFor(spec).exists())
            assertTrue(registry.targetFileFor(spec).isFile)
            assertTrue(registry.isPackReady(spec))
            assertTrue(registry.isKindReady(ModelPackKind.OFFLINE_ASR))
            assertNotNull(registry.getReadyPackFile(spec))

            // After download: ManifestCheckedAsrBackend reports ready and runs delegate.
            assertTrue(backend.isReady)
            assertEquals("loaded:sensevoice.onnx:4", backend.finalizeSession(1L, 2L, byteArrayOf(1, 2, 3, 4), emptyList(), 0L))
            assertEquals(1, delegateCreated.get())

            // Delete pack: flips back to unavailable cleanly.
            backend.release()
            assertTrue(registry.deletePack(spec))
            assertFalse(registry.isPackReady(spec))
            assertFalse(backend.isReady)
            assertNull(registry.getReadyPackFile(spec))
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun downloadFailsAndDeletesTempFileOnSha256MismatchOrSizeMismatch() {
        val server = MockWebServer()
        server.start()
        try {
            val modelsDir = tempFolder.newFolder("models-bad-hash")
            val registry = ModelPackRegistry(modelsDir)
            val downloader = ModelDownloader(registry)

            server.enqueue(MockResponse().setResponseCode(200).setBody("corrupted-payload"))
            val badShaSpec = ModelPackSpec(
                packId = "bad-sha",
                kind = ModelPackKind.OFFLINE_ASR,
                version = "1.0.0",
                downloadUrl = server.url("/bad.bin").toString(),
                fileName = "bad.bin",
                expectedSha256Hex = ModelDownloader.sha256Hex("expected-payload".toByteArray()),
            )
            val res1 = downloader.downloadPack(badShaSpec, userInitiated = true)
            assertTrue(res1 is DownloadResult.Failed)
            assertTrue((res1 as DownloadResult.Failed).reason.startsWith("SHA256_MISMATCH"))
            assertFalse(registry.tempFileFor(badShaSpec).exists())
            assertFalse(registry.targetFileFor(badShaSpec).exists())
            assertFalse(registry.isPackReady(badShaSpec))

            val body = "short"
            server.enqueue(MockResponse().setResponseCode(200).setBody(body))
            val badSizeSpec = ModelPackSpec(
                packId = "bad-size",
                kind = ModelPackKind.OFFLINE_SLM,
                version = "1.0.0",
                downloadUrl = server.url("/short.bin").toString(),
                fileName = "short.bin",
                expectedSha256Hex = ModelDownloader.sha256Hex(body.toByteArray()),
                expectedBytes = 999L,
            )
            val res2 = downloader.downloadPack(badSizeSpec, userInitiated = true)
            assertTrue(res2 is DownloadResult.Failed)
            assertTrue((res2 as DownloadResult.Failed).reason.startsWith("SIZE_MISMATCH"))
            assertFalse(registry.tempFileFor(badSizeSpec).exists())
            assertFalse(registry.targetFileFor(badSizeSpec).exists())
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun downloadCancelStopsTransferDeletesTempAndReturnsCancelled() {
        val server = MockWebServer()
        server.start()
        try {
            val largePayload = ByteArray(512 * 1024) { 0x42 }
            server.enqueue(
                MockResponse()
                    .setResponseCode(200)
                    .setBody(Buffer().write(largePayload))
                    .throttleBody(8 * 1024, 150, TimeUnit.MILLISECONDS),
            )

            val modelsDir = tempFolder.newFolder("models-cancel")
            val registry = ModelPackRegistry(modelsDir)
            val downloader = ModelDownloader(registry)
            val spec = ModelPackSpec(
                packId = "cancel-pack",
                kind = ModelPackKind.OFFLINE_ASR,
                version = "1.0.0",
                downloadUrl = server.url("/slow.bin").toString(),
                fileName = "slow.bin",
                expectedSha256Hex = ModelDownloader.sha256Hex(largePayload),
            )

            val startedLatch = CountDownLatch(1)
            val doneLatch = CountDownLatch(1)
            val resultRef = AtomicReference<DownloadResult>()
            val exec = Executors.newSingleThreadExecutor()
            exec.execute {
                val res = downloader.downloadPack(
                    spec = spec,
                    userInitiated = true,
                    listener = { _, downloaded, _ ->
                        if (downloaded > 0L) startedLatch.countDown()
                    },
                )
                resultRef.set(res)
                doneLatch.countDown()
            }

            assertTrue(startedLatch.await(3, TimeUnit.SECONDS))
            assertTrue(downloader.cancel("cancel-pack"))
            assertTrue(doneLatch.await(5, TimeUnit.SECONDS))
            assertTrue("Expected Cancelled, got ${resultRef.get()}", resultRef.get() is DownloadResult.Cancelled)
            assertFalse(registry.tempFileFor(spec).exists())
            assertFalse(registry.targetFileFor(spec).exists())
            assertFalse(registry.isPackReady(spec))
            exec.shutdownNow()
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun rejectsPathTraversalAndMalformedSha256() {
        val registry = ModelPackRegistry(tempFolder.newFolder("models-invalid"))
        val downloader = ModelDownloader(registry)

        val traversal = ModelPackSpec(
            packId = "evil",
            kind = ModelPackKind.OFFLINE_ASR,
            version = "1.0",
            downloadUrl = "https://example.invalid/m.bin",
            fileName = "../evil.bin",
            expectedSha256Hex = ModelDownloader.sha256Hex("a".toByteArray()),
        )
        assertTrue(downloader.downloadPack(traversal, userInitiated = true) is DownloadResult.Failed)

        val badHash = traversal.copy(fileName = "ok.bin", expectedSha256Hex = "not-a-sha256")
        assertTrue(downloader.downloadPack(badHash, userInitiated = true) is DownloadResult.Failed)
    }
}
