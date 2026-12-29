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

    @Test
    fun multiFilePackDownloadsVerifiesBothChecksMissingCompanionAndCleansUpOnDelete() {
        val server = MockWebServer()
        server.start()
        try {
            val tokensBytes = "token-0\ntoken-1\ntoken-2\n".toByteArray(Charsets.UTF_8)
            val modelBytes = ByteArray(1024 * 32) { ((it * 17) and 0xFF).toByte() }
            val tokensSha = ModelDownloader.sha256Hex(tokensBytes)
            val modelSha = ModelDownloader.sha256Hex(modelBytes)

            // Companion file downloaded first, primary second.
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(tokensBytes)))
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(modelBytes)))

            val modelsDir = tempFolder.newFolder("models-multifile")
            val registry = ModelPackRegistry(modelsDir)
            val downloader = ModelDownloader(registry)

            val spec = ModelPackSpec(
                packId = "sensevoice-multi-test",
                kind = ModelPackKind.OFFLINE_ASR,
                version = "2024-07-17",
                downloadUrl = server.url("/model.int8.onnx").toString(),
                fileName = "sensevoice_model.int8.onnx",
                expectedSha256Hex = modelSha,
                expectedBytes = modelBytes.size.toLong(),
                companionFiles = listOf(
                    ModelPackCompanionFile(
                        fileName = "sensevoice_tokens.txt",
                        downloadUrl = server.url("/tokens.txt").toString(),
                        expectedSha256Hex = tokensSha,
                        expectedBytes = tokensBytes.size.toLong(),
                    ),
                ),
            )

            val totalExpected = (tokensBytes.size + modelBytes.size).toLong()
            var lastDownloaded = -1L
            var sawTotal = -1L
            val result = downloader.downloadPack(spec, userInitiated = true) { _, done, total ->
                assertTrue("Progress must be monotonic", done >= lastDownloaded)
                lastDownloaded = done
                sawTotal = total
            }

            assertTrue("Expected Success, got $result", result is DownloadResult.Success)
            assertEquals(totalExpected, sawTotal)
            assertEquals(totalExpected, lastDownloaded)
            assertTrue(registry.isPackReady(spec))
            assertTrue(registry.isKindReady(ModelPackKind.OFFLINE_ASR))
            assertNotNull(registry.getReadyPackFile(spec))

            val tokensFile = java.io.File(modelsDir, "sensevoice_tokens.txt")
            val modelFile = java.io.File(modelsDir, "sensevoice_model.int8.onnx")
            assertTrue(tokensFile.isFile)
            assertTrue(modelFile.isFile)
            assertFalse(java.io.File(modelsDir, "sensevoice_tokens.txt.tmp").exists())
            assertFalse(java.io.File(modelsDir, "sensevoice_model.int8.onnx.tmp").exists())

            // Removing companion file must invalidate both isKindReady and getReadyPackFile.
            assertTrue(tokensFile.delete())
            assertFalse(registry.isKindReady(ModelPackKind.OFFLINE_ASR))
            assertFalse(registry.isPackReady(spec))
            assertNull(registry.getReadyPackFile(spec))

            // deletePacksByKind must delete remaining primary payload and metadata.
            assertEquals(1, registry.deletePacksByKind(ModelPackKind.OFFLINE_ASR))
            assertFalse(modelFile.exists())
            assertFalse(registry.metadataFileFor(spec).exists())

            // Re-download and verify deletePacksByKind cleans BOTH files when both exist.
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(tokensBytes)))
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(modelBytes)))
            assertTrue(downloader.downloadPack(spec, userInitiated = true) is DownloadResult.Success)
            assertTrue(tokensFile.isFile && modelFile.isFile)
            assertEquals(1, registry.deletePacksByKind(ModelPackKind.OFFLINE_ASR))
            assertFalse(tokensFile.exists())
            assertFalse(modelFile.exists())
            assertFalse(registry.metadataFileFor(spec).exists())
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun mirrorFallbackSwitchesAutomaticallyOn503And404() {
        val server = MockWebServer()
        server.start()
        try {
            val tokensBytes = "ok-tokens".toByteArray(Charsets.UTF_8)
            val modelBytes = "ok-model-payload-bytes".toByteArray(Charsets.UTF_8)

            // Companion: mirror1 -> 503, mirror2 -> 200
            server.enqueue(MockResponse().setResponseCode(503).setBody("Service Unavailable"))
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(tokensBytes)))
            // Primary: mirror1 -> 404, mirror2 -> 200
            server.enqueue(MockResponse().setResponseCode(404).setBody("Not Found"))
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(modelBytes)))

            val modelsDir = tempFolder.newFolder("models-mirror")
            val registry = ModelPackRegistry(modelsDir)
            val downloader = ModelDownloader(registry)

            val spec = ModelPackSpec(
                packId = "sensevoice-mirror-test",
                kind = ModelPackKind.OFFLINE_ASR,
                version = "2024-07-17",
                downloadUrl = server.url("/m1/model.int8.onnx").toString(),
                fallbackUrls = listOf(server.url("/m2/model.int8.onnx").toString()),
                fileName = "sensevoice_model.int8.onnx",
                expectedSha256Hex = ModelDownloader.sha256Hex(modelBytes),
                expectedBytes = modelBytes.size.toLong(),
                companionFiles = listOf(
                    ModelPackCompanionFile(
                        fileName = "sensevoice_tokens.txt",
                        downloadUrl = server.url("/m1/tokens.txt").toString(),
                        fallbackUrls = listOf(server.url("/m2/tokens.txt").toString()),
                        expectedSha256Hex = ModelDownloader.sha256Hex(tokensBytes),
                        expectedBytes = tokensBytes.size.toLong(),
                    ),
                ),
            )

            val res = downloader.downloadPack(spec, userInitiated = true)
            assertTrue("Expected Success via fallback mirror, got $res", res is DownloadResult.Success)
            assertEquals(4, server.requestCount)
            assertEquals("/m1/tokens.txt", server.takeRequest().path)
            assertEquals("/m2/tokens.txt", server.takeRequest().path)
            assertEquals("/m1/model.int8.onnx", server.takeRequest().path)
            assertEquals("/m2/model.int8.onnx", server.takeRequest().path)
            assertTrue(registry.isPackReady(spec))
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun offlineModelCatalogBuildsSenseVoiceSpecWithCustomMirrorFirstAndVerifiedChecksums() {
        val defaultSpec = OfflineModelCatalog.senseVoiceAsrSpec()
        assertEquals("sensevoice_small_int8_2024_07_17", defaultSpec.packId)
        assertEquals("2024-07-17", defaultSpec.version)
        assertEquals("sensevoice_model.int8.onnx", defaultSpec.fileName)
        assertEquals("c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51", defaultSpec.normalizedSha256)
        assertEquals(239_233_841L, defaultSpec.expectedBytes)
        assertTrue(defaultSpec.downloadUrl.startsWith("https://hf-mirror.com/"))
        assertEquals(1, defaultSpec.fallbackUrls.size)
        assertTrue(defaultSpec.fallbackUrls[0].startsWith("https://huggingface.co/"))
        assertEquals(1, defaultSpec.companionFiles.size)
        val tokens = defaultSpec.companionFiles[0]
        assertEquals("sensevoice_tokens.txt", tokens.fileName)
        assertEquals("f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc", tokens.normalizedSha256)
        assertEquals(315_894L, tokens.expectedBytes)
        assertTrue(tokens.downloadUrl.startsWith("https://hf-mirror.com/"))
        assertTrue(tokens.fallbackUrls[0].startsWith("https://huggingface.co/"))

        val customSpec = OfflineModelCatalog.senseVoiceAsrSpec("  https://my-cdn.example.com/sv///  ")
        assertEquals("https://my-cdn.example.com/sv/model.int8.onnx", customSpec.downloadUrl)
        assertEquals(2, customSpec.fallbackUrls.size)
        assertTrue(customSpec.fallbackUrls[0].startsWith("https://hf-mirror.com/"))
        assertTrue(customSpec.fallbackUrls[1].startsWith("https://huggingface.co/"))
        assertEquals("https://my-cdn.example.com/sv/tokens.txt", customSpec.companionFiles[0].downloadUrl)
        assertEquals(2, customSpec.companionFiles[0].fallbackUrls.size)
        assertTrue(customSpec.companionFiles[0].fallbackUrls[0].startsWith("https://hf-mirror.com/"))
        assertTrue(customSpec.companionFiles[0].fallbackUrls[1].startsWith("https://huggingface.co/"))
    }

    @Test
    fun sherpaPcm16LeToFloatArrayNormalizesSigned16BitSamples() {
        // Little-endian signed 16-bit PCM: 0, +32767, -32768
        val pcm = byteArrayOf(
            0x00, 0x00, // 0
            0xFF.toByte(), 0x7F, // +32767
            0x00, 0x80.toByte(), // -32768
        )
        val floats = SherpaSenseVoiceAsrBackend.pcm16LeToFloatArray(pcm)
        assertEquals(3, floats.size)
        assertEquals(0.0f, floats[0], 1e-6f)
        assertEquals(32767.0f / 32768.0f, floats[1], 1e-6f)
        assertEquals(-1.0f, floats[2], 1e-6f)
    }

    @Test
    fun multiFilePackRejectsTamperedCompanionMetadataAndCleansTempOnPrimaryFailure() {
        val server = MockWebServer()
        server.start()
        try {
            val tokensBytes = "tokens-data".toByteArray(Charsets.UTF_8)
            val modelBytes = "model-data".toByteArray(Charsets.UTF_8)
            val modelsDir = tempFolder.newFolder("models-fail-primary")
            val registry = ModelPackRegistry(modelsDir)
            val downloader = ModelDownloader(registry)

            val spec = ModelPackSpec(
                packId = "sensevoice-fail-primary",
                kind = ModelPackKind.OFFLINE_ASR,
                version = "2024-07-17",
                downloadUrl = server.url("/model.onnx").toString(),
                fileName = "model.onnx",
                expectedSha256Hex = ModelDownloader.sha256Hex(modelBytes),
                expectedBytes = modelBytes.size.toLong(),
                companionFiles = listOf(
                    ModelPackCompanionFile(
                        fileName = "tokens.txt",
                        downloadUrl = server.url("/tokens.txt").toString(),
                        expectedSha256Hex = ModelDownloader.sha256Hex(tokensBytes),
                        expectedBytes = tokensBytes.size.toLong(),
                    ),
                ),
            )

            // Companion succeeds, primary fails with HTTP 500 -> NO orphaned files or .tmp left!
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(tokensBytes)))
            server.enqueue(MockResponse().setResponseCode(500).setBody("boom"))
            val res = downloader.downloadPack(spec, userInitiated = true)
            assertTrue(res is DownloadResult.Failed)
            assertFalse(java.io.File(modelsDir, "tokens.txt").exists())
            assertFalse(java.io.File(modelsDir, "tokens.txt.tmp").exists())
            assertFalse(java.io.File(modelsDir, "model.onnx").exists())
            assertFalse(java.io.File(modelsDir, "model.onnx.tmp").exists())
            assertFalse(registry.isKindReady(ModelPackKind.OFFLINE_ASR))

            // Now succeed, then tamper companion sha256 in .ready.json -> getReadyPackFile must reject it!
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(tokensBytes)))
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(modelBytes)))
            assertTrue(downloader.downloadPack(spec, userInitiated = true) is DownloadResult.Success)
            assertNotNull(registry.getReadyPackFile(spec))
            val metaFile = registry.metadataFileFor(spec)
            val tamperedJson = org.json.JSONObject(metaFile.readText(Charsets.UTF_8))
            tamperedJson.getJSONArray("companionFiles").getJSONObject(0)
                .put("sha256", "0".repeat(64))
            metaFile.writeText(tamperedJson.toString(), Charsets.UTF_8)
            assertNull(registry.getReadyPackFile(spec))
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun mirrorFallbackRecoversFromCorrupt200Truncated200AndMalformedPrimaryUrl() {
        val server = MockWebServer()
        server.start()
        try {
            val expectedBytes = "valid-sensevoice-model-payload".toByteArray(Charsets.UTF_8)
            val expectedSha = ModelDownloader.sha256Hex(expectedBytes)

            val modelsDir = tempFolder.newFolder("models-mirror-corrupt")
            val registry = ModelPackRegistry(modelsDir)
            val downloader = ModelDownloader(registry)

            // 1. Primary returns HTTP 200 with corrupt body (SHA256 mismatch), fallback returns valid body.
            server.enqueue(MockResponse().setResponseCode(200).setBody("<html>soft-404-error-page</html>"))
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(expectedBytes)))
            val corruptSpec = ModelPackSpec(
                packId = "mirror-corrupt-200",
                kind = ModelPackKind.OFFLINE_ASR,
                version = "1.0",
                downloadUrl = server.url("/m1/model.onnx").toString(),
                fallbackUrls = listOf(server.url("/m2/model.onnx").toString()),
                fileName = "model_corrupt.onnx",
                expectedSha256Hex = expectedSha,
                expectedBytes = expectedBytes.size.toLong(),
            )
            val res1 = downloader.downloadPack(corruptSpec, userInitiated = true)
            assertTrue("Expected fallback success after corrupt 200, got $res1", res1 is DownloadResult.Success)
            assertEquals(2, server.requestCount)
            assertEquals("/m1/model.onnx", server.takeRequest().path)
            assertEquals("/m2/model.onnx", server.takeRequest().path)
            assertTrue(registry.isPackReady(corruptSpec))

            // 2. Primary returns HTTP 200 truncated body (size mismatch), fallback returns valid body.
            server.enqueue(MockResponse().setResponseCode(200).setBody("short"))
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(expectedBytes)))
            val truncatedSpec = corruptSpec.copy(
                packId = "mirror-truncated-200",
                fileName = "model_trunc.onnx",
            )
            val res2 = downloader.downloadPack(truncatedSpec, userInitiated = true)
            assertTrue("Expected fallback success after truncated 200, got $res2", res2 is DownloadResult.Success)
            assertEquals(4, server.requestCount)

            // 3. Primary URL is malformed (OkHttp throws IllegalArgumentException), fallback succeeds.
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(expectedBytes)))
            val malformedSpec = corruptSpec.copy(
                packId = "mirror-malformed-url",
                fileName = "model_malformed.onnx",
                downloadUrl = "https://bad host name/model.onnx",
                fallbackUrls = listOf(server.url("/m3/model.onnx").toString()),
            )
            val res3 = downloader.downloadPack(malformedSpec, userInitiated = true)
            assertTrue("Expected fallback success after malformed URL, got $res3", res3 is DownloadResult.Success)
            assertTrue(registry.isPackReady(malformedSpec))
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun manifestBackendReleasesDelegateWhenDeletedAndRegistryRejectsTraversalMetadata() {
        val server = MockWebServer()
        server.start()
        try {
            val payload = "backend-payload".toByteArray(Charsets.UTF_8)
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(payload)))
            val modelsDir = tempFolder.newFolder("models-release-stale")
            val registry = ModelPackRegistry(modelsDir)
            val downloader = ModelDownloader(registry)
            val spec = ModelPackSpec(
                packId = "release-stale-pack",
                kind = ModelPackKind.OFFLINE_ASR,
                version = "1.0",
                downloadUrl = server.url("/m.onnx").toString(),
                fileName = "m.onnx",
                expectedSha256Hex = ModelDownloader.sha256Hex(payload),
                expectedBytes = payload.size.toLong(),
            )
            assertTrue(downloader.downloadPack(spec, userInitiated = true) is DownloadResult.Success)

            val releasedCount = AtomicInteger(0)
            val backend = ManifestCheckedAsrBackend(registry, spec) { modelFile ->
                object : WorkerAsrBackend {
                    override val isReady: Boolean = modelFile.isFile
                    override fun finalizeSession(
                        voiceTxnId: Long,
                        captureId: Long,
                        pcmBytes: ByteArray,
                        hotwords: List<String>,
                        droppedFramesAck: Long,
                    ): String = "ok"
                    override fun release() {
                        releasedCount.incrementAndGet()
                    }
                }
            }
            assertEquals("ok", backend.finalizeSession(1L, 1L, byteArrayOf(1, 2), emptyList(), 0L))
            assertTrue(registry.deletePack(spec))
            assertFalse(backend.isReady)
            assertNull(backend.onAudioChunk(1L, 1L, byteArrayOf(1, 2), 2, emptyList()))
            assertEquals("Deleted pack must release stale cached delegate", 1, releasedCount.get())

            // Path traversal inside .ready.json must be rejected by isKindReady & ignored by deletePacksByKind.
            val outsideFile = java.io.File(modelsDir.parentFile, "outside_secret.txt")
            outsideFile.writeText("do-not-delete", Charsets.UTF_8)
            val evilMeta = java.io.File(modelsDir, "evil.ready.json")
            evilMeta.writeText(
                org.json.JSONObject()
                    .put("packId", "evil")
                    .put("kind", ModelPackKind.OFFLINE_ASR.name)
                    .put("version", "1")
                    .put("fileName", "../outside_secret.txt")
                    .put("sha256", "0".repeat(64))
                    .put("sizeBytes", outsideFile.length())
                    .toString(),
                Charsets.UTF_8,
            )
            assertFalse(registry.isKindReady(ModelPackKind.OFFLINE_ASR))
            registry.deletePacksByKind(ModelPackKind.OFFLINE_ASR)
            assertTrue("Traversal target outside modelsDir must not be deleted", outsideFile.isFile)
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun sherpaBackendSkipsShortAudioWithoutLoadingNativeAndHandlesOddPcmLength() {
        val modelsDir = tempFolder.newFolder("models-short-audio")
        val backend = SherpaSenseVoiceAsrBackend(
            modelsDir = modelsDir,
            modelFile = java.io.File(modelsDir, "model.onnx"),
            tokensFile = java.io.File(modelsDir, "tokens.txt"),
        )
        assertFalse(backend.isReady)
        assertEquals("", backend.finalizeSession(1L, 1L, ByteArray(0), emptyList(), 0L))
        assertEquals("", backend.finalizeSession(1L, 1L, ByteArray(319), emptyList(), 0L))

        val oddPcm = byteArrayOf(
            0x01, 0x00, // +1
            0xFF.toByte(), 0xFF.toByte(), // -1
            0x7F, // trailing odd byte ignored
        )
        val floats = SherpaSenseVoiceAsrBackend.pcm16LeToFloatArray(oddPcm)
        assertEquals(2, floats.size)
        assertEquals(1.0f / 32768.0f, floats[0], 1e-6f)
        assertEquals(-1.0f / 32768.0f, floats[1], 1e-6f)
    }

    @Test
    fun offlineModelCatalogBuildsSpeakerEmbeddingSpecWithThreeMirrorsAndCustomOverride() {
        val defaultSpec = OfflineModelCatalog.speakerEmbeddingSpec()
        assertEquals("3dspeaker_campplus_zh_cn_16k", defaultSpec.packId)
        assertEquals(ModelPackKind.OFFLINE_SPEAKER_ID, defaultSpec.kind)
        assertEquals("1.0", defaultSpec.version)
        assertEquals("3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx", defaultSpec.fileName)
        assertEquals(
            "e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25",
            defaultSpec.normalizedSha256,
        )
        assertEquals(28_281_139L, defaultSpec.expectedBytes)
        assertTrue(defaultSpec.downloadUrl.startsWith("https://hf-mirror.com/"))
        assertEquals(2, defaultSpec.fallbackUrls.size)
        assertTrue(defaultSpec.fallbackUrls[0].startsWith("https://github.com/k2-fsa/sherpa-onnx/"))
        assertTrue(defaultSpec.fallbackUrls[1].startsWith("https://huggingface.co/"))
        assertTrue(defaultSpec.companionFiles.isEmpty())

        val customSpec = OfflineModelCatalog.speakerEmbeddingSpec("  https://my-mirror.example.com/spk/// ")
        assertEquals(
            "https://my-mirror.example.com/spk/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
            customSpec.downloadUrl,
        )
        assertEquals(3, customSpec.fallbackUrls.size)
        assertTrue(customSpec.fallbackUrls[0].startsWith("https://hf-mirror.com/"))
        assertTrue(customSpec.fallbackUrls[1].startsWith("https://github.com/"))
        assertTrue(customSpec.fallbackUrls[2].startsWith("https://huggingface.co/"))
    }

    @Test
    fun offlineModelCatalogBuildsStreamingZipformerZh14mSpecWithFourVerifiedFiles() {
        val shaRegex = Regex("^[0-9a-f]{64}$")
        val defaultSpec = OfflineModelCatalog.streamingZipformerZh14mSpec()
        assertEquals("zipformer_zh_14m_int8_2023_02_23", defaultSpec.packId)
        assertEquals(ModelPackKind.OFFLINE_STREAMING_ASR, defaultSpec.kind)
        assertEquals("2023-02-23", defaultSpec.version)
        assertEquals("streaming_zipformer_encoder.int8.onnx", defaultSpec.fileName)
        assertEquals(21_621_684L, defaultSpec.expectedBytes)
        assertTrue(shaRegex.matches(defaultSpec.normalizedSha256))
        assertTrue(defaultSpec.downloadUrl.startsWith("https://hf-mirror.com/"))
        assertTrue(defaultSpec.downloadUrl.endsWith("/encoder-epoch-99-avg-1.int8.onnx"))
        assertEquals(1, defaultSpec.fallbackUrls.size)
        assertTrue(defaultSpec.fallbackUrls[0].startsWith("https://huggingface.co/"))

        assertEquals(3, defaultSpec.companionFiles.size)
        val decoder = defaultSpec.companionFiles[0]
        assertEquals("streaming_zipformer_decoder.int8.onnx", decoder.fileName)
        assertEquals(1_888_682L, decoder.expectedBytes)
        assertTrue(shaRegex.matches(decoder.normalizedSha256))
        assertTrue(decoder.downloadUrl.endsWith("/decoder-epoch-99-avg-1.int8.onnx"))

        val joiner = defaultSpec.companionFiles[1]
        assertEquals("streaming_zipformer_joiner.int8.onnx", joiner.fileName)
        assertEquals(1_795_562L, joiner.expectedBytes)
        assertTrue(shaRegex.matches(joiner.normalizedSha256))
        assertTrue(joiner.downloadUrl.endsWith("/joiner-epoch-99-avg-1.int8.onnx"))

        val tokens = defaultSpec.companionFiles[2]
        assertEquals("streaming_zipformer_tokens.txt", tokens.fileName)
        assertEquals(48_697L, tokens.expectedBytes)
        assertTrue(shaRegex.matches(tokens.normalizedSha256))
        assertTrue(tokens.downloadUrl.endsWith("/tokens.txt"))

        val totalBytes = (defaultSpec.expectedBytes ?: 0L) + defaultSpec.companionFiles.sumOf { it.expectedBytes ?: 0L }
        assertEquals(25_354_625L, totalBytes)

        val customSpec = OfflineModelCatalog.streamingZipformerZh14mSpec("  https://my-cdn.example.com/zf///  ")
        assertEquals("https://my-cdn.example.com/zf/encoder-epoch-99-avg-1.int8.onnx", customSpec.downloadUrl)
        assertEquals(2, customSpec.fallbackUrls.size)
        assertTrue(customSpec.fallbackUrls[0].startsWith("https://hf-mirror.com/"))
        assertTrue(customSpec.fallbackUrls[1].startsWith("https://huggingface.co/"))
        assertEquals("https://my-cdn.example.com/zf/decoder-epoch-99-avg-1.int8.onnx", customSpec.companionFiles[0].downloadUrl)
        assertEquals("https://my-cdn.example.com/zf/joiner-epoch-99-avg-1.int8.onnx", customSpec.companionFiles[1].downloadUrl)
        assertEquals("https://my-cdn.example.com/zf/tokens.txt", customSpec.companionFiles[2].downloadUrl)
    }
}
