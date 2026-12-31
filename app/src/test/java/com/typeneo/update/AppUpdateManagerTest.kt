package com.typeneo.update

import android.content.Context
import android.content.ContextWrapper
import android.content.SharedPreferences
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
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
import java.io.File
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList

class AppUpdateManagerTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun compareVersionsHandlesPrefixesPrereleasesAndMultiDigit() {
        assertEquals(0, AppUpdateManager.compareVersions("1.0.0", "v1.0.0"))
        assertEquals(0, AppUpdateManager.compareVersions("V1.0.0", "1.0.0"))
        assertEquals(0, AppUpdateManager.compareVersions("1.2", "1.2.0"))
        assertEquals(0, AppUpdateManager.compareVersions("1.0.0+build.42", "1.0.0"))
        assertEquals(0, AppUpdateManager.compareVersions("1.0.0-dev", "v1.0.0-dev"))

        assertTrue(AppUpdateManager.compareVersions("1.0.0", "1.0.1") > 0)
        assertTrue(AppUpdateManager.compareVersions("1.0.0", "V1.1.0") > 0)
        assertTrue(AppUpdateManager.compareVersions("1.9.9", "1.10.0") > 0)
        assertTrue(AppUpdateManager.compareVersions("1.0.0", "2.0.0") > 0)

        assertTrue(AppUpdateManager.compareVersions("1.0.1", "1.0.0") < 0)
        assertTrue(AppUpdateManager.compareVersions("2.0.0", "1.99.99") < 0)

        // Pre-release ordering (SemVer 2.0.0)
        assertTrue(AppUpdateManager.compareVersions("1.0.0-dev", "1.0.0") > 0)
        assertTrue(AppUpdateManager.compareVersions("1.0.0-beta", "1.0.0") > 0)
        assertTrue(AppUpdateManager.compareVersions("1.0.0", "1.0.0-beta") < 0)
        assertTrue(AppUpdateManager.compareVersions("1.0.0-beta.1", "1.0.0-beta.2") > 0)
        assertTrue(AppUpdateManager.compareVersions("1.0.0-beta.2", "1.0.0-beta.10") > 0)
        assertTrue(AppUpdateManager.compareVersions("1.0.0-beta.1", "1.0.1-dev") > 0)
    }

    @Test
    fun parseReleaseJsonSelectsArm64ReleaseApkAndSha256() {
        val digest = "a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90"
        val json = """
            {
              "tag_name": "v1.2.0",
              "name": "TypeNeo v1.2.0",
              "body": "### Changelog\n- Faster rerank\n\nSHA-256 (TypeNeo-1.2.0-arm64-v8a-release.apk): $digest",
              "html_url": "https://github.com/fusangKBZ/TypeNeo/releases/tag/v1.2.0",
              "assets": [
                {
                  "name": "TypeNeo-1.2.0-x86_64-debug.apk",
                  "browser_download_url": "https://github.com/fusangKBZ/TypeNeo/releases/download/v1.2.0/TypeNeo-1.2.0-x86_64-debug.apk",
                  "size": 10000000
                },
                {
                  "name": "TypeNeo-1.2.0-arm64-v8a-debug.apk",
                  "browser_download_url": "https://github.com/fusangKBZ/TypeNeo/releases/download/v1.2.0/TypeNeo-1.2.0-arm64-v8a-debug.apk",
                  "size": 11000000
                },
                {
                  "name": "TypeNeo-1.2.0-arm64-v8a-release.apk",
                  "browser_download_url": "https://github.com/fusangKBZ/TypeNeo/releases/download/v1.2.0/TypeNeo-1.2.0-arm64-v8a-release.apk",
                  "size": 12345678
                },
                {
                  "name": "TypeNeo-1.2.0-arm64-v8a-release.apk.sha256",
                  "browser_download_url": "https://github.com/fusangKBZ/TypeNeo/releases/download/v1.2.0/TypeNeo-1.2.0-arm64-v8a-release.apk.sha256",
                  "size": 100
                },
                {
                  "name": "notes.txt",
                  "browser_download_url": "https://github.com/fusangKBZ/TypeNeo/releases/download/v1.2.0/notes.txt",
                  "size": 500
                }
              ]
            }
        """.trimIndent()

        val info = AppUpdateManager.parseReleaseJson(json, currentVersion = "1.0.0")
        assertTrue(info.hasUpdate)
        assertEquals("v1.2.0", info.tagName)
        assertEquals("1.2.0", info.versionName)
        assertEquals("TypeNeo v1.2.0", info.title)
        assertNotNull(info.apkAsset)
        assertEquals("TypeNeo-1.2.0-arm64-v8a-release.apk", info.apkAsset?.name)
        assertEquals(12345678L, info.apkAsset?.sizeBytes)
        assertNotNull(info.sha256SidecarAsset)
        assertEquals("TypeNeo-1.2.0-arm64-v8a-release.apk.sha256", info.sha256SidecarAsset?.name)
        assertEquals(digest, info.expectedSha256)

        val sameInfo = AppUpdateManager.parseReleaseJson(json, currentVersion = "v1.2.0")
        assertFalse(sameInfo.hasUpdate)
    }

    @Test
    fun selectPreferredApkAssetReturnsNullWhenNoApk() {
        val assets = listOf(
            ReleaseAsset("checksums.sha256", "https://example.com/checksums.sha256", 128),
            ReleaseAsset("README.md", "https://example.com/README.md", 256),
        )
        assertNull(AppUpdateManager.selectPreferredApkAsset(assets))
    }

    @Test
    fun selectSha256AssetMatchesSpecificApkName() {
        val armApk = ReleaseAsset("TypeNeo-1.0.0-arm64-v8a-release.apk", "https://example.com/a.apk", 10)
        val assets = listOf(
            ReleaseAsset("TypeNeo-1.0.0-debug.apk.sha256", "https://example.com/d.sha256", 64),
            ReleaseAsset("TypeNeo-1.0.0-arm64-v8a-release.apk.sha256", "https://example.com/r.sha256", 64),
        )
        assertEquals(
            "TypeNeo-1.0.0-arm64-v8a-release.apk.sha256",
            AppUpdateManager.selectSha256Asset(assets, armApk)?.name,
        )
    }

    @Test
    fun applyMirrorPrefixHandlesAllVariants() {
        val raw = "https://github.com/fusangKBZ/TypeNeo/releases/download/v1.0.0/app.apk"
        assertEquals(raw, AppUpdateManager.applyMirrorPrefix(raw, ""))
        assertEquals(raw, AppUpdateManager.applyMirrorPrefix(raw, "   "))
        assertEquals(
            "https://gh-proxy.com/$raw",
            AppUpdateManager.applyMirrorPrefix(raw, "https://gh-proxy.com"),
        )
        assertEquals(
            "https://gh-proxy.com/$raw",
            AppUpdateManager.applyMirrorPrefix(raw, "https://gh-proxy.com/"),
        )
        assertEquals(
            "https://proxy.example.com/?url=$raw",
            AppUpdateManager.applyMirrorPrefix(raw, "https://proxy.example.com/?url="),
        )
        // Idempotent: no double prefix
        val prefixed = "https://gh-proxy.com/$raw"
        assertEquals(prefixed, AppUpdateManager.applyMirrorPrefix(prefixed, "https://gh-proxy.com/"))
    }

    @Test
    fun sha256VerificationDetectsValidAndCorruptFiles() {
        val file: File = tempFolder.newFile("sample.apk")
        val content = "TypeNeo-release-payload-bytes".toByteArray(Charsets.UTF_8)
        file.writeBytes(content)
        val expected = MessageDigest.getInstance("SHA-256")
            .digest(content)
            .joinToString("") { "%02x".format(it) }

        assertEquals(expected, AppUpdateManager.computeFileSha256(file))
        assertTrue(AppUpdateManager.verifyFileSha256(file, expected))
        assertTrue(AppUpdateManager.verifyFileSha256(file, expected.uppercase()))
        assertFalse(AppUpdateManager.verifyFileSha256(file, "0".repeat(64)))
        assertFalse(AppUpdateManager.verifyFileSha256(File(tempFolder.root, "missing.apk"), expected))
    }

    @Test
    fun extractSha256PrefersMatchingFileNameLine() {
        val hashA = "1".repeat(64)
        val hashB = "2".repeat(64)
        val text = """
            $hashA  TypeNeo-1.0.0-debug.apk
            $hashB  TypeNeo-1.0.0-arm64-v8a-release.apk
        """.trimIndent()
        assertEquals(hashB, AppUpdateManager.extractSha256FromText(text, "TypeNeo-1.0.0-arm64-v8a-release.apk"))
    }

    @Test
    fun sanitizeFileTokenStripsPathSeparators() {
        assertEquals("1.0.0_rc1", AppUpdateManager.sanitizeFileToken("../1.0.0/rc1"))
        assertEquals("latest", AppUpdateManager.sanitizeFileToken("///"))
    }

    @Test
    fun selectPreferredApkAssetAlwaysPrefersSignedReleaseOverUnsignedOrDebugArm64() {
        val armUnsigned = ReleaseAsset("TypeNeo-1.0.0-arm64-v8a-unsigned.apk", "https://example.com/u.apk", 10)
        val armDebug = ReleaseAsset("TypeNeo-1.0.0-arm64-v8a-debug.apk", "https://example.com/d.apk", 10)
        val universalRelease = ReleaseAsset("TypeNeo-1.0.0-release.apk", "https://example.com/r.apk", 10)
        assertEquals(
            "TypeNeo-1.0.0-release.apk",
            AppUpdateManager.selectPreferredApkAsset(listOf(armUnsigned, armDebug, universalRelease))?.name,
        )
    }

    @Test
    fun extractSha256DoesNotGrabAnotherApksChecksum() {
        val debugHash = "1".repeat(64)
        val body = """
            ### Checksums
            $debugHash  TypeNeo-1.0.0-arm64-v8a-debug.apk
        """.trimIndent()
        assertNull(AppUpdateManager.extractSha256FromText(body, "TypeNeo-1.0.0-arm64-v8a-release.apk"))
    }

    @Test
    fun mirrorPrefixValidationAndSchemeNormalization() {
        val raw = "https://github.com/fusangKBZ/TypeNeo/releases/download/v1.0.0/app.apk"
        assertTrue(AppUpdateManager.isValidMirrorPrefix(""))
        assertTrue(AppUpdateManager.isValidMirrorPrefix("https://gh-proxy.com/"))
        assertTrue(AppUpdateManager.isValidMirrorPrefix("http://127.0.0.1:8080"))
        assertTrue(AppUpdateManager.isValidMirrorPrefix("gh-proxy.com"))
        assertFalse(AppUpdateManager.isValidMirrorPrefix("ftp://evil.example.com/"))
        assertFalse(AppUpdateManager.isValidMirrorPrefix("javascript:alert(1)"))

        assertEquals("https://gh-proxy.com/$raw", AppUpdateManager.applyMirrorPrefix(raw, "gh-proxy.com"))
        assertEquals(raw, AppUpdateManager.applyMirrorPrefix(raw, "ftp://evil.example.com/"))
    }

    @Test
    fun checkLatestReleaseThrottleAndHttpErrorsViaMockWebServer() = runBlocking {
        val server = MockWebServer()
        server.start()
        try {
            val prefs = InMemorySharedPreferences()
            val ctx = testContextWithCache(tempFolder.newFolder("cache_check"))
            val manager = AppUpdateManager(
                context = ctx,
                apiUrl = server.url("/repos/fusangKBZ/TypeNeo/releases/latest").toString(),
                prefs = prefs,
            )

            server.enqueue(
                MockResponse().setResponseCode(200).setBody(
                    """{"tag_name":"v1.3.0","name":"v1.3.0","body":"Notes","assets":[]}""",
                ),
            )
            val t0 = 1_000_000_000L
            val first = manager.checkLatestRelease(currentVersion = "1.0.0", force = false, nowMs = t0)
            assertTrue(first is UpdateCheckResult.Success)
            assertTrue((first as UpdateCheckResult.Success).info.hasUpdate)
            assertEquals("v1.3.0", first.info.tagName)
            assertEquals(1, server.requestCount)
            assertTrue(manager.shouldShowUpdateBadge("1.0.0"))

            // Ignored version hides badge
            manager.setIgnoredVersion("v1.3.0")
            assertFalse(manager.shouldShowUpdateBadge("1.0.0"))
            manager.setIgnoredVersion(null)
            assertTrue(manager.shouldShowUpdateBadge("1.0.0"))

            // Throttled within 24h -> returns cached without network call
            val throttled = manager.checkLatestRelease(currentVersion = "1.0.0", force = false, nowMs = t0 + 60_000L)
            assertTrue(throttled is UpdateCheckResult.Success)
            assertEquals(1, server.requestCount)

            // Force check handles 404 & 403 & 500
            server.enqueue(MockResponse().setResponseCode(404))
            assertTrue(manager.checkLatestRelease(currentVersion = "1.0.0", force = true) is UpdateCheckResult.Failed)
            server.enqueue(MockResponse().setResponseCode(403))
            assertTrue(manager.checkLatestRelease(currentVersion = "1.0.0", force = true) is UpdateCheckResult.Failed)
            server.enqueue(MockResponse().setResponseCode(500))
            assertTrue(manager.checkLatestRelease(currentVersion = "1.0.0", force = true) is UpdateCheckResult.Failed)
            assertEquals(4, server.requestCount)
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun downloadApkPrefersExactSidecarReportsProgressAndDeletesCorruptFile() = runBlocking {
        val server = MockWebServer()
        server.start()
        try {
            val cacheDir = tempFolder.newFolder("cache_dl")
            val ctx = testContextWithCache(cacheDir)
            val manager = AppUpdateManager(
                context = ctx,
                apiUrl = server.url("/api").toString(),
                prefs = InMemorySharedPreferences(),
            )

            val apkPayload = ByteArray(128 * 1024) { (it % 251).toByte() }
            val realHash = MessageDigest.getInstance("SHA-256")
                .digest(apkPayload)
                .joinToString("") { "%02x".format(it) }
            val staleBodyHash = "9".repeat(64)

            val release = UpdateReleaseInfo(
                tagName = "v1.4.0",
                versionName = "1.4.0",
                title = "v1.4.0",
                body = "old note",
                htmlUrl = "https://github.com/fusangKBZ/TypeNeo/releases/tag/v1.4.0",
                apkAsset = ReleaseAsset(
                    name = "TypeNeo-1.4.0-arm64-v8a-release.apk",
                    downloadUrl = server.url("/dl/TypeNeo-1.4.0-arm64-v8a-release.apk").toString(),
                    sizeBytes = apkPayload.size.toLong(),
                ),
                sha256SidecarAsset = ReleaseAsset(
                    name = "TypeNeo-1.4.0-arm64-v8a-release.apk.sha256",
                    downloadUrl = server.url("/dl/TypeNeo-1.4.0-arm64-v8a-release.apk.sha256").toString(),
                    sizeBytes = 100L,
                ),
                expectedSha256 = staleBodyHash, // must be overridden by exact sidecar
                hasUpdate = true,
            )

            // 1. Exact sidecar matches -> succeeds with sha256Verified = true
            server.enqueue(MockResponse().setResponseCode(200).setBody("$realHash  TypeNeo-1.4.0-arm64-v8a-release.apk\n"))
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(apkPayload)))
            val progressEvents = CopyOnWriteArrayList<Pair<Long, Long>>()
            val ok = manager.downloadApk(release, mirrorPrefix = "") { dl, total ->
                progressEvents.add(dl to total)
            }
            assertTrue("Expected success, got $ok", ok is ApkDownloadResult.Success)
            val okSuccess = ok as ApkDownloadResult.Success
            assertTrue(okSuccess.sha256Verified)
            assertTrue(okSuccess.file.isFile)
            assertEquals(apkPayload.size.toLong(), okSuccess.file.length())
            assertTrue(progressEvents.isNotEmpty())
            assertEquals(apkPayload.size.toLong(), progressEvents.last().first)

            // 2. Corrupt APK mismatch -> deleted & Failed returned
            server.enqueue(MockResponse().setResponseCode(200).setBody("${"0".repeat(64)}  TypeNeo-1.4.0-arm64-v8a-release.apk\n"))
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(apkPayload)))
            val bad = manager.downloadApk(release, mirrorPrefix = "")
            assertTrue(bad is ApkDownloadResult.Failed)
            val updatesDir = File(cacheDir, AppUpdateManager.UPDATES_CACHE_SUBDIR)
            assertTrue(updatesDir.listFiles().orEmpty().isEmpty())
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun downloadApkRethrowsCancellationException() = runBlocking {
        val server = MockWebServer()
        server.start()
        try {
            val cacheDir = tempFolder.newFolder("cache_cancel")
            val ctx = testContextWithCache(cacheDir)
            val manager = AppUpdateManager(
                context = ctx,
                apiUrl = server.url("/api").toString(),
                prefs = InMemorySharedPreferences(),
            )
            val bigPayload = ByteArray(1024 * 1024) { 0x42 }
            val release = UpdateReleaseInfo(
                tagName = "v1.5.0",
                versionName = "1.5.0",
                title = "v1.5.0",
                body = "",
                htmlUrl = "",
                apkAsset = ReleaseAsset("TypeNeo-1.5.0-release.apk", server.url("/big.apk").toString(), bigPayload.size.toLong()),
                sha256SidecarAsset = null,
                expectedSha256 = null,
                hasUpdate = true,
            )
            server.enqueue(MockResponse().setResponseCode(200).setBody(Buffer().write(bigPayload)))
            var caughtCancel = false
            val job = launch {
                try {
                    manager.downloadApk(release) { _, _ ->
                        cancel()
                    }
                } catch (_: CancellationException) {
                    caughtCancel = true
                }
            }
            job.join()
            assertTrue(caughtCancel)
            val updatesDir = File(cacheDir, AppUpdateManager.UPDATES_CACHE_SUBDIR)
            assertTrue(updatesDir.listFiles().orEmpty().isEmpty())
        } finally {
            server.shutdown()
        }
    }

    private fun testContextWithCache(cacheDir: File): Context = object : ContextWrapper(null) {
        override fun getCacheDir(): File = cacheDir
        override fun getPackageName(): String = "com.typeneo.ime"
    }

    private class InMemorySharedPreferences : SharedPreferences {
        private val data = mutableMapOf<String, Any?>()
        override fun getAll(): MutableMap<String, *> = data.toMutableMap()
        override fun getString(key: String?, defValue: String?): String? = data[key] as? String ?: defValue
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? = defValues
        override fun getInt(key: String?, defValue: Int): Int = data[key] as? Int ?: defValue
        override fun getLong(key: String?, defValue: Long): Long = data[key] as? Long ?: defValue
        override fun getFloat(key: String?, defValue: Float): Float = data[key] as? Float ?: defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean = data[key] as? Boolean ?: defValue
        override fun contains(key: String?): Boolean = data.containsKey(key)
        override fun edit(): SharedPreferences.Editor = object : SharedPreferences.Editor {
            private val pending = mutableMapOf<String, Any?>()
            private var clearAll = false
            override fun putString(key: String?, value: String?) = apply { if (key != null) pending[key] = value }
            override fun putStringSet(key: String?, values: MutableSet<String>?) = this
            override fun putInt(key: String?, value: Int) = apply { if (key != null) pending[key] = value }
            override fun putLong(key: String?, value: Long) = apply { if (key != null) pending[key] = value }
            override fun putFloat(key: String?, value: Float) = apply { if (key != null) pending[key] = value }
            override fun putBoolean(key: String?, value: Boolean) = apply { if (key != null) pending[key] = value }
            override fun remove(key: String?) = apply { if (key != null) pending[key] = null }
            override fun clear() = apply { clearAll = true }
            override fun commit(): Boolean {
                if (clearAll) data.clear()
                pending.forEach { (k, v) -> if (v == null) data.remove(k) else data[k] = v }
                return true
            }
            override fun apply() {
                commit()
            }
        }
        override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}
        override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}
    }
}
