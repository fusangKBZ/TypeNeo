package com.typeneo.update

import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.net.Uri
import android.os.Build
import android.provider.Settings
import androidx.core.content.FileProvider
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.TimeUnit

data class ParsedSemVer(
    val core: List<Int>,
    val preRelease: String? = null,
)

data class ReleaseAsset(
    val name: String,
    val downloadUrl: String,
    val sizeBytes: Long,
)

data class UpdateReleaseInfo(
    val tagName: String,
    val versionName: String,
    val title: String,
    val body: String,
    val htmlUrl: String,
    val apkAsset: ReleaseAsset?,
    val sha256SidecarAsset: ReleaseAsset?,
    val expectedSha256: String?,
    val hasUpdate: Boolean,
)

sealed interface UpdateCheckResult {
    data class Success(val info: UpdateReleaseInfo) : UpdateCheckResult
    data class Failed(val message: String, val cause: Throwable? = null) : UpdateCheckResult
}

sealed interface ApkDownloadResult {
    data class Success(val file: File, val sha256Verified: Boolean) : ApkDownloadResult
    data class Failed(val message: String, val cause: Throwable? = null) : ApkDownloadResult
}

/**
 * Handles GitHub Releases update discovery, optional mirror prefixing, streaming APK download
 * with optional SHA-256 verification, FileProvider installation intent, and daily check throttle.
 */
class AppUpdateManager(
    private val context: Context,
    private val httpClient: OkHttpClient = defaultHttpClient(),
    private val apiUrl: String = LATEST_RELEASE_API_URL,
    private val prefs: SharedPreferences = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE),
) {

    fun getLastUpdateCheckMs(): Long = prefs.getLong(KEY_LAST_CHECK_MS, 0L)

    fun getMirrorPrefix(): String = prefs.getString(KEY_MIRROR_PREFIX, "").orEmpty().trim()

    fun setMirrorPrefix(prefix: String) {
        val normalized = normalizeMirrorPrefix(prefix)
        prefs.edit().putString(KEY_MIRROR_PREFIX, normalized).apply()
    }

    fun getCachedLatestTag(): String = prefs.getString(KEY_CACHED_LATEST_TAG, "").orEmpty()

    fun getCachedHasUpdate(): Boolean = prefs.getBoolean(KEY_CACHED_HAS_UPDATE, false)

    fun getIgnoredVersion(): String = prefs.getString(KEY_IGNORED_VERSION, "").orEmpty()

    fun setIgnoredVersion(tag: String?) {
        prefs.edit().putString(KEY_IGNORED_VERSION, tag?.trim().orEmpty()).apply()
    }

    fun shouldShowUpdateBadge(currentVersion: String): Boolean {
        val latest = getCachedLatestTag()
        if (latest.isBlank()) return false
        if (!getCachedHasUpdate()) return false
        if (getIgnoredVersion().equals(latest, ignoreCase = true)) return false
        return compareVersions(currentVersion, latest) > 0
    }

    fun shouldRunDailySilentCheck(nowMs: Long = System.currentTimeMillis()): Boolean {
        val last = getLastUpdateCheckMs()
        if (last <= 0L) return true
        return (nowMs - last) >= DAILY_CHECK_INTERVAL_MS
    }

    suspend fun checkLatestRelease(
        currentVersion: String,
        mirrorPrefix: String = getMirrorPrefix(),
        force: Boolean = false,
        nowMs: Long = System.currentTimeMillis(),
    ): UpdateCheckResult = withContext(Dispatchers.IO) {
        if (!force && !shouldRunDailySilentCheck(nowMs)) {
            val cachedTag = getCachedLatestTag()
            if (cachedTag.isNotBlank()) {
                val hasUpdate = compareVersions(currentVersion, cachedTag) > 0
                return@withContext UpdateCheckResult.Success(
                    UpdateReleaseInfo(
                        tagName = cachedTag,
                        versionName = stripVersionPrefix(cachedTag),
                        title = cachedTag,
                        body = "",
                        htmlUrl = RELEASES_PAGE_URL,
                        apkAsset = null,
                        sha256SidecarAsset = null,
                        expectedSha256 = null,
                        hasUpdate = hasUpdate,
                    ),
                )
            }
        }

        val requestUrl = resolveApiRequestUrl(apiUrl, mirrorPrefix)
        val result = fetchReleaseFromUrl(requestUrl, currentVersion)
            ?: if (requestUrl != apiUrl) fetchReleaseFromUrl(apiUrl, currentVersion) else null

        if (result is UpdateCheckResult.Success) {
            prefs.edit()
                .putLong(KEY_LAST_CHECK_MS, nowMs)
                .putString(KEY_CACHED_LATEST_TAG, result.info.tagName)
                .putBoolean(KEY_CACHED_HAS_UPDATE, result.info.hasUpdate)
                .apply()
            return@withContext result
        }

        result ?: UpdateCheckResult.Failed("检查更新失败，请检查网络连接或稍后重试")
    }

    private fun resolveApiRequestUrl(baseApiUrl: String, mirrorPrefix: String): String {
        // Most GitHub download mirrors proxy github.com release assets directly;
        // try api.github.com directly first to avoid proxy errors on the JSON API.
        return baseApiUrl
    }

    private fun fetchReleaseFromUrl(url: String, currentVersion: String): UpdateCheckResult {
        return try {
            val req = Request.Builder()
                .url(url)
                .header("Accept", "application/vnd.github+json")
                .header("User-Agent", "TypeNeo-Android/${stripVersionPrefix(currentVersion)}")
                .get()
                .build()
            httpClient.newCall(req).execute().use { resp ->
                if (resp.code == 404) {
                    return UpdateCheckResult.Failed("仓库暂未发布任何正式版本（Release 404）")
                }
                if (resp.code == 403 || resp.code == 429) {
                    return UpdateCheckResult.Failed("GitHub API 请求频率受限（HTTP ${resp.code}），请稍后再试")
                }
                if (!resp.isSuccessful) {
                    return UpdateCheckResult.Failed("检查更新失败（HTTP ${resp.code}）")
                }
                val rawBody = resp.body?.string().orEmpty()
                if (rawBody.isBlank()) {
                    return UpdateCheckResult.Failed("服务器返回了空的更新信息")
                }
                val info = parseReleaseJson(rawBody, currentVersion)
                UpdateCheckResult.Success(info)
            }
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            val msg = t.message?.takeIf { it.isNotBlank() } ?: t::class.java.simpleName
            UpdateCheckResult.Failed("网络请求失败：$msg", t)
        }
    }

    suspend fun downloadApk(
        releaseInfo: UpdateReleaseInfo,
        mirrorPrefix: String = getMirrorPrefix(),
        onProgress: (downloadedBytes: Long, totalBytes: Long) -> Unit = { _, _ -> },
    ): ApkDownloadResult = withContext(Dispatchers.IO) {
        val asset = releaseInfo.apkAsset
            ?: return@withContext ApkDownloadResult.Failed("该版本未提供可下载的 APK 安装包")

        val updatesDir = File(context.cacheDir, UPDATES_CACHE_SUBDIR).apply { mkdirs() }
        // Clean up older staged APKs / partials to keep cache tidy.
        updatesDir.listFiles()?.forEach { f ->
            if (f.isFile && (f.name.endsWith(".apk", ignoreCase = true) || f.name.endsWith(".part", ignoreCase = true))) {
                runCatching { f.delete() }
            }
        }

        val safeVer = sanitizeFileToken(releaseInfo.versionName.ifBlank { stripVersionPrefix(releaseInfo.tagName) })
        val targetFile = File(updatesDir, "TypeNeo-$safeVer.apk")
        val partFile = File(updatesDir, "TypeNeo-$safeVer.apk.part")

        // Prefer an exact-matching .sha256 sidecar when available; fall back to inline release-notes SHA-256.
        val sidecar = releaseInfo.sha256SidecarAsset
        val hasExactSidecar = sidecar != null && (
            sidecar.name.equals("${asset.name}.sha256", ignoreCase = true) ||
                sidecar.name.equals("${asset.name}.sha256sum", ignoreCase = true)
            )
        var expectedSha256: String? = null
        if (hasExactSidecar && sidecar != null) {
            expectedSha256 = fetchSha256Sidecar(
                sidecarAsset = sidecar,
                apkFileName = asset.name,
                mirrorPrefix = mirrorPrefix,
            )
        }
        if (expectedSha256 == null) {
            expectedSha256 = releaseInfo.expectedSha256?.lowercase(Locale.ROOT)
        }
        if (expectedSha256 == null && sidecar != null && !hasExactSidecar) {
            expectedSha256 = fetchSha256Sidecar(
                sidecarAsset = sidecar,
                apkFileName = asset.name,
                mirrorPrefix = mirrorPrefix,
            )
        }

        val downloadUrl = applyMirrorPrefix(asset.downloadUrl, mirrorPrefix)
        val req = Request.Builder()
            .url(downloadUrl)
            .header("User-Agent", "TypeNeo-Android-Updater")
            .get()
            .build()

        return@withContext try {
            val downloadClient = httpClient.newBuilder()
                .connectTimeout(15, TimeUnit.SECONDS)
                .readTimeout(120, TimeUnit.SECONDS)
                .writeTimeout(30, TimeUnit.SECONDS)
                .build()

            downloadClient.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) {
                    return@withContext ApkDownloadResult.Failed("下载安装包失败（HTTP ${resp.code}）")
                }
                val body = resp.body ?: return@withContext ApkDownloadResult.Failed("下载响应体为空")
                val totalBytes = body.contentLength().takeIf { it > 0L } ?: asset.sizeBytes
                if (totalBytes > MAX_APK_SIZE_BYTES) {
                    return@withContext ApkDownloadResult.Failed("安装包体积异常（超出 1GB 上限）")
                }

                var downloaded = 0L
                val buf = ByteArray(64 * 1024)
                var lastReportMs = 0L
                body.byteStream().use { input ->
                    FileOutputStream(partFile).use { output ->
                        while (true) {
                            currentCoroutineContext().ensureActive()
                            val read = input.read(buf)
                            if (read == -1) break
                            output.write(buf, 0, read)
                            downloaded += read
                            if (downloaded > MAX_APK_SIZE_BYTES) {
                                throw IOException("Downloaded APK exceeds size limit")
                            }
                            val now = System.currentTimeMillis()
                            if (now - lastReportMs >= 80L || (totalBytes > 0L && downloaded >= totalBytes)) {
                                lastReportMs = now
                                onProgress(downloaded, totalBytes)
                            }
                        }
                        output.fd.sync()
                    }
                }
                onProgress(downloaded, totalBytes.coerceAtLeast(downloaded))
            }

            if (partFile.length() <= 0L) {
                runCatching { partFile.delete() }
                return@withContext ApkDownloadResult.Failed("下载得到的安装包为空文件")
            }

            var verified = false
            if (!expectedSha256.isNullOrBlank()) {
                val actual = computeFileSha256(partFile)
                if (!actual.equals(expectedSha256, ignoreCase = true)) {
                    runCatching { partFile.delete() }
                    return@withContext ApkDownloadResult.Failed("SHA-256 校验失败，已删除损坏的安装包，请重试或切换镜像")
                }
                verified = true
            }

            if (targetFile.exists()) targetFile.delete()
            if (!partFile.renameTo(targetFile)) {
                partFile.copyTo(targetFile, overwrite = true)
                runCatching { partFile.delete() }
            }
            ApkDownloadResult.Success(file = targetFile, sha256Verified = verified)
        } catch (ce: CancellationException) {
            runCatching { partFile.delete() }
            runCatching { targetFile.delete() }
            throw ce
        } catch (t: Throwable) {
            runCatching { partFile.delete() }
            runCatching { targetFile.delete() }
            val msg = t.message?.takeIf { it.isNotBlank() } ?: t::class.java.simpleName
            ApkDownloadResult.Failed("下载中断：$msg", t)
        }
    }

    private fun fetchSha256Sidecar(
        sidecarAsset: ReleaseAsset,
        apkFileName: String,
        mirrorPrefix: String,
    ): String? {
        return runCatching {
            val url = applyMirrorPrefix(sidecarAsset.downloadUrl, mirrorPrefix)
            val req = Request.Builder()
                .url(url)
                .header("User-Agent", "TypeNeo-Android-Updater")
                .get()
                .build()
            httpClient.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) return@use null
                val text = resp.body?.string().orEmpty()
                extractSha256FromText(text, apkFileName)
            }
        }.getOrNull()
    }

    fun canRequestPackageInstalls(): Boolean {
        return Build.VERSION.SDK_INT < Build.VERSION_CODES.O || context.packageManager.canRequestPackageInstalls()
    }

    fun createUnknownSourcesSettingsIntent(): Intent {
        return Intent(
            Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
            Uri.parse("package:${context.packageName}"),
        ).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
    }

    fun buildInstallIntent(apkFile: File): Intent {
        val uri = FileProvider.getUriForFile(
            context,
            "${context.packageName}.fileprovider",
            apkFile,
        )
        return Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, "application/vnd.android.package-archive")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
    }

    fun buildBrowserDownloadIntent(
        releaseInfo: UpdateReleaseInfo,
        mirrorPrefix: String = getMirrorPrefix(),
    ): Intent {
        val targetUrl = releaseInfo.apkAsset?.downloadUrl?.let { applyMirrorPrefix(it, mirrorPrefix) }
            ?: releaseInfo.htmlUrl.ifBlank { RELEASES_PAGE_URL }
        return Intent(Intent.ACTION_VIEW, Uri.parse(targetUrl)).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
    }

    companion object {
        const val LATEST_RELEASE_API_URL = "https://api.github.com/repos/fusangKBZ/TypeNeo/releases/latest"
        const val RELEASES_PAGE_URL = "https://github.com/fusangKBZ/TypeNeo/releases/latest"

        const val PREFS_NAME = "typeneo_update_prefs"
        const val KEY_LAST_CHECK_MS = "lastUpdateCheckMs"
        const val KEY_MIRROR_PREFIX = "updateMirrorPrefix"
        const val KEY_CACHED_LATEST_TAG = "cachedLatestTag"
        const val KEY_CACHED_HAS_UPDATE = "cachedHasUpdate"
        const val KEY_IGNORED_VERSION = "ignoredVersion"

        const val UPDATES_CACHE_SUBDIR = "updates"
        const val DAILY_CHECK_INTERVAL_MS = 24L * 60L * 60L * 1000L
        const val MAX_APK_SIZE_BYTES = 1024L * 1024L * 1024L

        val MIRROR_PRESETS: List<Pair<String, String>> = listOf(
            "官方直连" to "",
            "gh-proxy.com" to "https://gh-proxy.com/",
            "ghproxy.net" to "https://ghproxy.net/",
        )

        private val SHA256_REGEX = Regex("(?i)\\b[0-9a-f]{64}\\b")
        private val NON_FILE_TOKEN_REGEX = Regex("[^A-Za-z0-9._-]+")

        fun defaultHttpClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(8, TimeUnit.SECONDS)
            .readTimeout(15, TimeUnit.SECONDS)
            .writeTimeout(10, TimeUnit.SECONDS)
            .build()

        fun stripVersionPrefix(version: String): String {
            var s = version.trim()
            while (s.startsWith('v', ignoreCase = true) && s.length > 1 && s[1].isDigit()) {
                s = s.substring(1)
            }
            return s
        }

        fun parseSemVer(raw: String): ParsedSemVer {
            val withoutPrefix = stripVersionPrefix(raw)
            val withoutBuild = withoutPrefix.substringBefore('+').trim()
            val dashIdx = withoutBuild.indexOf('-')
            val corePart = if (dashIdx >= 0) withoutBuild.substring(0, dashIdx) else withoutBuild
            val prePart = if (dashIdx >= 0) withoutBuild.substring(dashIdx + 1).trim().takeIf { it.isNotEmpty() } else null
            val coreNums = corePart.split('.')
                .filter { it.isNotBlank() }
                .map { seg ->
                    val digits = seg.takeWhile { it.isDigit() }
                    digits.toIntOrNull() ?: 0
                }
            return ParsedSemVer(
                core = if (coreNums.isEmpty()) listOf(0) else coreNums,
                preRelease = prePart,
            )
        }

        /**
         * Compares two version strings (handling leading `v`/`V`, build metadata `+...`,
         * and pre-release suffixes like `-dev`, `-beta.1`).
         *
         * Returns `> 0` when [remote] is newer than [current], `< 0` when older, and `0` when equal.
         */
        fun compareVersions(current: String, remote: String): Int {
            val cur = parseSemVer(current)
            val rem = parseSemVer(remote)

            val maxLen = maxOf(cur.core.size, rem.core.size)
            for (i in 0 until maxLen) {
                val c = cur.core.getOrElse(i) { 0 }
                val r = rem.core.getOrElse(i) { 0 }
                if (r != c) return r.compareTo(c)
            }

            // Same core version: stable release > pre-release (SemVer 2.0.0)
            val curPre = cur.preRelease
            val remPre = rem.preRelease
            if (curPre == null && remPre == null) return 0
            if (curPre != null && remPre == null) return 1
            if (curPre == null && remPre != null) return -1

            val curIds = curPre!!.split('.')
            val remIds = remPre!!.split('.')
            val maxIds = maxOf(curIds.size, remIds.size)
            for (i in 0 until maxIds) {
                if (i >= remIds.size) return -1
                if (i >= curIds.size) return 1
                val cId = curIds[i]
                val rId = remIds[i]
                if (cId == rId) continue
                val cNum = cId.toIntOrNull()
                val rNum = rId.toIntOrNull()
                return when {
                    cNum != null && rNum != null -> rNum.compareTo(cNum)
                    cNum != null && rNum == null -> 1 // numeric < alphanumeric in SemVer
                    cNum == null && rNum != null -> -1
                    else -> rId.lowercase(Locale.ROOT).compareTo(cId.lowercase(Locale.ROOT))
                }
            }
            return 0
        }

        fun isValidMirrorPrefix(mirrorPrefix: String): Boolean {
            val trimmed = mirrorPrefix.trim()
            if (trimmed.isEmpty()) return true
            if (trimmed.contains("://")) {
                return trimmed.startsWith("https://", ignoreCase = true) ||
                    trimmed.startsWith("http://", ignoreCase = true)
            }
            if (trimmed.contains(':') && !trimmed.substringAfter(':').all { it.isDigit() || it == '/' }) {
                return false
            }
            return !trimmed.any { it.isWhitespace() }
        }

        fun normalizeMirrorPrefix(mirrorPrefix: String): String {
            val trimmed = mirrorPrefix.trim()
            if (trimmed.isEmpty()) return ""
            if (!isValidMirrorPrefix(trimmed)) return ""
            val withScheme = if (trimmed.contains("://")) trimmed else "https://$trimmed"
            return if (withScheme.endsWith("/") || withScheme.endsWith("=")) withScheme else "$withScheme/"
        }

        fun applyMirrorPrefix(rawUrl: String, mirrorPrefix: String): String {
            val url = rawUrl.trim()
            if (url.isEmpty()) return ""
            val prefix = normalizeMirrorPrefix(mirrorPrefix)
            if (prefix.isEmpty()) return url
            if (url.startsWith(prefix, ignoreCase = true)) return url
            return "$prefix$url"
        }

        fun selectPreferredApkAsset(assets: List<ReleaseAsset>): ReleaseAsset? {
            val apks = assets.filter { it.name.trim().lowercase(Locale.ROOT).endsWith(".apk") }
            if (apks.isEmpty()) return null
            return apks.maxByOrNull { asset ->
                val lower = asset.name.lowercase(Locale.ROOT)
                var score = 0
                // Release / installability tier takes precedence over ABI bonus
                if ("release" in lower) score += 50
                if ("signed" in lower && "unsigned" !in lower) score += 10
                if ("debug" in lower) score -= 200
                if ("unsigned" in lower) score -= 300
                // ABI preference within the same tier
                if ("arm64-v8a" in lower || "arm64" in lower || "aarch64" in lower) score += 100
                if ("x86" in lower) score -= 80
                if ("armeabi" in lower) score -= 40
                score
            }
        }

        fun selectSha256Asset(assets: List<ReleaseAsset>, apkAsset: ReleaseAsset?): ReleaseAsset? {
            val sidecars = assets.filter {
                val lower = it.name.trim().lowercase(Locale.ROOT)
                lower.endsWith(".sha256") || lower.endsWith(".sha256sum")
            }
            if (sidecars.isEmpty()) return null
            if (apkAsset != null) {
                val exact = sidecars.firstOrNull {
                    it.name.equals("${apkAsset.name}.sha256", ignoreCase = true) ||
                        it.name.equals("${apkAsset.name}.sha256sum", ignoreCase = true)
                }
                if (exact != null) return exact
                val prefixMatch = sidecars.firstOrNull {
                    val base = apkAsset.name.removeSuffix(".apk")
                    it.name.contains(base, ignoreCase = true)
                }
                if (prefixMatch != null) return prefixMatch
            }
            return sidecars.firstOrNull {
                val l = it.name.lowercase(Locale.ROOT)
                "arm64" in l || "release" in l
            } ?: sidecars.first()
        }

        fun extractSha256FromText(text: String, preferredFileName: String? = null): String? {
            if (text.isBlank()) return null
            val lines = text.lineSequence().toList()
            if (!preferredFileName.isNullOrBlank()) {
                for (line in lines) {
                    if (line.contains(preferredFileName, ignoreCase = true)) {
                        SHA256_REGEX.find(line)?.value?.let { return it.lowercase(Locale.ROOT) }
                    }
                }
                // Avoid grabbing a checksum belonging to a different .apk file
                val candidateLines = lines.filter { line ->
                    val mentionsApk = line.contains(".apk", ignoreCase = true)
                    !mentionsApk || line.contains(preferredFileName, ignoreCase = true)
                }
                for (line in candidateLines) {
                    if (line.contains("sha256", ignoreCase = true) || line.contains("sha-256", ignoreCase = true)) {
                        SHA256_REGEX.find(line)?.value?.let { return it.lowercase(Locale.ROOT) }
                    }
                }
                val hasAnyOtherApkHash = lines.any { line ->
                    line.contains(".apk", ignoreCase = true) &&
                        !line.contains(preferredFileName, ignoreCase = true) &&
                        SHA256_REGEX.containsMatchIn(line)
                }
                if (hasAnyOtherApkHash) return null
                return candidateLines.firstNotNullOfOrNull { SHA256_REGEX.find(it)?.value?.lowercase(Locale.ROOT) }
            }
            for (line in lines) {
                if (line.contains("sha256", ignoreCase = true) || line.contains("sha-256", ignoreCase = true) || line.contains(".apk", ignoreCase = true)) {
                    SHA256_REGEX.find(line)?.value?.let { return it.lowercase(Locale.ROOT) }
                }
            }
            return SHA256_REGEX.find(text)?.value?.lowercase(Locale.ROOT)
        }

        fun parseReleaseJson(jsonText: String, currentVersion: String): UpdateReleaseInfo {
            val root = JSONObject(jsonText)
            val tagName = root.optString("tag_name", "").trim()
            val title = root.optString("name", "").trim().ifBlank { tagName }
            val body = root.optString("body", "")
            val htmlUrl = root.optString("html_url", "").trim().ifBlank { RELEASES_PAGE_URL }

            val assetsArr = root.optJSONArray("assets") ?: JSONArray()
            val assets = buildList(assetsArr.length()) {
                for (i in 0 until assetsArr.length()) {
                    val obj = assetsArr.optJSONObject(i) ?: continue
                    val name = obj.optString("name", "").trim()
                    val dlUrl = obj.optString("browser_download_url", "").trim()
                    val size = obj.optLong("size", 0L)
                    if (name.isNotBlank() && dlUrl.isNotBlank()) {
                        add(ReleaseAsset(name = name, downloadUrl = dlUrl, sizeBytes = size))
                    }
                }
            }

            val apkAsset = selectPreferredApkAsset(assets)
            val sha256Asset = selectSha256Asset(assets, apkAsset)
            val inlineSha256 = extractSha256FromText(body, apkAsset?.name)
            val hasUpdate = tagName.isNotBlank() && compareVersions(currentVersion, tagName) > 0

            return UpdateReleaseInfo(
                tagName = tagName,
                versionName = stripVersionPrefix(tagName),
                title = title,
                body = body,
                htmlUrl = htmlUrl,
                apkAsset = apkAsset,
                sha256SidecarAsset = sha256Asset,
                expectedSha256 = inlineSha256,
                hasUpdate = hasUpdate,
            )
        }

        fun computeFileSha256(file: File): String {
            val digest = MessageDigest.getInstance("SHA-256")
            val buf = ByteArray(64 * 1024)
            FileInputStream(file).use { fis ->
                while (true) {
                    val read = fis.read(buf)
                    if (read == -1) break
                    digest.update(buf, 0, read)
                }
            }
            return digest.digest().joinToString("") { "%02x".format(Locale.ROOT, it) }
        }

        fun verifyFileSha256(file: File, expectedHex: String): Boolean {
            if (!file.isFile || expectedHex.isBlank()) return false
            return computeFileSha256(file).equals(expectedHex.trim(), ignoreCase = true)
        }

        fun sanitizeFileToken(raw: String): String {
            val cleaned = raw.trim().replace(NON_FILE_TOKEN_REGEX, "_").trim('_', '.')
            return cleaned.ifBlank { "latest" }
        }
    }
}
