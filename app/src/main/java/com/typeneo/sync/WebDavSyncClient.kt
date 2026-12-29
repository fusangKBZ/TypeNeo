package com.typeneo.sync

import okhttp3.Credentials
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.IOException
import java.util.concurrent.TimeUnit

data class WebDavConfig(
    val serverUrl: String,
    val username: String,
    val password: String,
    val allowInsecureHttp: Boolean = false,
)

/**
 * Minimal OkHttp-based WebDAV client supporting `PROPFIND`, `MKCOL`, `GET`, and `PUT`
 * with Basic Auth. Enforces HTTPS by default; plain HTTP requires explicit opt-in for LAN NAS.
 */
class WebDavSyncClient(
    private val httpClient: OkHttpClient = defaultClient(),
) {
    sealed class DavResult<out T> {
        data class Ok<T>(val value: T) : DavResult<T>()
        data class Err(val code: Int, val message: String) : DavResult<Nothing>()
    }

    fun validateUrl(url: String, allowInsecureHttp: Boolean): String? {
        val trimmed = url.trim().trimEnd('/')
        if (trimmed.isEmpty()) return "请输入 WebDAV 服务器地址"
        val lower = trimmed.lowercase()
        return when {
            lower.startsWith("https://") -> null
            lower.startsWith("http://") && allowInsecureHttp -> null
            lower.startsWith("http://") -> "默认仅允许 HTTPS；如使用局域网 NAS，请开启允许 HTTP 选项"
            else -> "服务器地址必须以 https:// 开头"
        }
    }

    fun propfind(cfg: WebDavConfig, relativePath: String = ""): DavResult<Int> {
        validateUrl(cfg.serverUrl, cfg.allowInsecureHttp)?.let {
            return DavResult.Err(-1, it)
        }
        val url = joinUrl(cfg.serverUrl, relativePath)
        val req = Request.Builder()
            .url(url)
            .header("Authorization", Credentials.basic(cfg.username, cfg.password, Charsets.UTF_8))
            .header("Depth", "0")
            .method("PROPFIND", ByteArray(0).toRequestBody(XML_MEDIA_TYPE))
            .build()
        return executeCode(req, acceptedCodes = setOf(200, 207))
    }

    fun mkcol(cfg: WebDavConfig, dirName: String): DavResult<Int> {
        validateUrl(cfg.serverUrl, cfg.allowInsecureHttp)?.let {
            return DavResult.Err(-1, it)
        }
        val url = joinUrl(cfg.serverUrl, dirName.trim('/')) + "/"
        val req = Request.Builder()
            .url(url)
            .header("Authorization", Credentials.basic(cfg.username, cfg.password, Charsets.UTF_8))
            .method("MKCOL", ByteArray(0).toRequestBody(null))
            .build()
        // 201 Created, 405 Method Not Allowed (already exists on standard WebDAV servers), 301/200 ok
        return executeCode(req, acceptedCodes = setOf(200, 201, 204, 301, 405))
    }

    fun putBytes(cfg: WebDavConfig, relativePath: String, bytes: ByteArray): DavResult<Int> {
        validateUrl(cfg.serverUrl, cfg.allowInsecureHttp)?.let {
            return DavResult.Err(-1, it)
        }
        val url = joinUrl(cfg.serverUrl, relativePath)
        val req = Request.Builder()
            .url(url)
            .header("Authorization", Credentials.basic(cfg.username, cfg.password, Charsets.UTF_8))
            .put(bytes.toRequestBody(OCTET_MEDIA_TYPE))
            .build()
        return executeCode(req, acceptedCodes = setOf(200, 201, 204))
    }

    fun getBytes(cfg: WebDavConfig, relativePath: String): DavResult<ByteArray?> {
        validateUrl(cfg.serverUrl, cfg.allowInsecureHttp)?.let {
            return DavResult.Err(-1, it)
        }
        val url = joinUrl(cfg.serverUrl, relativePath)
        val req = Request.Builder()
            .url(url)
            .header("Authorization", Credentials.basic(cfg.username, cfg.password, Charsets.UTF_8))
            .get()
            .build()
        return try {
            httpClient.newCall(req).execute().use { resp ->
                when (resp.code) {
                    200 -> DavResult.Ok(resp.body?.bytes() ?: ByteArray(0))
                    404 -> DavResult.Ok(null)
                    else -> DavResult.Err(resp.code, "HTTP ${resp.code} ${resp.message}")
                }
            }
        } catch (e: IOException) {
            DavResult.Err(-2, e.message ?: "网络异常")
        }
    }

    private fun executeCode(req: Request, acceptedCodes: Set<Int>): DavResult<Int> = try {
        httpClient.newCall(req).execute().use { resp ->
            if (resp.code in acceptedCodes) {
                DavResult.Ok(resp.code)
            } else {
                DavResult.Err(resp.code, "HTTP ${resp.code} ${resp.message}")
            }
        }
    } catch (e: IOException) {
        DavResult.Err(-2, e.message ?: "网络异常")
    }

    companion object {
        private val XML_MEDIA_TYPE = "application/xml; charset=utf-8".toMediaType()
        private val OCTET_MEDIA_TYPE = "application/octet-stream".toMediaType()

        fun defaultClient(): OkHttpClient = OkHttpClient.Builder()
            .followSslRedirects(false)
            .connectTimeout(10, TimeUnit.SECONDS)
            .readTimeout(30, TimeUnit.SECONDS)
            .writeTimeout(30, TimeUnit.SECONDS)
            .build()

        fun joinUrl(base: String, relative: String): String {
            val b = base.trim().trimEnd('/')
            val r = relative.trim().trimStart('/')
            return if (r.isEmpty()) b else "$b/$r"
        }
    }
}
