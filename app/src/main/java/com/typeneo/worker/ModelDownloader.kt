package com.typeneo.worker

import okhttp3.Call
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

enum class ModelPackKind {
    OFFLINE_ASR,
    OFFLINE_SLM,
}

data class ModelPackSpec(
    val packId: String,
    val kind: ModelPackKind,
    val version: String,
    val downloadUrl: String,
    val fileName: String,
    val expectedSha256Hex: String,
    val expectedBytes: Long? = null,
) {
    val normalizedSha256: String get() = expectedSha256Hex.trim().lowercase()
}

fun interface DownloadProgressListener {
    fun onProgress(packId: String, downloadedBytes: Long, totalBytes: Long)
}

sealed interface DownloadResult {
    data class Success(
        val packId: String,
        val targetFile: File,
        val sha256Hex: String,
        val sizeBytes: Long,
    ) : DownloadResult

    data class Cancelled(val packId: String) : DownloadResult

    data class Failed(
        val packId: String,
        val reason: String,
        val cause: Throwable? = null,
    ) : DownloadResult
}

/**
 * Local-only registry tracking downloaded optional offline model packs.
 * Performs ZERO network access and NEVER triggers silent downloads.
 */
class ModelPackRegistry(
    val modelsDir: File,
) {
    fun targetFileFor(spec: ModelPackSpec): File = File(modelsDir, spec.fileName)
    fun tempFileFor(spec: ModelPackSpec): File = File(modelsDir, "${spec.fileName}.tmp")
    fun metadataFileFor(spec: ModelPackSpec): File = File(modelsDir, "${spec.packId}.ready.json")

    fun isPackReady(spec: ModelPackSpec): Boolean = getReadyPackFile(spec) != null

    fun getReadyPackFile(spec: ModelPackSpec): File? {
        val target = targetFileFor(spec)
        val meta = metadataFileFor(spec)
        if (!target.isFile || !meta.isFile) return null
        val size = target.length()
        if (size <= 0L) return null
        if (spec.expectedBytes != null && spec.expectedBytes > 0L && size != spec.expectedBytes) {
            return null
        }
        return runCatching {
            val obj = JSONObject(meta.readText(Charsets.UTF_8))
            val match = obj.optString("packId") == spec.packId &&
                obj.optString("kind") == spec.kind.name &&
                obj.optString("version") == spec.version &&
                obj.optString("fileName") == spec.fileName &&
                obj.optString("sha256").lowercase() == spec.normalizedSha256 &&
                obj.optLong("sizeBytes", -1L) == size
            if (match) target else null
        }.getOrNull()
    }

    fun isKindReady(kind: ModelPackKind): Boolean {
        if (!modelsDir.isDirectory) return false
        val metaFiles = modelsDir.listFiles { f -> f.isFile && f.name.endsWith(".ready.json") }
            ?: return false
        return metaFiles.any { meta ->
            runCatching {
                val obj = JSONObject(meta.readText(Charsets.UTF_8))
                if (obj.optString("kind") != kind.name) return@runCatching false
                val fileName = obj.optString("fileName", "")
                val expectedSize = obj.optLong("sizeBytes", -1L)
                if (fileName.isBlank() || expectedSize <= 0L) return@runCatching false
                val file = File(modelsDir, fileName)
                file.isFile && file.length() == expectedSize
            }.getOrDefault(false)
        }
    }

    fun markPackReady(spec: ModelPackSpec, targetFile: File, sha256Hex: String, sizeBytes: Long) {
        modelsDir.mkdirs()
        val obj = JSONObject()
            .put("packId", spec.packId)
            .put("kind", spec.kind.name)
            .put("version", spec.version)
            .put("fileName", spec.fileName)
            .put("sha256", sha256Hex.lowercase())
            .put("sizeBytes", sizeBytes)
        val metaFile = metadataFileFor(spec)
        val tmpMeta = File(modelsDir, "${metaFile.name}.tmp")
        tmpMeta.writeText(obj.toString(), Charsets.UTF_8)
        moveAtomically(tmpMeta, metaFile)
    }

    fun deletePack(spec: ModelPackSpec): Boolean {
        var deleted = false
        val tmp = tempFileFor(spec)
        if (tmp.exists()) deleted = tmp.delete() || deleted
        val meta = metadataFileFor(spec)
        if (meta.exists()) deleted = meta.delete() || deleted
        val target = targetFileFor(spec)
        if (target.exists()) deleted = target.delete() || deleted
        return deleted
    }

    /**
     * Deletes every ready pack metadata + payload + temp file matching [kind].
     * Returns the count of pack entries removed.
     */
    fun deletePacksByKind(kind: ModelPackKind): Int {
        if (!modelsDir.isDirectory) return 0
        val metaFiles = modelsDir.listFiles { f -> f.isFile && f.name.endsWith(".ready.json") }
            ?: return 0
        var removed = 0
        for (meta in metaFiles) {
            val matches = runCatching {
                val obj = JSONObject(meta.readText(Charsets.UTF_8))
                if (obj.optString("kind") != kind.name) {
                    null
                } else {
                    obj.optString("fileName", "")
                }
            }.getOrNull() ?: continue

            if (matches.isNotBlank()) {
                val payload = File(modelsDir, matches)
                val tmp = File(modelsDir, "$matches.tmp")
                if (tmp.exists()) tmp.delete()
                if (payload.exists()) payload.delete()
            }
            if (meta.delete()) removed++
        }
        return removed
    }
}

/**
 * Explicit user-initiated model pack downloader.
 *
 * Security & privacy invariants:
 * - ZERO silent downloads: [downloadPack] strictly rejects `userInitiated = false`.
 * - Streams to `.tmp` file with progress reporting and cancellation support.
 * - Verifies SHA-256 (and optional exact byte size) before atomically renaming to final target.
 * - Deletes `.tmp` on any failure, checksum mismatch, or cancellation.
 */
class ModelDownloader(
    private val registry: ModelPackRegistry,
    private val httpClient: OkHttpClient = defaultDownloadHttpClient(),
) {
    private class ActiveDownload(
        val cancelled: AtomicBoolean = AtomicBoolean(false),
        @Volatile var call: Call? = null,
    )

    private val activeDownloads = ConcurrentHashMap<String, ActiveDownload>()

    fun downloadPack(
        spec: ModelPackSpec,
        userInitiated: Boolean,
        listener: DownloadProgressListener? = null,
    ): DownloadResult {
        if (!userInitiated) {
            return DownloadResult.Failed(
                packId = spec.packId,
                reason = "USER_INITIATION_REQUIRED: Silent background model downloads are forbidden",
            )
        }
        if (spec.downloadUrl.isBlank()) {
            return DownloadResult.Failed(spec.packId, "INVALID_URL")
        }
        if (!SHA256_HEX_REGEX.matches(spec.normalizedSha256)) {
            return DownloadResult.Failed(spec.packId, "INVALID_EXPECTED_SHA256")
        }
        if (spec.fileName.isBlank() || spec.fileName.contains("..") || spec.fileName.contains('/') || spec.fileName.contains('\\')) {
            return DownloadResult.Failed(spec.packId, "INVALID_FILE_NAME")
        }

        val state = ActiveDownload()
        if (activeDownloads.putIfAbsent(spec.packId, state) != null) {
            return DownloadResult.Failed(spec.packId, "DOWNLOAD_ALREADY_IN_PROGRESS")
        }

        val tmpFile = registry.tempFileFor(spec)
        val targetFile = registry.targetFileFor(spec)
        try {
            registry.modelsDir.mkdirs()
            if (tmpFile.exists()) tmpFile.delete()

            val request = Request.Builder()
                .url(spec.downloadUrl)
                .get()
                .build()
            val call = httpClient.newCall(request)
            state.call = call
            if (state.cancelled.get()) {
                call.cancel()
                return DownloadResult.Cancelled(spec.packId)
            }

            call.execute().use { response ->
                if (state.cancelled.get()) {
                    safeDelete(tmpFile)
                    return DownloadResult.Cancelled(spec.packId)
                }
                if (!response.isSuccessful) {
                    safeDelete(tmpFile)
                    return DownloadResult.Failed(
                        spec.packId,
                        "HTTP_${response.code}: ${response.message}",
                    )
                }
                val body = response.body ?: run {
                    safeDelete(tmpFile)
                    return DownloadResult.Failed(spec.packId, "EMPTY_RESPONSE_BODY")
                }

                val declaredTotal = body.contentLength()
                val totalBytes = if (declaredTotal > 0L) declaredTotal else (spec.expectedBytes ?: -1L)
                val digest = MessageDigest.getInstance("SHA-256")
                var downloaded = 0L

                var cancelledInLoop = false
                body.byteStream().use { input ->
                    FileOutputStream(tmpFile).use { output ->
                        val buffer = ByteArray(STREAM_BUFFER_SIZE)
                        while (true) {
                            if (state.cancelled.get()) {
                                cancelledInLoop = true
                                break
                            }
                            val read = input.read(buffer)
                            if (read == -1) break
                            if (read > 0) {
                                output.write(buffer, 0, read)
                                digest.update(buffer, 0, read)
                                downloaded += read
                                listener?.onProgress(spec.packId, downloaded, totalBytes)
                            }
                        }
                        if (!cancelledInLoop) {
                            output.flush()
                            try {
                                output.fd.sync()
                            } catch (_: Throwable) {
                            }
                        }
                    }
                }

                if (cancelledInLoop || state.cancelled.get()) {
                    safeDelete(tmpFile)
                    return DownloadResult.Cancelled(spec.packId)
                }

                if (spec.expectedBytes != null && spec.expectedBytes > 0L && downloaded != spec.expectedBytes) {
                    safeDelete(tmpFile)
                    return DownloadResult.Failed(
                        spec.packId,
                        "SIZE_MISMATCH: expected=${spec.expectedBytes} actual=$downloaded",
                    )
                }

                val actualSha256 = digest.digest().toHexLower()
                if (actualSha256 != spec.normalizedSha256) {
                    safeDelete(tmpFile)
                    return DownloadResult.Failed(
                        spec.packId,
                        "SHA256_MISMATCH: expected=${spec.normalizedSha256} actual=$actualSha256",
                    )
                }

                moveAtomically(tmpFile, targetFile)
                registry.markPackReady(
                    spec = spec,
                    targetFile = targetFile,
                    sha256Hex = actualSha256,
                    sizeBytes = downloaded,
                )
                return DownloadResult.Success(
                    packId = spec.packId,
                    targetFile = targetFile,
                    sha256Hex = actualSha256,
                    sizeBytes = downloaded,
                )
            }
        } catch (e: IOException) {
            safeDelete(tmpFile)
            return if (state.cancelled.get()) {
                DownloadResult.Cancelled(spec.packId)
            } else {
                DownloadResult.Failed(spec.packId, "IO_ERROR: ${e.message ?: e::class.java.simpleName}", e)
            }
        } catch (e: Throwable) {
            safeDelete(tmpFile)
            return if (state.cancelled.get()) {
                DownloadResult.Cancelled(spec.packId)
            } else {
                DownloadResult.Failed(spec.packId, "DOWNLOAD_ERROR: ${e.message ?: e::class.java.simpleName}", e)
            }
        } finally {
            state.call = null
            activeDownloads.remove(spec.packId, state)
        }
    }

    fun cancel(packId: String): Boolean {
        val state = activeDownloads[packId] ?: return false
        state.cancelled.set(true)
        state.call?.cancel()
        return true
    }

    fun isDownloading(packId: String): Boolean = activeDownloads.containsKey(packId)

    private fun safeDelete(file: File) {
        try {
            if (file.exists()) file.delete()
        } catch (_: Throwable) {
        }
    }

    companion object {
        private const val STREAM_BUFFER_SIZE = 16 * 1024
        private val SHA256_HEX_REGEX = Regex("^[0-9a-f]{64}$")

        fun defaultDownloadHttpClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(10, TimeUnit.SECONDS)
            .readTimeout(60, TimeUnit.SECONDS)
            .writeTimeout(10, TimeUnit.SECONDS)
            .build()

        internal fun sha256Hex(bytes: ByteArray): String {
            return MessageDigest.getInstance("SHA-256").digest(bytes).toHexLower()
        }
    }
}

/**
 * [WorkerAsrBackend] wrapper that checks [ModelPackRegistry] readiness before instantiating
 * the heavy native/ONNX backend. Gracefully reports unavailable when the pack is not downloaded.
 */
class ManifestCheckedAsrBackend(
    private val registry: ModelPackRegistry,
    private val spec: ModelPackSpec,
    private val delegateFactory: (modelFile: File) -> WorkerAsrBackend,
) : WorkerAsrBackend {

    private val lock = Any()
    @Volatile private var delegate: WorkerAsrBackend? = null

    override val isReady: Boolean
        get() {
            val file = registry.getReadyPackFile(spec) ?: return false
            val existing = synchronized(lock) { delegate }
            return existing?.isReady ?: file.isFile
        }

    override fun onAudioChunk(
        voiceTxnId: Long,
        captureId: Long,
        chunk: ByteArray,
        length: Int,
        hotwords: List<String>,
    ): String? {
        val backend = getOrCreateDelegate() ?: return null
        return backend.onAudioChunk(voiceTxnId, captureId, chunk, length, hotwords)
    }

    override fun finalizeSession(
        voiceTxnId: Long,
        captureId: Long,
        pcmBytes: ByteArray,
        hotwords: List<String>,
        droppedFramesAck: Long,
    ): String {
        val backend = getOrCreateDelegate()
            ?: throw IllegalStateException("MODEL_PACK_NOT_READY: ${spec.packId}")
        return backend.finalizeSession(voiceTxnId, captureId, pcmBytes, hotwords, droppedFramesAck)
    }

    override fun release() {
        val existing = synchronized(lock) {
            val current = delegate
            delegate = null
            current
        }
        existing?.release()
    }

    private fun getOrCreateDelegate(): WorkerAsrBackend? {
        val file = registry.getReadyPackFile(spec) ?: return null
        return synchronized(lock) {
            val existing = delegate
            if (existing != null) return@synchronized existing
            val created = delegateFactory(file)
            delegate = created
            created
        }
    }
}

private fun ByteArray.toHexLower(): String {
    val chars = "0123456789abcdef"
    val out = CharArray(size * 2)
    for (i in indices) {
        val v = this[i].toInt() and 0xFF
        out[i * 2] = chars[v ushr 4]
        out[i * 2 + 1] = chars[v and 0x0F]
    }
    return String(out)
}

private fun moveAtomically(src: File, dst: File) {
    dst.parentFile?.mkdirs()
    try {
        Files.move(
            src.toPath(),
            dst.toPath(),
            StandardCopyOption.REPLACE_EXISTING,
            StandardCopyOption.ATOMIC_MOVE,
        )
    } catch (_: AtomicMoveNotSupportedException) {
        try {
            Files.move(src.toPath(), dst.toPath(), StandardCopyOption.REPLACE_EXISTING)
        } catch (_: Throwable) {
            if (dst.exists()) dst.delete()
            if (!src.renameTo(dst)) {
                throw IOException("Failed to rename ${src.absolutePath} to ${dst.absolutePath}")
            }
        }
    }
}
