package com.typeneo.worker

import okhttp3.Call
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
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
    OFFLINE_STREAMING_ASR,
    OFFLINE_SLM,
    OFFLINE_SPEAKER_ID,
}

data class ModelPackCompanionFile(
    val fileName: String,
    val downloadUrl: String,
    val fallbackUrls: List<String> = emptyList(),
    val expectedSha256Hex: String,
    val expectedBytes: Long? = null,
) {
    val normalizedSha256: String get() = expectedSha256Hex.trim().lowercase()
}

data class ReadyCompanionFile(
    val fileName: String,
    val sha256Hex: String,
    val sizeBytes: Long,
)

data class ModelPackSpec(
    val packId: String,
    val kind: ModelPackKind,
    val version: String,
    val downloadUrl: String,
    val fileName: String,
    val expectedSha256Hex: String,
    val expectedBytes: Long? = null,
    val fallbackUrls: List<String> = emptyList(),
    val companionFiles: List<ModelPackCompanionFile> = emptyList(),
) {
    val normalizedSha256: String get() = expectedSha256Hex.trim().lowercase()
}

/**
 * Verified catalog of optional downloadable offline model packs and default dual mirrors.
 */
object OfflineModelCatalog {
    const val SENSEVOICE_PACK_ID = "sensevoice_small_int8_2024_07_17"
    const val SENSEVOICE_VERSION = "2024-07-17"
    const val SENSEVOICE_MODEL_FILE = "sensevoice_model.int8.onnx"
    const val SENSEVOICE_MODEL_SHA256 = "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51"
    const val SENSEVOICE_MODEL_BYTES = 239_233_841L
    const val SENSEVOICE_TOKENS_FILE = "sensevoice_tokens.txt"
    const val SENSEVOICE_TOKENS_SHA256 = "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc"
    const val SENSEVOICE_TOKENS_BYTES = 315_894L

    const val CAMPPLUS_PACK_ID = "3dspeaker_campplus_zh_cn_16k"
    const val CAMPPLUS_VERSION = "1.0"
    const val CAMPPLUS_MODEL_FILE = "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
    const val CAMPPLUS_MODEL_SHA256 = "e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25"
    const val CAMPPLUS_MODEL_BYTES = 28_281_139L

    const val STREAMING_ZH_14M_PACK_ID = "zipformer_zh_14m_int8_2023_02_23"
    const val STREAMING_ZH_14M_VERSION = "2023-02-23"
    const val STREAMING_ENCODER_FILE = "streaming_zipformer_encoder.int8.onnx"
    const val STREAMING_ENCODER_REMOTE = "encoder-epoch-99-avg-1.int8.onnx"
    const val STREAMING_ENCODER_SHA256 = "1c556ea57cec304e55ec4b72e52c1cc098bb01476ed7d90f3de939fe126487b1"
    const val STREAMING_ENCODER_BYTES = 21_621_684L
    const val STREAMING_DECODER_FILE = "streaming_zipformer_decoder.int8.onnx"
    const val STREAMING_DECODER_REMOTE = "decoder-epoch-99-avg-1.int8.onnx"
    const val STREAMING_DECODER_SHA256 = "22f123bb8cba9b38974b3df18a3f45e7081f4985ebb2e075d9f21f618c468bbf"
    const val STREAMING_DECODER_BYTES = 1_888_682L
    const val STREAMING_JOINER_FILE = "streaming_zipformer_joiner.int8.onnx"
    const val STREAMING_JOINER_REMOTE = "joiner-epoch-99-avg-1.int8.onnx"
    const val STREAMING_JOINER_SHA256 = "a7cf9d82757bdcf786059454495a9ca95e4bd7347f72473fc08d794475c36169"
    const val STREAMING_JOINER_BYTES = 1_795_562L
    const val STREAMING_TOKENS_FILE = "streaming_zipformer_tokens.txt"
    const val STREAMING_TOKENS_REMOTE = "tokens.txt"
    const val STREAMING_TOKENS_SHA256 = "8b294db9045d6e5f94647f4c1eec1af4da143a75053c399611444b378ff966ac"
    const val STREAMING_TOKENS_BYTES = 48_697L

    val DEFAULT_MIRROR_BASES: List<String> = listOf(
        "https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main",
        "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main",
    )

    val DEFAULT_STREAMING_MIRROR_BASES: List<String> = listOf(
        "https://hf-mirror.com/csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/resolve/main",
        "https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23/resolve/main",
    )

    val DEFAULT_SPEAKER_MIRROR_URLS: List<String> = listOf(
        "https://hf-mirror.com/csukuangfj/speaker-embedding-models/resolve/main/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
        "https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
    )

    fun speakerEmbeddingSpec(customMirrorBaseUrl: String? = null): ModelPackSpec {
        val custom = customMirrorBaseUrl
            ?.trim()
            ?.trimEnd('/')
            ?.takeIf { it.isNotEmpty() }
        val urls = buildList {
            if (custom != null) add("$custom/$CAMPPLUS_MODEL_FILE")
            for (url in DEFAULT_SPEAKER_MIRROR_URLS) {
                add(url)
            }
        }.distinct()

        return ModelPackSpec(
            packId = CAMPPLUS_PACK_ID,
            kind = ModelPackKind.OFFLINE_SPEAKER_ID,
            version = CAMPPLUS_VERSION,
            downloadUrl = urls[0],
            fallbackUrls = urls.drop(1),
            fileName = CAMPPLUS_MODEL_FILE,
            expectedSha256Hex = CAMPPLUS_MODEL_SHA256,
            expectedBytes = CAMPPLUS_MODEL_BYTES,
        )
    }

    fun senseVoiceAsrSpec(customMirrorBaseUrl: String? = null): ModelPackSpec {
        val custom = customMirrorBaseUrl
            ?.trim()
            ?.trimEnd('/')
            ?.takeIf { it.isNotEmpty() }
        val bases = buildList {
            if (custom != null) add(custom)
            for (base in DEFAULT_MIRROR_BASES) {
                add(base.trimEnd('/'))
            }
        }.distinct()

        return ModelPackSpec(
            packId = SENSEVOICE_PACK_ID,
            kind = ModelPackKind.OFFLINE_ASR,
            version = SENSEVOICE_VERSION,
            downloadUrl = "${bases[0]}/model.int8.onnx",
            fallbackUrls = bases.drop(1).map { "$it/model.int8.onnx" },
            fileName = SENSEVOICE_MODEL_FILE,
            expectedSha256Hex = SENSEVOICE_MODEL_SHA256,
            expectedBytes = SENSEVOICE_MODEL_BYTES,
            companionFiles = listOf(
                ModelPackCompanionFile(
                    fileName = SENSEVOICE_TOKENS_FILE,
                    downloadUrl = "${bases[0]}/tokens.txt",
                    fallbackUrls = bases.drop(1).map { "$it/tokens.txt" },
                    expectedSha256Hex = SENSEVOICE_TOKENS_SHA256,
                    expectedBytes = SENSEVOICE_TOKENS_BYTES,
                ),
            ),
        )
    }

    fun streamingZipformerZh14mSpec(customMirrorBaseUrl: String? = null): ModelPackSpec {
        val custom = customMirrorBaseUrl
            ?.trim()
            ?.trimEnd('/')
            ?.takeIf { it.isNotEmpty() }
        val bases = buildList {
            if (custom != null) add(custom)
            for (base in DEFAULT_STREAMING_MIRROR_BASES) {
                add(base.trimEnd('/'))
            }
        }.distinct()

        return ModelPackSpec(
            packId = STREAMING_ZH_14M_PACK_ID,
            kind = ModelPackKind.OFFLINE_STREAMING_ASR,
            version = STREAMING_ZH_14M_VERSION,
            downloadUrl = "${bases[0]}/$STREAMING_ENCODER_REMOTE",
            fallbackUrls = bases.drop(1).map { "$it/$STREAMING_ENCODER_REMOTE" },
            fileName = STREAMING_ENCODER_FILE,
            expectedSha256Hex = STREAMING_ENCODER_SHA256,
            expectedBytes = STREAMING_ENCODER_BYTES,
            companionFiles = listOf(
                ModelPackCompanionFile(
                    fileName = STREAMING_DECODER_FILE,
                    downloadUrl = "${bases[0]}/$STREAMING_DECODER_REMOTE",
                    fallbackUrls = bases.drop(1).map { "$it/$STREAMING_DECODER_REMOTE" },
                    expectedSha256Hex = STREAMING_DECODER_SHA256,
                    expectedBytes = STREAMING_DECODER_BYTES,
                ),
                ModelPackCompanionFile(
                    fileName = STREAMING_JOINER_FILE,
                    downloadUrl = "${bases[0]}/$STREAMING_JOINER_REMOTE",
                    fallbackUrls = bases.drop(1).map { "$it/$STREAMING_JOINER_REMOTE" },
                    expectedSha256Hex = STREAMING_JOINER_SHA256,
                    expectedBytes = STREAMING_JOINER_BYTES,
                ),
                ModelPackCompanionFile(
                    fileName = STREAMING_TOKENS_FILE,
                    downloadUrl = "${bases[0]}/$STREAMING_TOKENS_REMOTE",
                    fallbackUrls = bases.drop(1).map { "$it/$STREAMING_TOKENS_REMOTE" },
                    expectedSha256Hex = STREAMING_TOKENS_SHA256,
                    expectedBytes = STREAMING_TOKENS_BYTES,
                ),
            ),
        )
    }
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
            if (!match) return@runCatching null

            if (spec.companionFiles.isNotEmpty()) {
                val metaCompanions = obj.optJSONArray("companionFiles") ?: return@runCatching null
                val recordedByName = HashMap<String, Pair<String, Long>>(metaCompanions.length())
                for (i in 0 until metaCompanions.length()) {
                    val item = metaCompanions.optJSONObject(i) ?: return@runCatching null
                    val cName = item.optString("fileName", "")
                    val cSha = item.optString("sha256", "").lowercase()
                    val cBytes = item.optLong("sizeBytes", -1L)
                    if (cName.isBlank() || cSha.isBlank() || cBytes <= 0L) return@runCatching null
                    recordedByName[cName] = cSha to cBytes
                }
                for (companion in spec.companionFiles) {
                    val cFile = File(modelsDir, companion.fileName)
                    if (!cFile.isFile) return@runCatching null
                    val cSize = cFile.length()
                    if (cSize <= 0L) return@runCatching null
                    if (companion.expectedBytes != null && companion.expectedBytes > 0L && cSize != companion.expectedBytes) {
                        return@runCatching null
                    }
                    val recorded = recordedByName[companion.fileName] ?: return@runCatching null
                    if (recorded.first != companion.normalizedSha256 || recorded.second != cSize) {
                        return@runCatching null
                    }
                }
            }
            target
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
                if (!isSafeModelFileName(fileName) || expectedSize <= 0L) return@runCatching false
                val file = File(modelsDir, fileName)
                if (!file.isFile || file.length() != expectedSize) return@runCatching false

                val companions = obj.optJSONArray("companionFiles")
                if (companions != null) {
                    for (i in 0 until companions.length()) {
                        val item = companions.optJSONObject(i) ?: return@runCatching false
                        val cName = item.optString("fileName", "")
                        val cSize = item.optLong("sizeBytes", -1L)
                        if (!isSafeModelFileName(cName) || cSize <= 0L) return@runCatching false
                        val cFile = File(modelsDir, cName)
                        if (!cFile.isFile || cFile.length() != cSize) return@runCatching false
                    }
                }
                true
            }.getOrDefault(false)
        }
    }

    fun markPackReady(
        spec: ModelPackSpec,
        targetFile: File,
        sha256Hex: String,
        sizeBytes: Long,
        companionFiles: List<ReadyCompanionFile> = emptyList(),
    ) {
        modelsDir.mkdirs()
        val obj = JSONObject()
            .put("packId", spec.packId)
            .put("kind", spec.kind.name)
            .put("version", spec.version)
            .put("fileName", spec.fileName)
            .put("sha256", sha256Hex.lowercase())
            .put("sizeBytes", sizeBytes)
        if (companionFiles.isNotEmpty()) {
            val arr = JSONArray()
            for (c in companionFiles) {
                arr.put(
                    JSONObject()
                        .put("fileName", c.fileName)
                        .put("sha256", c.sha256Hex.lowercase())
                        .put("sizeBytes", c.sizeBytes),
                )
            }
            obj.put("companionFiles", arr)
        }
        val metaFile = metadataFileFor(spec)
        val tmpMeta = File(modelsDir, "${metaFile.name}.tmp")
        tmpMeta.writeText(obj.toString(), Charsets.UTF_8)
        moveAtomically(tmpMeta, metaFile)
    }

    fun deletePack(spec: ModelPackSpec): Boolean {
        var deleted = false
        for (companion in spec.companionFiles) {
            val cTmp = File(modelsDir, "${companion.fileName}.tmp")
            if (cTmp.exists()) deleted = cTmp.delete() || deleted
            val cTarget = File(modelsDir, companion.fileName)
            if (cTarget.exists()) deleted = cTarget.delete() || deleted
        }
        val tmp = tempFileFor(spec)
        if (tmp.exists()) deleted = tmp.delete() || deleted
        val meta = metadataFileFor(spec)
        if (meta.exists()) deleted = meta.delete() || deleted
        val target = targetFileFor(spec)
        if (target.exists()) deleted = target.delete() || deleted
        return deleted
    }

    /**
     * Deletes every ready pack metadata + payload + companion + temp file matching [kind].
     * Returns the count of pack entries removed.
     */
    fun deletePacksByKind(kind: ModelPackKind): Int {
        if (!modelsDir.isDirectory) return 0
        val metaFiles = modelsDir.listFiles { f -> f.isFile && f.name.endsWith(".ready.json") }
            ?: return 0
        var removed = 0
        for (meta in metaFiles) {
            val fileNames: List<String> = runCatching {
                val obj = JSONObject(meta.readText(Charsets.UTF_8))
                if (obj.optString("kind") != kind.name) {
                    null
                } else {
                    buildList<String> {
                        val primary = obj.optString("fileName", "")
                        if (isSafeModelFileName(primary)) add(primary)
                        val companions = obj.optJSONArray("companionFiles")
                        if (companions != null) {
                            for (i in 0 until companions.length()) {
                                val item = companions.optJSONObject(i) ?: continue
                                val cName = item.optString("fileName", "")
                                if (isSafeModelFileName(cName)) add(cName)
                            }
                        }
                    }
                }
            }.getOrNull() ?: continue

            for (name in fileNames) {
                val payload = File(modelsDir, name)
                val tmp = File(modelsDir, "$name.tmp")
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

    private data class FileDownloadItem(
        val fileName: String,
        val candidateUrls: List<String>,
        val expectedSha256: String,
        val expectedBytes: Long?,
        val isPrimary: Boolean,
    )

    private sealed interface FileFetchResult {
        data class Ok(val sha256Hex: String, val sizeBytes: Long) : FileFetchResult
        data object Cancelled : FileFetchResult
        data class Failed(val reason: String, val cause: Throwable? = null) : FileFetchResult
    }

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

        val items = buildList {
            for (companion in spec.companionFiles) {
                add(
                    FileDownloadItem(
                        fileName = companion.fileName,
                        candidateUrls = (listOf(companion.downloadUrl) + companion.fallbackUrls)
                            .map { it.trim() }
                            .filter { it.isNotEmpty() }
                            .distinct(),
                        expectedSha256 = companion.normalizedSha256,
                        expectedBytes = companion.expectedBytes,
                        isPrimary = false,
                    ),
                )
            }
            add(
                FileDownloadItem(
                    fileName = spec.fileName,
                    candidateUrls = (listOf(spec.downloadUrl) + spec.fallbackUrls)
                        .map { it.trim() }
                        .filter { it.isNotEmpty() }
                        .distinct(),
                    expectedSha256 = spec.normalizedSha256,
                    expectedBytes = spec.expectedBytes,
                    isPrimary = true,
                ),
            )
        }

        val seenFileNames = HashSet<String>(items.size)
        for (item in items) {
            if (item.candidateUrls.isEmpty()) {
                return DownloadResult.Failed(spec.packId, "INVALID_URL")
            }
            if (!SHA256_HEX_REGEX.matches(item.expectedSha256)) {
                return DownloadResult.Failed(spec.packId, "INVALID_EXPECTED_SHA256")
            }
            if (!isSafeModelFileName(item.fileName) || !seenFileNames.add(item.fileName)) {
                return DownloadResult.Failed(spec.packId, "INVALID_FILE_NAME")
            }
        }

        val state = ActiveDownload()
        if (activeDownloads.putIfAbsent(spec.packId, state) != null) {
            return DownloadResult.Failed(spec.packId, "DOWNLOAD_ALREADY_IN_PROGRESS")
        }

        val allTmpFiles = items.map { File(registry.modelsDir, "${it.fileName}.tmp") }
        val movedFinalFiles = ArrayList<File>(items.size)
        var committed = false

        try {
            registry.modelsDir.mkdirs()
            allTmpFiles.forEach(::safeDelete)

            val allExpectedKnown = items.all { it.expectedBytes != null && it.expectedBytes > 0L }
            val fixedTotalExpected = if (allExpectedKnown) {
                items.sumOf { it.expectedBytes ?: 0L }
            } else {
                -1L
            }

            var cumulativeCompleted = 0L
            val readyCompanions = ArrayList<ReadyCompanionFile>(spec.companionFiles.size)
            var primaryResult: FileFetchResult.Ok? = null

            for (item in items) {
                val tmpFile = File(registry.modelsDir, "${item.fileName}.tmp")
                val fetchResult = downloadSingleFileWithMirrors(
                    packId = spec.packId,
                    item = item,
                    tmpFile = tmpFile,
                    state = state,
                    cumulativeCompleted = cumulativeCompleted,
                    fixedTotalExpected = fixedTotalExpected,
                    listener = listener,
                )
                when (fetchResult) {
                    is FileFetchResult.Cancelled -> {
                        allTmpFiles.forEach(::safeDelete)
                        return DownloadResult.Cancelled(spec.packId)
                    }
                    is FileFetchResult.Failed -> {
                        allTmpFiles.forEach(::safeDelete)
                        return DownloadResult.Failed(spec.packId, fetchResult.reason, fetchResult.cause)
                    }
                    is FileFetchResult.Ok -> {
                        cumulativeCompleted += fetchResult.sizeBytes
                        if (item.isPrimary) {
                            primaryResult = fetchResult
                        } else {
                            readyCompanions.add(
                                ReadyCompanionFile(
                                    fileName = item.fileName,
                                    sha256Hex = fetchResult.sha256Hex,
                                    sizeBytes = fetchResult.sizeBytes,
                                ),
                            )
                        }
                    }
                }
            }

            if (state.cancelled.get()) {
                allTmpFiles.forEach(::safeDelete)
                return DownloadResult.Cancelled(spec.packId)
            }

            val finalPrimary = primaryResult
                ?: return DownloadResult.Failed(spec.packId, "PRIMARY_FILE_MISSING")

            for (item in items) {
                val tmpFile = File(registry.modelsDir, "${item.fileName}.tmp")
                val targetFile = File(registry.modelsDir, item.fileName)
                moveAtomically(tmpFile, targetFile)
                movedFinalFiles.add(targetFile)
            }

            val primaryTarget = registry.targetFileFor(spec)
            registry.markPackReady(
                spec = spec,
                targetFile = primaryTarget,
                sha256Hex = finalPrimary.sha256Hex,
                sizeBytes = finalPrimary.sizeBytes,
                companionFiles = readyCompanions,
            )
            committed = true
            return DownloadResult.Success(
                packId = spec.packId,
                targetFile = primaryTarget,
                sha256Hex = finalPrimary.sha256Hex,
                sizeBytes = finalPrimary.sizeBytes,
            )
        } catch (e: IOException) {
            return if (state.cancelled.get()) {
                DownloadResult.Cancelled(spec.packId)
            } else {
                DownloadResult.Failed(spec.packId, "IO_ERROR: ${e.message ?: e::class.java.simpleName}", e)
            }
        } catch (e: Throwable) {
            return if (state.cancelled.get()) {
                DownloadResult.Cancelled(spec.packId)
            } else {
                DownloadResult.Failed(spec.packId, "DOWNLOAD_ERROR: ${e.message ?: e::class.java.simpleName}", e)
            }
        } finally {
            state.call = null
            if (!committed) {
                allTmpFiles.forEach(::safeDelete)
                movedFinalFiles.forEach(::safeDelete)
            }
            activeDownloads.remove(spec.packId, state)
        }
    }

    private fun downloadSingleFileWithMirrors(
        packId: String,
        item: FileDownloadItem,
        tmpFile: File,
        state: ActiveDownload,
        cumulativeCompleted: Long,
        fixedTotalExpected: Long,
        listener: DownloadProgressListener?,
    ): FileFetchResult {
        var lastReason = "DOWNLOAD_FAILED"
        var lastCause: Throwable? = null

        for (url in item.candidateUrls) {
            if (state.cancelled.get()) return FileFetchResult.Cancelled
            safeDelete(tmpFile)

            try {
                val request = Request.Builder()
                    .url(url)
                    .get()
                    .build()
                val call = httpClient.newCall(request)
                state.call = call
                if (state.cancelled.get()) {
                    call.cancel()
                    return FileFetchResult.Cancelled
                }

                call.execute().use { response ->
                    if (state.cancelled.get()) {
                        safeDelete(tmpFile)
                        return FileFetchResult.Cancelled
                    }
                    if (!response.isSuccessful) {
                        safeDelete(tmpFile)
                        lastReason = "HTTP_${response.code}: ${response.message}"
                        lastCause = null
                        return@use
                    }
                    val body = response.body ?: run {
                        safeDelete(tmpFile)
                        lastReason = "EMPTY_RESPONSE_BODY"
                        lastCause = null
                        return@use
                    }

                    val declaredTotal = body.contentLength()
                    val reportedTotal = when {
                        fixedTotalExpected > 0L -> fixedTotalExpected
                        declaredTotal > 0L -> cumulativeCompleted + declaredTotal
                        item.expectedBytes != null && item.expectedBytes > 0L -> cumulativeCompleted + item.expectedBytes
                        else -> -1L
                    }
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
                                    listener?.onProgress(packId, cumulativeCompleted + downloaded, reportedTotal)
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
                        return FileFetchResult.Cancelled
                    }

                    if (item.expectedBytes != null && item.expectedBytes > 0L && downloaded != item.expectedBytes) {
                        safeDelete(tmpFile)
                        lastReason = "SIZE_MISMATCH: expected=${item.expectedBytes} actual=$downloaded"
                        lastCause = null
                        return@use
                    }

                    val actualSha256 = digest.digest().toHexLower()
                    if (actualSha256 != item.expectedSha256) {
                        safeDelete(tmpFile)
                        lastReason = "SHA256_MISMATCH: expected=${item.expectedSha256} actual=$actualSha256"
                        lastCause = null
                        return@use
                    }

                    return FileFetchResult.Ok(sha256Hex = actualSha256, sizeBytes = downloaded)
                }
            } catch (e: IllegalArgumentException) {
                safeDelete(tmpFile)
                lastReason = "INVALID_URL: ${e.message ?: url}"
                lastCause = e
            } catch (e: IOException) {
                safeDelete(tmpFile)
                if (state.cancelled.get()) {
                    return FileFetchResult.Cancelled
                }
                lastReason = "IO_ERROR: ${e.message ?: e::class.java.simpleName}"
                lastCause = e
            } finally {
                state.call = null
            }
        }

        return FileFetchResult.Failed(lastReason, lastCause)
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
            .connectTimeout(15, TimeUnit.SECONDS)
            .readTimeout(5, TimeUnit.MINUTES)
            .writeTimeout(15, TimeUnit.SECONDS)
            .followRedirects(true)
            .followSslRedirects(true)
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

    override fun cancelSession(voiceTxnId: Long, captureId: Long) {
        val current = synchronized(lock) { delegate }
        current?.cancelSession(voiceTxnId, captureId)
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
        val file = registry.getReadyPackFile(spec)
        if (file == null) {
            val stale = synchronized(lock) {
                val current = delegate
                delegate = null
                current
            }
            stale?.release()
            return null
        }
        return synchronized(lock) {
            val existing = delegate
            if (existing != null) return@synchronized existing
            val created = delegateFactory(file)
            delegate = created
            created
        }
    }
}

private fun isSafeModelFileName(fileName: String): Boolean =
    fileName.isNotBlank() &&
        !fileName.contains("..") &&
        !fileName.contains('/') &&
        !fileName.contains('\\')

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
