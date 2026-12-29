package com.typeneo.dict

import com.typeneo.settings.BigramRecord
import com.typeneo.settings.DictImportCheck
import com.typeneo.settings.DictImportFilter
import com.typeneo.settings.DictShardItem
import com.typeneo.settings.DictShardKind
import com.typeneo.settings.PageState
import com.typeneo.settings.PersonalDictRepository
import com.typeneo.settings.StagingRecord
import com.typeneo.settings.UnigramRecord
import uniffi.rust_ime_core.DictImportFormat
import uniffi.rust_ime_core.ImportProgressCallback
import uniffi.rust_ime_core.ShardInfo
import uniffi.rust_ime_core.TypeNeoCore
import java.io.File
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

sealed interface DictImportExecutionResult {
    data class Success(val fileName: String, val wordCount: Int, val shardId: String) : DictImportExecutionResult
    data class Failed(val fileName: String, val reason: String) : DictImportExecutionResult
}

/**
 * Production [PersonalDictRepository] backed directly by Rust [TypeNeoCore] via UniFFI.
 *
 * Respects frozen `contracts/rust_ime_core.udl` (Decision `1.B`):
 * - Manual bigram creation (`addBigram`) is a no-op because the frozen contract only exposes
 *   viewing and deleting auto-learned bigrams (`"{prev}→{curr}"`, `U+2192`).
 * - Manual unigrams automatically encode pure Hanzi via [HanziXiaoheEncoder] when `code` is blank
 *   so Rust `UserDict` immediately indexes them for decoding.
 */
class RustPersonalDictRepository(
    private val rustCore: TypeNeoCore,
    private val shardsDir: File,
    private val encoder: HanziXiaoheEncoder,
    private val onClearContacts: () -> Unit = {},
    private val onClearApps: () -> Unit = {},
) : PersonalDictRepository {

    private val importSeq = AtomicLong(1L)
    private val activeImportId = AtomicReference<String?>(null)
    private val builtinRefreshStarted = AtomicBoolean(false)

    private fun assetSha256Hex(context: android.content.Context, assetPath: String): String? = runCatching {
        val md = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(8192)
        context.assets.open(assetPath).use { input ->
            while (true) {
                val n = input.read(buf)
                if (n <= 0) break
                md.update(buf, 0, n)
            }
        }
        md.digest().joinToString("") { "%02x".format(it) }
    }.getOrNull()

    private fun builtinStampFile(pack: BuiltinDictPack): File = File(shardsDir, "builtin_${pack.id}.sha256")

    private fun reimportBuiltinPack(
        context: android.content.Context,
        pack: BuiltinDictPack,
        enabled: Boolean,
        existingShards: List<ShardInfo>,
        assetHash: String?,
    ): DictImportExecutionResult {
        shardsDir.mkdirs()
        val dstShard = File(shardsDir, pack.shardFileName)
        val tmpTxt = File(context.cacheDir, "builtin_${pack.id}_${System.currentTimeMillis()}.txt")
        val importId = "builtin_${pack.id}_${System.currentTimeMillis()}_${importSeq.getAndIncrement()}"
        activeImportId.set(importId)
        return try {
            context.assets.open(pack.assetPath).use { input ->
                tmpTxt.outputStream().use { out -> input.copyTo(out) }
            }
            val info = rustCore.importDict(
                importId = importId,
                srcPath = tmpTxt.absolutePath,
                format = DictImportFormat.PLAIN_TXT,
                dstShardPath = dstShard.absolutePath,
                sourceFlags = LocalEcoConstants.SOURCE_EXT.toUInt(),
                allowedFlows = (LocalEcoConstants.FLOW_LOCAL_DECODE or LocalEcoConstants.FLOW_OFFLINE_ASR_HOTWORD).toUInt(),
                progressCb = null,
            )
            if (!enabled) {
                runCatching { rustCore.setShardEnabled(info.shardId, false) }
            }
            for (old in existingShards) {
                if (old.shardId != info.shardId) {
                    runCatching { rustCore.unmountShard(old.shardId, purgeFiles = true) }
                }
            }
            if (!assetHash.isNullOrEmpty()) {
                runCatching { builtinStampFile(pack).writeText(assetHash, Charsets.UTF_8) }
            }
            DictImportExecutionResult.Success(
                fileName = pack.name,
                wordCount = info.wordCount.toInt(),
                shardId = info.shardId,
            )
        } catch (t: Throwable) {
            DictImportExecutionResult.Failed(pack.name, "加载内置词包失败：${t.message ?: t::class.java.simpleName}")
        } finally {
            activeImportId.compareAndSet(importId, null)
            runCatching { tmpTxt.delete() }
        }
    }

    /**
     * Checks all already-mounted built-in shards against the SHA-256 of the current APK assets.
     * Any stale shard (e.g. after fixing a typo in `builtin_gov_admin.txt`) is atomically
     * re-imported while preserving its enabled/disabled state.
     */
    fun refreshStaleBuiltinShardsOnce(context: android.content.Context) {
        if (!builtinRefreshStarted.compareAndSet(false, true)) return
        val appCtx = context.applicationContext
        val mounted = runCatching { rustCore.listShards() }.getOrDefault(emptyList())
        if (mounted.isEmpty()) return
        for (pack in BuiltinDictCatalog.packs) {
            val matching = mounted.filter { shard ->
                BuiltinDictCatalog.packIdFromShard(shard.shardId) == pack.id ||
                    BuiltinDictCatalog.packIdFromShard(shard.displayName) == pack.id
            }
            if (matching.isEmpty()) continue
            val currentHash = assetSha256Hex(appCtx, pack.assetPath) ?: continue
            val stampFile = builtinStampFile(pack)
            val savedHash = runCatching { if (stampFile.isFile) stampFile.readText(Charsets.UTF_8).trim() else "" }.getOrDefault("")
            if (savedHash == currentHash) continue
            val keepEnabled = matching.any { it.enabled }
            reimportBuiltinPack(appCtx, pack, keepEnabled, matching, currentHash)
        }
    }

    override fun totalActiveWords(): Int =
        runCatching {
            rustCore.listShards().filter { it.enabled }.sumOf { it.wordCount.toInt() }
        }.getOrDefault(0) + unigramCount()

    override fun unigramCount(): Int =
        runCatching { rustCore.listUserUnigrams(0u, 1u).totalCount.toInt() }.getOrDefault(0)

    override fun bigramCount(): Int =
        runCatching { rustCore.listUserBigrams(0u, 1u).totalCount.toInt() }.getOrDefault(0)

    override fun stagingCount(): Int =
        runCatching { rustCore.listStagingWords(0u, 1u).totalCount.toInt() }.getOrDefault(0)

    override fun listUnigrams(pageIndex: Int, pageSize: Int): PageState<UnigramRecord> {
        val safePage = pageIndex.coerceAtLeast(0)
        val safeSize = pageSize.coerceAtLeast(1)
        val page = runCatching {
            rustCore.listUserUnigrams((safePage * safeSize).toUInt(), safeSize.toUInt())
        }.getOrNull()
        val items = page?.items?.map {
            UnigramRecord(word = it.key, code = it.code, freq = it.freq.toInt())
        }.orEmpty()
        return buildPageState(items, page?.totalCount?.toInt() ?: 0, safePage, safeSize)
    }

    override fun listBigrams(pageIndex: Int, pageSize: Int): PageState<BigramRecord> {
        val safePage = pageIndex.coerceAtLeast(0)
        val safeSize = pageSize.coerceAtLeast(1)
        val page = runCatching {
            rustCore.listUserBigrams((safePage * safeSize).toUInt(), safeSize.toUInt())
        }.getOrNull()
        val items = page?.items?.map {
            val (prev, curr) = splitBigramKey(it.key)
            BigramRecord(prevWord = prev, word = curr, freq = it.freq.toInt())
        }.orEmpty()
        return buildPageState(items, page?.totalCount?.toInt() ?: 0, safePage, safeSize)
    }

    override fun listStaging(pageIndex: Int, pageSize: Int): PageState<StagingRecord> {
        val safePage = pageIndex.coerceAtLeast(0)
        val safeSize = pageSize.coerceAtLeast(1)
        val page = runCatching {
            rustCore.listStagingWords((safePage * safeSize).toUInt(), safeSize.toUInt())
        }.getOrNull()
        val items = page?.items?.map {
            StagingRecord(word = it.key, code = it.code, confirmCount = it.freq.toInt())
        }.orEmpty()
        return buildPageState(items, page?.totalCount?.toInt() ?: 0, safePage, safeSize)
    }

    override fun addUnigram(word: String, code: String) {
        val cleaned = word.trim()
        if (cleaned.isEmpty()) return
        val effectiveCode = code.trim().ifBlank { encoder.encodeWord(cleaned) }
        runCatching { rustCore.addManualUserWord(cleaned, effectiveCode) }
    }

    override fun deleteUnigram(word: String) {
        runCatching { rustCore.deleteUserUnigram(word) }
    }

    override fun addBigram(prevWord: String, word: String) {
        // Decision 1.B: frozen C-1 UDL intentionally omits add_manual_user_bigram.
    }

    override fun deleteBigram(prevWord: String, word: String) {
        runCatching { rustCore.deleteUserBigram(formatBigramKey(prevWord, word)) }
    }

    override fun deleteStaging(word: String) {
        runCatching { rustCore.deleteStagingWord(word) }
    }

    override fun clearStaging() {
        runCatching { rustCore.clearStagingPool() }
    }

    override fun resetAllLearning() {
        runCatching { rustCore.resetAllLearning() }
    }

    override fun listShards(): List<DictShardItem> {
        val rawShards = runCatching { rustCore.listShards() }.getOrDefault(emptyList())
        return mapRustShards(rawShards)
    }

    override fun setShardEnabled(shardId: String, enabled: Boolean) {
        runCatching { rustCore.setShardEnabled(shardId, enabled) }
    }

    override fun uninstallLocalShard(kind: DictShardKind) {
        when (kind) {
            DictShardKind.CONTACTS -> onClearContacts()
            DictShardKind.APPS -> onClearApps()
            else -> Unit
        }
    }

    override fun addImportedShard(
        fileName: String,
        wordCount: Int,
        sizeLabel: String,
        formatLabel: String,
        experimental: Boolean,
    ): DictShardItem {
        // Actual file imports go through importExternalDictFile().
        return DictShardItem(
            id = "ext_pending_${importSeq.getAndIncrement()}",
            name = fileName,
            kind = DictShardKind.IMPORTED_EXT,
            wordCount = wordCount,
            sizeLabel = sizeLabel,
            flowBadge = "本地解码",
            installed = false,
            enabled = false,
            experimental = experimental,
        )
    }

    override fun removeImportedShard(shardId: String) {
        runCatching { rustCore.unmountShard(shardId, purgeFiles = true) }
    }

    fun importExternalDictFile(
        srcFile: File,
        displayName: String,
        onProgress: (percent: Int) -> Unit = {},
    ): DictImportExecutionResult {
        val check = DictImportFilter.checkFileName(displayName)
        if (check is DictImportCheck.Unsupported) {
            return DictImportExecutionResult.Failed(displayName, check.reason)
        }
        val supported = check as DictImportCheck.Supported
        val format = when (supported.extension) {
            ".scel" -> DictImportFormat.SOGOU_SCEL
            ".dict.yaml", ".yaml", ".yml" -> DictImportFormat.RIME_YAML
            ".txt" -> DictImportFormat.PLAIN_TXT
            ".csv" -> DictImportFormat.CSV
            ".bdict" -> DictImportFormat.BAIDU_BDICT
            else -> return DictImportExecutionResult.Failed(displayName, "不支持的格式：${supported.extension}")
        }
        shardsDir.mkdirs()
        val safeStem = displayName.substringBeforeLast('.')
            .replace(Regex("[^a-zA-Z0-9_\\-\\u4e00-\\u9fff]"), "_")
            .take(32)
            .ifBlank { "dict" }
        val importId = "imp_${System.currentTimeMillis()}_${importSeq.getAndIncrement()}"
        val dstShard = File(shardsDir, "ext_${importId}_$safeStem.tnshd1")
        activeImportId.set(importId)
        return try {
            val info = rustCore.importDict(
                importId = importId,
                srcPath = srcFile.absolutePath,
                format = format,
                dstShardPath = dstShard.absolutePath,
                sourceFlags = LocalEcoConstants.SOURCE_EXT.toUInt(),
                allowedFlows = (LocalEcoConstants.FLOW_LOCAL_DECODE or LocalEcoConstants.FLOW_OFFLINE_ASR_HOTWORD).toUInt(),
                progressCb = object : ImportProgressCallback {
                    override fun onProgress(parsedWords: UInt, totalHint: UInt) {
                        val pct = if (totalHint > 0u) {
                            ((parsedWords.toDouble() / totalHint.toDouble()) * 100.0).toInt()
                        } else {
                            0
                        }
                        onProgress(pct.coerceIn(0, 100))
                    }
                },
            )
            DictImportExecutionResult.Success(
                fileName = displayName,
                wordCount = info.wordCount.toInt(),
                shardId = info.shardId,
            )
        } catch (t: Throwable) {
            val reason = if (supported.extension == ".bdict") {
                "当前版本暂不支持解析该 .bdict 词库格式，请转为 .scel / .dict.yaml / .txt"
            } else {
                "导入失败：${t.message ?: t::class.java.simpleName}"
            }
            DictImportExecutionResult.Failed(displayName, reason)
        } finally {
            activeImportId.compareAndSet(importId, null)
        }
    }

    fun cancelActiveImport() {
        val id = activeImportId.getAndSet(null) ?: return
        runCatching { rustCore.cancelDictImport(id) }
    }

    /**
     * Enables or disables a bundled opt-in domain dictionary pack.
     * - First toggle ON compiles its `TNSHD1` shard into [shardsDir] and mounts it.
     * - Subsequent toggles reuse the mounted shard via `rustCore.setShardEnabled()`.
     */
    fun setBuiltinPackEnabled(
        context: android.content.Context,
        pack: BuiltinDictPack,
        enabled: Boolean,
    ): DictImportExecutionResult {
        val existingList = runCatching { rustCore.listShards() }.getOrDefault(emptyList())
            .filter { shard ->
                BuiltinDictCatalog.packIdFromShard(shard.shardId) == pack.id ||
                    BuiltinDictCatalog.packIdFromShard(shard.displayName) == pack.id
            }
        val existing = existingList.firstOrNull()
        val currentHash = assetSha256Hex(context, pack.assetPath)
        val savedHash = runCatching {
            val f = builtinStampFile(pack)
            if (f.isFile) f.readText(Charsets.UTF_8).trim() else ""
        }.getOrDefault("")
        if (existing != null && (currentHash == null || savedHash == currentHash)) {
            return runCatching {
                rustCore.setShardEnabled(existing.shardId, enabled)
                DictImportExecutionResult.Success(
                    fileName = pack.name,
                    wordCount = existing.wordCount.toInt(),
                    shardId = existing.shardId,
                )
            }.getOrElse { t ->
                DictImportExecutionResult.Failed(pack.name, "切换词包失败：${t.message ?: t::class.java.simpleName}")
            }
        }
        if (existing == null && !enabled) {
            return DictImportExecutionResult.Success(pack.name, 0, pack.shardFileName)
        }
        return reimportBuiltinPack(context, pack, enabled, existingList, currentHash)
    }

    /**
     * Atomically replaces the dedicated daily hot-words shard (`daily_hotwords.tnshd1`)
     * from pre-encoded `<word>\t<xiaohe>\t<freq>` lines.
     */
    fun replaceDailyHotwordsShard(
        context: android.content.Context,
        lines: List<String>,
        enabled: Boolean,
    ): DictImportExecutionResult {
        if (lines.isEmpty()) {
            return DictImportExecutionResult.Failed(DailyHotwordsUpdater.SHARD_FILE_NAME, "热词列表为空")
        }
        shardsDir.mkdirs()
        val dstShard = File(shardsDir, DailyHotwordsUpdater.SHARD_FILE_NAME)
        val existing = runCatching { rustCore.listShards() }.getOrDefault(emptyList())
            .filter { shard ->
                DailyHotwordsUpdater.isDailyHotwordsShard(shard.shardId) ||
                    DailyHotwordsUpdater.isDailyHotwordsShard(shard.displayName)
            }
        val tmpTxt = File(context.cacheDir, "daily_hotwords_${System.currentTimeMillis()}.txt")
        val importId = "daily_hotwords_${System.currentTimeMillis()}_${importSeq.getAndIncrement()}"
        activeImportId.set(importId)
        return try {
            tmpTxt.writeText(lines.joinToString("\n", postfix = "\n"), Charsets.UTF_8)
            // Import atomically first so an import failure never destroys the previously mounted shard.
            // Rust `import_dict_to_tnshd` uses temp+rename and `mount_shard` replaces matching shardId in place.
            val info = rustCore.importDict(
                importId = importId,
                srcPath = tmpTxt.absolutePath,
                format = DictImportFormat.PLAIN_TXT,
                dstShardPath = dstShard.absolutePath,
                sourceFlags = LocalEcoConstants.SOURCE_EXT.toUInt(),
                allowedFlows = (LocalEcoConstants.FLOW_LOCAL_DECODE or LocalEcoConstants.FLOW_OFFLINE_ASR_HOTWORD).toUInt(),
                progressCb = null,
            )
            if (!enabled) {
                runCatching { rustCore.setShardEnabled(info.shardId, false) }
            }
            for (old in existing) {
                if (old.shardId != info.shardId) {
                    runCatching { rustCore.unmountShard(old.shardId, purgeFiles = true) }
                }
            }
            DictImportExecutionResult.Success(
                fileName = "每日热词热梗",
                wordCount = info.wordCount.toInt(),
                shardId = info.shardId,
            )
        } catch (t: Throwable) {
            DictImportExecutionResult.Failed(
                DailyHotwordsUpdater.SHARD_FILE_NAME,
                "更新每日热词分片失败：${t.message ?: t::class.java.simpleName}",
            )
        } finally {
            activeImportId.compareAndSet(importId, null)
            runCatching { tmpTxt.delete() }
        }
    }

    /**
     * Toggles the mounted `daily_hotwords.tnshd1` shard without network access.
     */
    fun setDailyHotwordsShardEnabled(enabled: Boolean): Boolean {
        val existing = runCatching { rustCore.listShards() }.getOrDefault(emptyList())
            .firstOrNull { shard ->
                DailyHotwordsUpdater.isDailyHotwordsShard(shard.shardId) ||
                    DailyHotwordsUpdater.isDailyHotwordsShard(shard.displayName)
            } ?: return false
        return runCatching {
            rustCore.setShardEnabled(existing.shardId, enabled)
            true
        }.getOrDefault(false)
    }

    companion object {
        const val BIGRAM_DELIMITER: String = "\u2192"

        fun formatBigramKey(prevWord: String, word: String): String =
            "${prevWord.trim()}$BIGRAM_DELIMITER${word.trim()}"

        fun splitBigramKey(raw: String): Pair<String, String> {
            val idx = raw.indexOf(BIGRAM_DELIMITER)
            return if (idx >= 0) {
                raw.substring(0, idx) to raw.substring(idx + 1)
            } else {
                "" to raw
            }
        }

        fun mapRustShards(rawShards: List<ShardInfo>): List<DictShardItem> {
            val mapped = ArrayList<DictShardItem>(rawShards.size + 2)
            var hasContacts = false
            var hasApps = false

            for (shard in rawShards) {
                val flags = shard.sourceFlags.toInt()
                val flows = shard.allowedFlows.toInt()
                when {
                    shard.shardId == RustLocalEcoLexiconSink.CORE_SHARD_ID -> {
                        mapped.add(
                            DictShardItem(
                                id = shard.shardId,
                                name = "核心词库 (${shard.wordCount} 词)",
                                kind = DictShardKind.CORE,
                                wordCount = shard.wordCount.toInt(),
                                sizeLabel = formatFileSize(shard.shardId),
                                flowBadge = "核心基础",
                                installed = true,
                                enabled = shard.enabled,
                            ),
                        )
                    }
                    (flags and LocalEcoConstants.SOURCE_CONTACTS) != 0 -> {
                        hasContacts = true
                        mapped.add(
                            DictShardItem(
                                id = shard.shardId,
                                name = "通讯录词条",
                                kind = DictShardKind.CONTACTS,
                                wordCount = shard.wordCount.toInt(),
                                sizeLabel = formatFileSize(shard.shardId),
                                flowBadge = "仅本地解码 (LOCAL_ONLY)",
                                installed = true,
                                enabled = shard.enabled,
                            ),
                        )
                    }
                    (flags and LocalEcoConstants.SOURCE_APPS) != 0 -> {
                        hasApps = true
                        val badge = if ((flows and LocalEcoConstants.FLOW_OFFLINE_ASR_HOTWORD) != 0) {
                            "本地 + 离线热词"
                        } else {
                            "仅本地解码"
                        }
                        mapped.add(
                            DictShardItem(
                                id = shard.shardId,
                                name = "本机应用名称",
                                kind = DictShardKind.APPS,
                                wordCount = shard.wordCount.toInt(),
                                sizeLabel = formatFileSize(shard.shardId),
                                flowBadge = badge,
                                installed = true,
                                enabled = shard.enabled,
                            ),
                        )
                    }
                    else -> {
                        val fileName = File(shard.displayName).name
                        val cleanName = fileName.removeSuffix(".tnshd1")
                            .replace(Regex("^ext_imp_\\d+_\\d+_"), "")
                            .ifBlank { fileName }
                        mapped.add(
                            DictShardItem(
                                id = shard.shardId,
                                name = cleanName,
                                kind = DictShardKind.IMPORTED_EXT,
                                wordCount = shard.wordCount.toInt(),
                                sizeLabel = formatFileSize(shard.shardId),
                                flowBadge = "本地解码",
                                installed = true,
                                enabled = shard.enabled,
                            ),
                        )
                    }
                }
            }

            if (!hasContacts) {
                mapped.add(
                    DictShardItem(
                        id = "placeholder_contacts",
                        name = "通讯录词条",
                        kind = DictShardKind.CONTACTS,
                        wordCount = 0,
                        sizeLabel = "0 KB",
                        flowBadge = "仅本地解码 (LOCAL_ONLY)",
                        installed = false,
                        enabled = false,
                    ),
                )
            }
            if (!hasApps) {
                mapped.add(
                    DictShardItem(
                        id = "placeholder_apps",
                        name = "本机应用名称",
                        kind = DictShardKind.APPS,
                        wordCount = 0,
                        sizeLabel = "0 KB",
                        flowBadge = "本地 + 离线热词",
                        installed = false,
                        enabled = false,
                    ),
                )
            }
            return mapped
        }

        private fun formatFileSize(path: String): String {
            val f = File(path)
            if (!f.isFile) return "内置"
            val bytes = f.length()
            return if (bytes >= 1024L * 1024L) {
                String.format(Locale.ROOT, "%.1f MB", bytes / (1024.0 * 1024.0))
            } else {
                "${(bytes / 1024L).coerceAtLeast(1L)} KB"
            }
        }
    }

    private fun <T> buildPageState(
        items: List<T>,
        totalItems: Int,
        pageIndex: Int,
        pageSize: Int,
    ): PageState<T> {
        val totalPages = if (totalItems <= 0) 1 else ((totalItems + pageSize - 1) / pageSize)
        val clamped = pageIndex.coerceIn(0, totalPages - 1)
        return PageState(
            items = items,
            pageIndex = clamped,
            pageSize = pageSize,
            totalCount = totalItems,
        )
    }
}
