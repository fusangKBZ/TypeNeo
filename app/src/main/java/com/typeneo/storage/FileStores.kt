package com.typeneo.storage

import com.typeneo.contracts.ClipboardBucket
import com.typeneo.contracts.ClipboardRecord
import com.typeneo.contracts.ClipboardStorePort
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.PhraseStorePort
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write

/**
 * Atomically writes UTF-8 text via temp file + `fsync` + atomic rename (with non-atomic fallback).
 */
fun writeUtf8Atomic(target: File, content: String) {
    val parent = target.parentFile
    if (parent != null && !parent.exists()) {
        parent.mkdirs()
    }
    val tmp = File(parent ?: File("."), "${target.name}.tmp")
    FileOutputStream(tmp).use { out ->
        out.write(content.toByteArray(Charsets.UTF_8))
        out.flush()
        runCatching { out.fd.sync() }
    }
    try {
        Files.move(
            tmp.toPath(),
            target.toPath(),
            StandardCopyOption.ATOMIC_MOVE,
            StandardCopyOption.REPLACE_EXISTING,
        )
    } catch (_: AtomicMoveNotSupportedException) {
        Files.move(
            tmp.toPath(),
            target.toPath(),
            StandardCopyOption.REPLACE_EXISTING,
        )
    }
}

/**
 * Disk-backed [PhraseStorePort] supporting:
 * - Atomic UTF-8 JSON persistence at `storageDir/phrases_active.json`
 * - Coordinated read snapshot lock (`withReadSnapshotLock`) matching C-6 export semantics
 * - Two-phase disk staging (`staging/phrase_<restoreId>.json`) for crash-safe idempotent recovery
 */
class FilePhraseStore(
    private val storageDir: File,
    initialPhrases: List<String> = emptyList(),
) : PhraseStorePort {

    private val lock = ReentrantReadWriteLock()
    private val activeFile = File(storageDir, "phrases_active.json")
    private val stagingDir = File(storageDir, "staging")

    private var currentGen: Long = 1L
    private var appliedRestoreId: String? = null
    private var activePhrases: MutableList<String> = mutableListOf()
    private val stagedMemory = mutableMapOf<String, Pair<Long, List<String>>>()

    init {
        storageDir.mkdirs()
        loadActive(initialPhrases)
    }

    override fun listPhrases(): List<String> = lock.read { activePhrases.toList() }

    override fun addPhrase(text: String) {
        if (text.isBlank()) return
        lock.write {
            if (!activePhrases.contains(text)) {
                activePhrases.add(text)
                persistActiveLocked()
            }
        }
    }

    override fun deletePhrase(text: String) {
        lock.write {
            if (activePhrases.remove(text)) {
                persistActiveLocked()
            }
        }
    }

    override fun exportJsonSnapshot(): String = lock.read {
        encodePhraseArray(activePhrases)
    }

    override fun <T> withReadSnapshotLock(block: (phrasesJson: String) -> T): T = lock.read {
        block(encodePhraseArray(activePhrases))
    }

    override fun prepareRestoreStage(
        restoreId: String,
        phrasesJson: String,
        overwrite: Boolean,
    ): Long {
        val incoming = decodePhraseArray(phrasesJson)
        return lock.write {
            val gen = currentGen + 1L
            val nextList = if (overwrite) {
                incoming.toList()
            } else {
                val combined = activePhrases.toMutableList()
                for (item in incoming) {
                    if (!combined.contains(item)) combined.add(item)
                }
                combined
            }
            val stageObj = JSONObject()
                .put("restore_id", restoreId)
                .put("gen", gen)
                .put("phrases", JSONArray(nextList))
            writeUtf8Atomic(stageFileFor(restoreId), stageObj.toString())
            stagedMemory[restoreId] = gen to nextList
            gen
        }
    }

    override fun activateGeneration(restoreId: String, phraseGen: Long) {
        lock.write {
            val stageFile = stageFileFor(restoreId)
            // Idempotent guard: never double-apply or double-merge on repeated startup reconcile.
            if (appliedRestoreId == restoreId && currentGen >= phraseGen) {
                stagedMemory.remove(restoreId)
                if (stageFile.exists()) runCatching { stageFile.delete() }
                return
            }

            val staged: Pair<Long, List<String>>? = stagedMemory.remove(restoreId) ?: readStageFile(stageFile)
            if (staged == null || staged.first != phraseGen) {
                return
            }

            activePhrases = staged.second.toMutableList()
            currentGen = phraseGen
            appliedRestoreId = restoreId
            persistActiveLocked()
            if (stageFile.exists()) runCatching { stageFile.delete() }
        }
    }

    override fun discardStage(restoreId: String) {
        lock.write {
            stagedMemory.remove(restoreId)
            val stageFile = stageFileFor(restoreId)
            if (stageFile.exists()) runCatching { stageFile.delete() }
        }
    }

    private fun loadActive(initialPhrases: List<String>) {
        if (!activeFile.isFile) {
            activePhrases = initialPhrases.toMutableList()
            return
        }
        try {
            val obj = JSONObject(activeFile.readText(Charsets.UTF_8))
            currentGen = obj.optLong("gen", 1L).coerceAtLeast(1L)
            appliedRestoreId = obj.optString("applied_restore_id", "").takeIf { it.isNotBlank() }
            val arr = obj.optJSONArray("phrases")
            val loaded = mutableListOf<String>()
            if (arr != null) {
                for (i in 0 until arr.length()) {
                    val s = arr.optString(i, "")
                    if (s.isNotEmpty()) loaded.add(s)
                }
            }
            activePhrases = loaded
        } catch (_: Throwable) {
            activePhrases = mutableListOf()
        }
    }

    private fun persistActiveLocked() {
        val obj = JSONObject()
            .put("gen", currentGen)
            .put("phrases", JSONArray(activePhrases))
        if (!appliedRestoreId.isNullOrBlank()) {
            obj.put("applied_restore_id", appliedRestoreId)
        }
        writeUtf8Atomic(activeFile, obj.toString())
    }

    private fun readStageFile(file: File): Pair<Long, List<String>>? {
        if (!file.isFile) return null
        return try {
            val obj = JSONObject(file.readText(Charsets.UTF_8))
            val gen = obj.getLong("gen")
            val arr = obj.getJSONArray("phrases")
            val list = buildList(arr.length()) {
                for (i in 0 until arr.length()) {
                    add(arr.getString(i))
                }
            }
            gen to list
        } catch (_: Throwable) {
            null
        }
    }

    private fun stageFileFor(restoreId: String): File {
        val safeId = restoreId.replace(Regex("[^a-zA-Z0-9._-]"), "_")
        return File(stagingDir, "phrase_${safeId}.json")
    }

    private fun encodePhraseArray(items: List<String>): String = JSONArray(items).toString()

    private fun decodePhraseArray(json: String): List<String> {
        val arr = JSONArray(json.trim())
        return buildList(arr.length()) {
            for (i in 0 until arr.length()) {
                add(arr.getString(i))
            }
        }
    }
}

/**
 * Disk-backed [ClipboardStorePort] persisting 3-bucket history to `storageDir/clipboard_store.json`.
 * - Password/incognito fields (`policy.allowClipHistoryWrite == false`) NEVER persist to RAM or disk.
 * - Oldest `RECENT` records are pruned past [maxRecentRecords]; `PINNED` and `FAVORITE` are preserved.
 */
class FileClipboardStore(
    storageDir: File,
    private val maxRecentRecords: Int = 200,
) : ClipboardStorePort {

    private val storeFile = File(storageDir, "clipboard_store.json")
    private var nextId: Long = 1L
    private val records = mutableListOf<ClipboardRecord>()

    init {
        storageDir.mkdirs()
        load()
    }

    @Synchronized
    override fun listByBucket(bucket: ClipboardBucket, limit: Int): List<ClipboardRecord> {
        return records
            .filter { it.bucket == bucket }
            .sortedByDescending { it.createdAtMs }
            .take(limit)
    }

    @Synchronized
    override fun recordCopy(text: String, isSensitive: Boolean, policy: InputCapabilityPolicy) {
        if (!policy.allowClipHistoryWrite || text.isEmpty()) return
        records.add(
            ClipboardRecord(
                id = nextId++,
                bucket = ClipboardBucket.RECENT,
                text = text,
                isSensitive = isSensitive,
                createdAtMs = System.currentTimeMillis(),
            ),
        )
        pruneRecentLocked()
        persistLocked()
    }

    @Synchronized
    override fun moveBucket(id: Long, targetBucket: ClipboardBucket) {
        val idx = records.indexOfFirst { it.id == id }
        if (idx >= 0) {
            records[idx] = records[idx].copy(bucket = targetBucket)
            persistLocked()
        }
    }

    @Synchronized
    override fun delete(id: Long) {
        if (records.removeAll { it.id == id }) {
            persistLocked()
        }
    }

    @Synchronized
    override fun clearBucket(bucket: ClipboardBucket) {
        if (records.removeAll { it.bucket == bucket }) {
            persistLocked()
        }
    }

    @Synchronized
    override fun restoreRecord(record: ClipboardRecord, policy: InputCapabilityPolicy) {
        if (record.text.isEmpty()) return
        val idToUse = if (record.id > 0L && records.none { it.id == record.id }) {
            if (record.id >= nextId) nextId = record.id + 1L
            record.id
        } else {
            nextId++
        }
        records.add(record.copy(id = idToUse))
        if (record.bucket == ClipboardBucket.RECENT) {
            pruneRecentLocked()
        }
        persistLocked()
    }

    private fun pruneRecentLocked() {
        val recentIndices = records.withIndex()
            .filter { it.value.bucket == ClipboardBucket.RECENT }
            .sortedBy { it.value.createdAtMs }
        val excess = recentIndices.size - maxRecentRecords
        if (excess <= 0) return
        val idsToDrop = recentIndices.take(excess).map { it.value.id }.toSet()
        records.removeAll { it.id in idsToDrop }
    }

    private fun load() {
        if (!storeFile.isFile) return
        try {
            val obj = JSONObject(storeFile.readText(Charsets.UTF_8))
            nextId = obj.optLong("next_id", 1L).coerceAtLeast(1L)
            val arr = obj.optJSONArray("records") ?: return
            for (i in 0 until arr.length()) {
                val r = arr.optJSONObject(i) ?: continue
                val bucketName = r.optString("bucket", ClipboardBucket.RECENT.name)
                val bucket = ClipboardBucket.entries.firstOrNull { it.name == bucketName }
                    ?: ClipboardBucket.RECENT
                val id = r.optLong("id", 0L)
                val text = r.optString("text", "")
                if (id <= 0L || text.isEmpty()) continue
                records.add(
                    ClipboardRecord(
                        id = id,
                        bucket = bucket,
                        text = text,
                        isSensitive = r.optBoolean("is_sensitive", false),
                        createdAtMs = r.optLong("created_at_ms", 0L),
                    ),
                )
                if (id >= nextId) nextId = id + 1L
            }
        } catch (_: Throwable) {
            records.clear()
            nextId = 1L
        }
    }

    private fun persistLocked() {
        val arr = JSONArray()
        for (rec in records) {
            arr.put(
                JSONObject()
                    .put("id", rec.id)
                    .put("bucket", rec.bucket.name)
                    .put("text", rec.text)
                    .put("is_sensitive", rec.isSensitive)
                    .put("created_at_ms", rec.createdAtMs),
            )
        }
        val obj = JSONObject()
            .put("next_id", nextId)
            .put("records", arr)
        writeUtf8Atomic(storeFile, obj.toString())
    }
}
