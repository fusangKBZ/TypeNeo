package com.typeneo.ime.meeting

import android.content.Context
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

data class KnownVoice(
    val id: Int,
    val name: String,
)

data class KnownVoiceEntry(
    val id: Int,
    val name: String,
    val embedding: FloatArray,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is KnownVoiceEntry) return false
        return id == other.id && name == other.name && embedding.contentEquals(other.embedding)
    }

    override fun hashCode(): Int {
        var result = id
        result = 31 * result + name.hashCode()
        result = 31 * result + embedding.contentHashCode()
        return result
    }
}

/**
 * Local-only private voiceprint persistence stored under `<filesDir>/speaker/known`.
 *
 * Files:
 * - `index.tsv`: `{id}\t{name}` per line
 * - `{id}.f32`: raw little-endian IEEE 754 float32 embedding vector
 *
 * All writes use `.tmp` + rename for crash safety. Excluded from cloud upload.
 */
class KnownVoicesStore(
    private val baseDir: File,
) {
    private val indexFile = File(baseDir, INDEX_FILE_NAME)

    @Synchronized
    fun list(): List<KnownVoice> {
        if (!indexFile.isFile) return emptyList()
        return readIndexLocked()
    }

    @Synchronized
    fun loadAllWithPrints(): List<KnownVoiceEntry> {
        val voices = readIndexLocked()
        if (voices.isEmpty()) return emptyList()
        val out = ArrayList<KnownVoiceEntry>(voices.size)
        for (v in voices) {
            val emb = readEmbeddingLocked(v.id) ?: continue
            out.add(KnownVoiceEntry(v.id, v.name, emb))
        }
        return out
    }

    @Synchronized
    fun save(name: String, embedding: FloatArray): Int {
        val cleanName = sanitizeName(name)
        if (cleanName.isEmpty() || embedding.isEmpty()) return -1
        if (embedding.any { !it.isFinite() }) return -1

        if (!baseDir.exists()) {
            baseDir.mkdirs()
        }
        val voices = readIndexLocked().toMutableList()
        val existingIdx = voices.indexOfFirst { it.name == cleanName }
        val targetId = if (existingIdx >= 0) {
            voices[existingIdx].id
        } else {
            (voices.maxOfOrNull { it.id } ?: 0) + 1
        }

        if (!writeEmbeddingAtomicLocked(targetId, embedding)) return -1

        if (existingIdx >= 0) {
            voices[existingIdx] = KnownVoice(targetId, cleanName)
        } else {
            voices.add(KnownVoice(targetId, cleanName))
        }
        if (!writeIndexAtomicLocked(voices)) return -1
        return targetId
    }

    @Synchronized
    fun remove(id: Int): Boolean {
        val voices = readIndexLocked().toMutableList()
        val removed = voices.removeAll { it.id == id }
        val f32 = File(baseDir, "$id.f32")
        val existed = f32.exists()
        val fileDeleted = existed && f32.delete()
        if (removed) {
            writeIndexAtomicLocked(voices)
        }
        return removed || fileDeleted
    }

    @Synchronized
    fun clearAll() {
        if (!baseDir.exists()) return
        baseDir.listFiles()?.forEach { f ->
            if (f.name == INDEX_FILE_NAME || f.name.endsWith(".f32") || f.name.endsWith(".tmp")) {
                runCatching { f.delete() }
            }
        }
    }

    private fun readIndexLocked(): List<KnownVoice> {
        if (!indexFile.isFile) return emptyList()
        return runCatching {
            indexFile.readLines(Charsets.UTF_8).mapNotNull { line ->
                val trimmed = line.trimEnd('\r')
                if (trimmed.isEmpty()) return@mapNotNull null
                val tab = trimmed.indexOf('\t')
                if (tab <= 0) return@mapNotNull null
                val id = trimmed.substring(0, tab).trim().toIntOrNull() ?: return@mapNotNull null
                val name = trimmed.substring(tab + 1).trim()
                if (id <= 0 || name.isEmpty()) return@mapNotNull null
                KnownVoice(id, name)
            }
        }.getOrDefault(emptyList())
    }

    private fun writeIndexAtomicLocked(voices: List<KnownVoice>): Boolean {
        val content = buildString {
            for (v in voices) {
                append(v.id).append('\t').append(v.name).append('\n')
            }
        }
        return writeBytesAtomic(indexFile, content.toByteArray(Charsets.UTF_8))
    }

    private fun readEmbeddingLocked(id: Int): FloatArray? {
        val file = File(baseDir, "$id.f32")
        if (!file.isFile) return null
        val bytes = runCatching { file.readBytes() }.getOrNull() ?: return null
        if (bytes.isEmpty() || (bytes.size % 4) != 0) return null
        val count = bytes.size / 4
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val arr = FloatArray(count)
        for (i in 0 until count) {
            val v = buf.getFloat()
            if (!v.isFinite()) return null
            arr[i] = v
        }
        return arr
    }

    private fun writeEmbeddingAtomicLocked(id: Int, embedding: FloatArray): Boolean {
        val buf = ByteBuffer.allocate(embedding.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        for (v in embedding) buf.putFloat(v)
        return writeBytesAtomic(File(baseDir, "$id.f32"), buf.array())
    }

    private fun writeBytesAtomic(target: File, bytes: ByteArray): Boolean = runCatching {
        target.parentFile?.mkdirs()
        val tmp = File(target.parentFile, "${target.name}.tmp")
        tmp.writeBytes(bytes)
        // Attempt atomic rename first (POSIX/Android replaces destination without a missing-file window).
        if (tmp.renameTo(target)) {
            return@runCatching true
        }
        // Fallback for filesystems (e.g. Windows JVM) where renameTo does not overwrite existing files.
        if (target.exists() && target.delete() && tmp.renameTo(target)) {
            return@runCatching true
        }
        target.writeBytes(bytes)
        tmp.delete()
        true
    }.getOrDefault(false)

    private fun sanitizeName(raw: String): String =
        raw.replace('\t', ' ').replace('\n', ' ').replace('\r', ' ').trim()

    companion object {
        private const val INDEX_FILE_NAME = "index.tsv"
        private const val REL_DIR = "speaker/known"

        fun fromContext(context: Context): KnownVoicesStore {
            val appCtx = context.applicationContext ?: context
            return KnownVoicesStore(File(appCtx.filesDir, REL_DIR))
        }
    }
}
