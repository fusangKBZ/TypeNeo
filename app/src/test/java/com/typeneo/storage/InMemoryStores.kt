package com.typeneo.storage

import com.typeneo.contracts.ClipboardBucket
import com.typeneo.contracts.ClipboardRecord
import com.typeneo.contracts.ClipboardStorePort
import com.typeneo.contracts.InputCapabilityPolicy
import com.typeneo.contracts.PhraseStorePort
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write

class InMemoryPhraseStore(
    initialPhrases: List<String> = emptyList(),
) : PhraseStorePort {

    private val lock = ReentrantReadWriteLock()
    private val genSeq = AtomicLong(1L)
    private var activePhrases: MutableList<String> = initialPhrases.toMutableList()
    private val stagedRestores = mutableMapOf<String, Pair<Long, List<String>>>()

    override fun listPhrases(): List<String> = lock.read { activePhrases.toList() }

    override fun addPhrase(text: String) {
        if (text.isBlank()) return
        lock.write {
            if (!activePhrases.contains(text)) {
                activePhrases.add(text)
            }
        }
    }

    override fun deletePhrase(text: String) {
        lock.write {
            activePhrases.remove(text)
        }
    }

    override fun exportJsonSnapshot(): String = lock.read {
        serializePhrases(activePhrases)
    }

    override fun <T> withReadSnapshotLock(block: (phrasesJson: String) -> T): T = lock.read {
        block(serializePhrases(activePhrases))
    }

    override fun prepareRestoreStage(
        restoreId: String,
        phrasesJson: String,
        overwrite: Boolean,
    ): Long {
        val incoming = parsePhrases(phrasesJson)
        return lock.write {
            val gen = genSeq.incrementAndGet()
            val merged = if (overwrite) {
                incoming
            } else {
                val combined = activePhrases.toMutableList()
                for (item in incoming) {
                    if (!combined.contains(item)) combined.add(item)
                }
                combined
            }
            stagedRestores[restoreId] = gen to merged
            gen
        }
    }

    override fun activateGeneration(restoreId: String, phraseGen: Long) {
        lock.write {
            val staged = stagedRestores.remove(restoreId) ?: return
            if (staged.first == phraseGen) {
                activePhrases = staged.second.toMutableList()
            }
        }
    }

    override fun discardStage(restoreId: String) {
        lock.write {
            stagedRestores.remove(restoreId)
        }
    }

    private fun serializePhrases(items: List<String>): String {
        val sb = StringBuilder()
        sb.append('[')
        items.forEachIndexed { idx, s ->
            if (idx > 0) sb.append(',')
            sb.append('"')
            for (ch in s) {
                when (ch) {
                    '\\' -> sb.append("\\\\")
                    '"' -> sb.append("\\\"")
                    '\b' -> sb.append("\\b")
                    '\u000C' -> sb.append("\\f")
                    '\n' -> sb.append("\\n")
                    '\r' -> sb.append("\\r")
                    '\t' -> sb.append("\\t")
                    else -> if (ch.code < 0x20) {
                        sb.append("\\u%04x".format(ch.code))
                    } else {
                        sb.append(ch)
                    }
                }
            }
            sb.append('"')
        }
        sb.append(']')
        return sb.toString()
    }

    private fun parsePhrases(json: String): List<String> {
        val s = json.trim()
        require(s.startsWith('[') && s.endsWith(']')) { "Expected JSON array" }
        val result = mutableListOf<String>()
        var i = 1
        val end = s.length - 1
        var expectElement = false
        while (i < end) {
            while (i < end && s[i].isWhitespace()) i++
            if (i >= end) break
            require(s[i] == '"') { "Expected string element at index $i" }
            expectElement = false
            i++
            val sb = StringBuilder()
            while (i < end && s[i] != '"') {
                val ch = s[i]
                require(ch.code >= 0x20) { "Unescaped control char at index $i" }
                if (ch == '\\') {
                    i++
                    require(i < end) { "Unterminated escape sequence" }
                    when (val esc = s[i]) {
                        '"', '\\', '/' -> sb.append(esc)
                        'b' -> sb.append('\b')
                        'f' -> sb.append('\u000C')
                        'n' -> sb.append('\n')
                        'r' -> sb.append('\r')
                        't' -> sb.append('\t')
                        'u' -> {
                            require(i + 4 < end) { "Invalid unicode escape" }
                            val hex = s.substring(i + 1, i + 5)
                            sb.append(hex.toInt(16).toChar())
                            i += 4
                        }
                        else -> throw IllegalArgumentException("Invalid escape: \\$esc")
                    }
                } else {
                    sb.append(ch)
                }
                i++
            }
            require(i < end && s[i] == '"') { "Unterminated string element" }
            i++
            result.add(sb.toString())
            while (i < end && s[i].isWhitespace()) i++
            if (i < end) {
                require(s[i] == ',') { "Expected comma at index $i" }
                expectElement = true
                i++
            }
        }
        require(!expectElement) { "Trailing comma in JSON array" }
        return result
    }
}

class InMemoryClipboardStore : ClipboardStorePort {

    private val nextId = AtomicLong(1L)
    private val records = mutableListOf<ClipboardRecord>()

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
                id = nextId.getAndIncrement(),
                bucket = ClipboardBucket.RECENT,
                text = text,
                isSensitive = isSensitive,
                createdAtMs = System.currentTimeMillis(),
            ),
        )
    }

    @Synchronized
    override fun moveBucket(id: Long, targetBucket: ClipboardBucket) {
        val idx = records.indexOfFirst { it.id == id }
        if (idx >= 0) {
            records[idx] = records[idx].copy(bucket = targetBucket)
        }
    }

    @Synchronized
    override fun delete(id: Long) {
        records.removeAll { it.id == id }
    }

    @Synchronized
    override fun clearBucket(bucket: ClipboardBucket) {
        records.removeAll { it.bucket == bucket }
    }

    @Synchronized
    override fun restoreRecord(record: ClipboardRecord, policy: InputCapabilityPolicy) {
        if (record.text.isEmpty()) return
        val idToUse = if (record.id > 0L && records.none { it.id == record.id }) {
            var cur = nextId.get()
            while (record.id >= cur && !nextId.compareAndSet(cur, record.id + 1L)) {
                cur = nextId.get()
            }
            record.id
        } else {
            nextId.getAndIncrement()
        }
        records.add(record.copy(id = idToUse))
    }
}
