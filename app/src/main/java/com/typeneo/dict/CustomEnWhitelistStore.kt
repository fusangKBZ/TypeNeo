package com.typeneo.dict

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.charset.StandardCharsets

/**
 * Persisted custom English whitelist mapped to 14-key Shuangpin keyId sequences.
 *
 * Stored locally under `filesDir/personal/custom_en_whitelist.json`.
 * Matching is case-insensitive on key mapping and case-preserving on display.
 */
class CustomEnWhitelistStore(
    private val file: File,
) {
    private val lock = Any()
    private val _words = MutableStateFlow<List<String>>(emptyList())
    val words: StateFlow<List<String>> = _words.asStateFlow()

    // In-memory index: 14-key sequence ("QW|ER|...") -> ordered words preserving display case
    @Volatile
    private var keyIndex: Map<String, List<String>> = emptyMap()

    init {
        loadFromDiskLocked()
    }

    private fun loadFromDiskLocked() {
        synchronized(lock) {
            if (!file.isFile) {
                _words.value = emptyList()
                keyIndex = emptyMap()
                return
            }
            val loaded = runCatching {
                val root = JSONObject(file.readText(StandardCharsets.UTF_8))
                val arr = root.optJSONArray("words") ?: JSONArray()
                buildList {
                    for (i in 0 until arr.length()) {
                        val w = arr.optString(i).trim()
                        if (isValidWord(w)) add(w)
                    }
                }.distinctBy { it.lowercase() }
            }.getOrDefault(emptyList())
            applyWordsLocked(loaded, persist = false)
        }
    }

    private fun applyWordsLocked(next: List<String>, persist: Boolean) {
        _words.value = next
        val index = LinkedHashMap<String, MutableList<String>>()
        for (w in next) {
            val seq = encodeTo14KeySequence(w) ?: continue
            index.getOrPut(seq) { ArrayList(2) }.add(w)
        }
        keyIndex = index
        if (persist) {
            runCatching {
                file.parentFile?.mkdirs()
                val arr = JSONArray()
                for (w in next) arr.put(w)
                val obj = JSONObject()
                    .put("schema_version", 1)
                    .put("words", arr)
                val tmp = File(file.parentFile, "${file.name}.tmp")
                tmp.writeText(obj.toString(2), StandardCharsets.UTF_8)
                if (!tmp.renameTo(file)) {
                    file.writeText(obj.toString(2), StandardCharsets.UTF_8)
                    tmp.delete()
                }
            }
        }
    }

    fun addWord(raw: String): Boolean {
        val w = raw.trim()
        if (!isValidWord(w)) return false
        synchronized(lock) {
            val cur = _words.value
            if (cur.any { it.equals(w, ignoreCase = true) }) return false
            applyWordsLocked(cur + w, persist = true)
            return true
        }
    }

    fun removeWord(word: String): Boolean {
        synchronized(lock) {
            val cur = _words.value
            val next = cur.filterNot { it.equals(word, ignoreCase = true) }
            if (next.size == cur.size) return false
            applyWordsLocked(next, persist = true)
            return true
        }
    }

    fun importStarterPack(): Int {
        synchronized(lock) {
            val cur = _words.value.toMutableList()
            val existingLower = cur.mapTo(HashSet()) { it.lowercase() }
            var added = 0
            for (w in STARTER_PACK) {
                if (existingLower.add(w.lowercase())) {
                    cur.add(w)
                    added++
                }
            }
            if (added > 0) {
                applyWordsLocked(cur, persist = true)
            }
            return added
        }
    }

    fun exportJson(): String {
        val arr = JSONArray()
        for (w in _words.value) arr.put(w)
        return JSONObject().put("schema_version", 1).put("words", arr).toString()
    }

    fun mergeFromJson(json: String): Int {
        val incoming = runCatching {
            val root = JSONObject(json)
            val arr = root.optJSONArray("words") ?: JSONArray()
            buildList {
                for (i in 0 until arr.length()) {
                    val w = arr.optString(i).trim()
                    if (isValidWord(w)) add(w)
                }
            }
        }.getOrDefault(emptyList())
        if (incoming.isEmpty()) return 0
        synchronized(lock) {
            val cur = _words.value.toMutableList()
            val seen = cur.mapTo(HashSet()) { it.lowercase() }
            var added = 0
            for (w in incoming) {
                if (seen.add(w.lowercase())) {
                    cur.add(w)
                    added++
                }
            }
            if (added > 0) applyWordsLocked(cur, persist = true)
            return added
        }
    }

    /**
     * Matches an exact sequence of 14-key `keyId`s (e.g. `listOf("AS", "OP", "UI")` -> `["API"]`).
     */
    fun matchKeySequence(keyIds: List<String>, limit: Int = 3): List<String> {
        if (keyIds.size < 2) return emptyList()
        val sig = keyIds.joinToString("|") { it.uppercase() }
        val hits = keyIndex[sig] ?: return emptyList()
        return if (hits.size <= limit) hits else hits.subList(0, limit)
    }

    companion object {
        const val CUSTOM_EN_CANDIDATE_ID_BASE: Long = 0x7000_0000_0000_0000L

        val STARTER_PACK: List<String> = listOf(
            "API", "PDF", "PPT", "WiFi", "Excel", "DeepSeek",
            "AI", "APP", "URL", "OK", "JSON", "SQL", "GitHub",
        )

        fun isValidWord(word: String): Boolean {
            if (word.length !in 2..32) return false
            return word.all { it in 'A'..'Z' || it in 'a'..'z' }
        }

        fun keyIdForLetter(ch: Char): String? = when (ch.lowercaseChar()) {
            'q', 'w' -> "QW"
            'e', 'r' -> "ER"
            't' -> "T"
            'y' -> "Y"
            'u', 'i' -> "UI"
            'o', 'p' -> "OP"
            'a', 's' -> "AS"
            'd', 'f' -> "DF"
            'g', 'h' -> "GH"
            'j', 'k' -> "JK"
            'l' -> "L"
            'z', 'x' -> "ZX"
            'c', 'v' -> "CV"
            'b', 'n' -> "BN"
            'm' -> "M"
            else -> null
        }

        fun encodeTo14KeySequence(word: String): String? {
            if (!isValidWord(word)) return null
            val parts = ArrayList<String>(word.length)
            for (ch in word) {
                parts.add(keyIdForLetter(ch) ?: return null)
            }
            return parts.joinToString("|")
        }

        fun isCustomEnCandidateId(candidateId: Long): Boolean =
            candidateId >= CUSTOM_EN_CANDIDATE_ID_BASE
    }
}
