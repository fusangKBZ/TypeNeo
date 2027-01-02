package com.typeneo.settings

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID

/**
 * Configurable style definition for Rewrite / Help-Write (`帮写改写`).
 *
 * Uses explicit `org.json` serialization (zero reflection) so R8 minification cannot strip fields.
 */
data class RewriteStyleItem(
    val id: String,
    val label: String,
    val promptInstruction: String,
    val enabled: Boolean = true,
    val isBuiltin: Boolean = false,
)

interface RewriteStyleStorePort {
    fun listAll(): List<RewriteStyleItem>
    fun listEnabled(): List<RewriteStyleItem>
    fun findById(id: String): RewriteStyleItem?
    fun addCustom(label: String, promptInstruction: String): RewriteStyleItem?
    fun update(id: String, label: String, promptInstruction: String): Boolean
    fun setEnabled(id: String, enabled: Boolean): Boolean
    fun moveBy(id: String, delta: Int): Boolean
    fun moveToTop(id: String): Boolean
    fun reorder(orderedIds: List<String>): Boolean
    fun deleteCustom(id: String): Boolean
    fun resetDefaults()

    companion object {
        fun defaultBuiltins(): List<RewriteStyleItem> = listOf(
            RewriteStyleItem(
                id = "polish",
                label = "润色",
                promptInstruction = "请在不改变原意的前提下润色这段文字，使其更流畅、自然、有文采。",
                enabled = true,
                isBuiltin = true,
            ),
            RewriteStyleItem(
                id = "short",
                label = "精简",
                promptInstruction = "请大幅精简这段文字，去除冗余修饰，保留核心信息，表达凝练清晰。",
                enabled = true,
                isBuiltin = true,
            ),
            RewriteStyleItem(
                id = "formal",
                label = "改正式",
                promptInstruction = "请将这段文字改写为正式、得体、专业的书面公文或商务表达。",
                enabled = true,
                isBuiltin = true,
            ),
            RewriteStyleItem(
                id = "eq",
                label = "高情商",
                promptInstruction = "请将这段文字改写为高情商、委婉得体、照顾对方感受且不卑不亢的表达。",
                enabled = true,
                isBuiltin = true,
            ),
            RewriteStyleItem(
                id = "cont",
                label = "续写",
                promptInstruction = "请承接这段文字的语气与上下文，自然续写下文，保持逻辑连贯。",
                enabled = true,
                isBuiltin = true,
            ),
            RewriteStyleItem(
                id = "en",
                label = "译英文",
                promptInstruction = "请将这段文字准确、地道地翻译为自然流畅的英文。",
                enabled = true,
                isBuiltin = true,
            ),
        )
    }
}

open class InMemoryRewriteStyleStore(
    initialItems: List<RewriteStyleItem> = RewriteStyleStorePort.defaultBuiltins(),
) : RewriteStyleStorePort {
    private val lock = Any()
    private val items = initialItems.toMutableList()

    override fun listAll(): List<RewriteStyleItem> = synchronized(lock) { items.toList() }

    override fun listEnabled(): List<RewriteStyleItem> = synchronized(lock) {
        items.filter { it.enabled }.ifEmpty { items.take(1) }
    }

    override fun findById(id: String): RewriteStyleItem? = synchronized(lock) {
        items.firstOrNull { it.id == id }
    }

    override fun addCustom(label: String, promptInstruction: String): RewriteStyleItem? = synchronized(lock) {
        val cleanLabel = label.trim()
        val cleanPrompt = promptInstruction.trim()
        if (cleanLabel.isEmpty() || cleanPrompt.isEmpty()) return null
        val created = RewriteStyleItem(
            id = "custom_${UUID.randomUUID().toString().replace("-", "").take(8)}",
            label = cleanLabel.take(16),
            promptInstruction = cleanPrompt.take(600),
            enabled = true,
            isBuiltin = false,
        )
        items.add(created)
        onMutatedLocked(items)
        created
    }

    override fun update(id: String, label: String, promptInstruction: String): Boolean = synchronized(lock) {
        val idx = items.indexOfFirst { it.id == id }
        if (idx < 0) return false
        val cleanLabel = label.trim()
        val cleanPrompt = promptInstruction.trim()
        if (cleanLabel.isEmpty() || cleanPrompt.isEmpty()) return false
        val cur = items[idx]
        items[idx] = cur.copy(
            label = cleanLabel.take(16),
            promptInstruction = cleanPrompt.take(600),
        )
        onMutatedLocked(items)
        true
    }

    override fun setEnabled(id: String, enabled: Boolean): Boolean = synchronized(lock) {
        val idx = items.indexOfFirst { it.id == id }
        if (idx < 0) return false
        val cur = items[idx]
        if (cur.enabled == enabled) return true
        if (!enabled && items.count { it.enabled } <= 1) {
            return false // Always keep at least one enabled style
        }
        items[idx] = cur.copy(enabled = enabled)
        onMutatedLocked(items)
        true
    }

    override fun moveBy(id: String, delta: Int): Boolean = synchronized(lock) {
        if (delta == 0) return false
        val idx = items.indexOfFirst { it.id == id }
        if (idx < 0) return false
        val target = idx + delta
        if (target !in items.indices) return false
        val moved = items.removeAt(idx)
        items.add(target, moved)
        onMutatedLocked(items)
        true
    }

    override fun moveToTop(id: String): Boolean = synchronized(lock) {
        val idx = items.indexOfFirst { it.id == id }
        if (idx <= 0) return false
        val moved = items.removeAt(idx)
        items.add(0, moved)
        onMutatedLocked(items)
        true
    }

    override fun reorder(orderedIds: List<String>): Boolean = synchronized(lock) {
        if (orderedIds.isEmpty() || items.size <= 1) return false
        val byId = items.associateBy { it.id }
        val reordered = ArrayList<RewriteStyleItem>(items.size)
        val seen = HashSet<String>(items.size)
        for (rawId in orderedIds) {
            val id = rawId.trim()
            val item = byId[id] ?: continue
            if (seen.add(id)) {
                reordered.add(item)
            }
        }
        for (item in items) {
            if (seen.add(item.id)) {
                reordered.add(item)
            }
        }
        if (reordered == items) return false
        items.clear()
        items.addAll(reordered)
        onMutatedLocked(items)
        true
    }

    override fun deleteCustom(id: String): Boolean = synchronized(lock) {
        val idx = items.indexOfFirst { it.id == id }
        if (idx < 0) return false
        val cur = items[idx]
        if (cur.isBuiltin) return false
        if (cur.enabled && items.count { it.enabled } <= 1) {
            // Re-enable first remaining style so UI never becomes empty
            val fallbackIdx = items.indexOfFirst { it.id != id }
            if (fallbackIdx >= 0) {
                items[fallbackIdx] = items[fallbackIdx].copy(enabled = true)
            }
        }
        items.removeAt(idx)
        onMutatedLocked(items)
        true
    }

    override fun resetDefaults() {
        synchronized(lock) {
            items.clear()
            items.addAll(RewriteStyleStorePort.defaultBuiltins())
            onMutatedLocked(items)
        }
    }

    protected open fun onMutatedLocked(snapshot: List<RewriteStyleItem>) = Unit
}

class FileRewriteStyleStore(
    private val storageFile: File,
) : InMemoryRewriteStyleStore(loadFromFile(storageFile)) {

    override fun onMutatedLocked(snapshot: List<RewriteStyleItem>) {
        persistToFile(storageFile, snapshot)
    }

    companion object {
        private fun loadFromFile(file: File): List<RewriteStyleItem> {
            if (!file.isFile) return RewriteStyleStorePort.defaultBuiltins()
            return runCatching {
                val arr = JSONArray(file.readText(Charsets.UTF_8))
                val out = ArrayList<RewriteStyleItem>(arr.length())
                val seenIds = HashSet<String>()
                for (i in 0 until arr.length()) {
                    val obj = arr.optJSONObject(i) ?: continue
                    val id = obj.optString("id").trim()
                    val label = obj.optString("label").trim()
                    val prompt = obj.optString("promptInstruction").trim()
                    if (id.isEmpty() || label.isEmpty() || prompt.isEmpty() || !seenIds.add(id)) continue
                    out.add(
                        RewriteStyleItem(
                            id = id,
                            label = label,
                            promptInstruction = prompt,
                            enabled = obj.optBoolean("enabled", true),
                            isBuiltin = obj.optBoolean("isBuiltin", false),
                        ),
                    )
                }
                if (out.isEmpty()) {
                    RewriteStyleStorePort.defaultBuiltins()
                } else {
                    if (out.none { it.enabled }) {
                        out[0] = out[0].copy(enabled = true)
                    }
                    out
                }
            }.getOrElse { RewriteStyleStorePort.defaultBuiltins() }
        }

        private fun persistToFile(file: File, snapshot: List<RewriteStyleItem>) {
            runCatching {
                file.parentFile?.mkdirs()
                val arr = JSONArray()
                for (item in snapshot) {
                    arr.put(
                        JSONObject().apply {
                            put("id", item.id)
                            put("label", item.label)
                            put("promptInstruction", item.promptInstruction)
                            put("enabled", item.enabled)
                            put("isBuiltin", item.isBuiltin)
                        },
                    )
                }
                val tmp = File(file.parentFile, "${file.name}.tmp")
                tmp.writeText(arr.toString(), Charsets.UTF_8)
                if (file.exists()) file.delete()
                tmp.renameTo(file)
            }
        }
    }
}
