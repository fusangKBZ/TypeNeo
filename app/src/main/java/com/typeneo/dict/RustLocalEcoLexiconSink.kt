package com.typeneo.dict

import uniffi.rust_ime_core.DictImportFormat
import uniffi.rust_ime_core.TypeNeoCore
import java.io.File
import java.util.concurrent.atomic.AtomicLong

/**
 * Production [LocalEcoLexiconSink] persisting scanned local ecosystem entries (Contacts / Apps)
 * as real Rust-mounted `TNSHD1` shards.
 *
 * Permanent privacy red line:
 * - [LocalEcoConstants.SOURCE_CONTACTS] is HARD-CLAMPED to [LocalEcoConstants.FLOW_LOCAL_DECODE]
 *   only (`LOCAL_ONLY`) — never `FLOW_OFFLINE_ASR_HOTWORD`, `FLOW_CLOUD_ASR_HOTWORD`, or
 *   `FLOW_SYSTEM_ASR_HOTWORD`.
 */
class RustLocalEcoLexiconSink(
    private val rustCore: TypeNeoCore?,
    private val shardsDir: File,
    private val encoder: HanziXiaoheEncoder,
    private val cacheDir: File,
) : LocalEcoLexiconSink {

    private val importSeq = AtomicLong(1L)

    override fun replaceSourceEntries(sourceFlag: Int, entries: List<LocalEcoEntry>) {
        val core = rustCore ?: return
        shardsDir.mkdirs()
        cacheDir.mkdirs()

        // 1. Unmount & purge any previous shard carrying this sourceFlag (never touch core).
        val existing = runCatching { core.listShards() }.getOrDefault(emptyList())
        for (shard in existing) {
            if (shard.shardId == CORE_SHARD_ID) continue
            if ((shard.sourceFlags.toInt() and sourceFlag) != 0) {
                runCatching { core.unmountShard(shard.shardId, purgeFiles = true) }
            }
        }

        if (entries.isEmpty()) return

        // 2. Encode pure-Hanzi names into 2-column `<word>\t<xiaohe>` lines for Rust PlainTxt importer.
        val formattedLines = formatTwoColumnEntries(entries, encoder)
        if (formattedLines.isEmpty()) return

        val dstName = shardFileNameFor(sourceFlag)
        val dstShard = File(shardsDir, dstName)
        val enforcedFlows = enforcedAllowedFlowsFor(sourceFlag, entries)
        val importId = "eco_${sourceFlag}_${System.currentTimeMillis()}_${importSeq.getAndIncrement()}"
        val tmpTxt = File(cacheDir, "$importId.txt")

        try {
            tmpTxt.writeText(formattedLines.joinToString("\n") + "\n", Charsets.UTF_8)
            core.importDict(
                importId = importId,
                srcPath = tmpTxt.absolutePath,
                format = DictImportFormat.PLAIN_TXT,
                dstShardPath = dstShard.absolutePath,
                sourceFlags = sourceFlag.toUInt(),
                allowedFlows = enforcedFlows.toUInt(),
                progressCb = null,
            )
        } finally {
            runCatching { tmpTxt.delete() }
        }
    }

    companion object {
        const val CORE_SHARD_ID: String = "core_zh_v1"

        fun shardFileNameFor(sourceFlag: Int): String = when {
            (sourceFlag and LocalEcoConstants.SOURCE_CONTACTS) != 0 -> "contacts.tnshd1"
            (sourceFlag and LocalEcoConstants.SOURCE_APPS) != 0 -> "apps.tnshd1"
            else -> "eco_$sourceFlag.tnshd1"
        }

        fun enforcedAllowedFlowsFor(sourceFlag: Int, entries: List<LocalEcoEntry>): Int {
            // Hard anti-leakage barrier: Contacts are PERMANENTLY LOCAL_ONLY.
            if ((sourceFlag and LocalEcoConstants.SOURCE_CONTACTS) != 0) {
                return LocalEcoConstants.FLOW_LOCAL_DECODE
            }
            var merged = LocalEcoConstants.FLOW_LOCAL_DECODE
            for (entry in entries) {
                merged = merged or entry.allowedFlows
            }
            return LocalEcoConstants.enforceFlowPolicy(sourceFlag, merged)
        }

        fun formatTwoColumnEntries(
            entries: List<LocalEcoEntry>,
            encoder: HanziXiaoheEncoder,
        ): List<String> {
            val seen = LinkedHashSet<String>()
            val out = ArrayList<String>(entries.size)
            for (entry in entries) {
                val word = entry.text.trim()
                if (word.isEmpty() || !seen.add(word)) continue
                val code = encoder.encodeWord(word) ?: continue
                out.add("$word\t$code")
            }
            return out
        }
    }
}
