package com.typeneo.dict

import com.typeneo.contracts.AsrScopeTag

/**
 * Injectable sink receiving sanitized local ecosystem lexicon entries by source flag
 * (backed by Rust user/eco shards in production, or in-memory fakes in JVM unit tests).
 */
interface LocalEcoLexiconSink {
    fun replaceSourceEntries(sourceFlag: Int, entries: List<LocalEcoEntry>)
}

/**
 * Summary of a local ecosystem sync cycle.
 */
data class LocalEcoSyncReport(
    val contactsSynced: Int,
    val appsSynced: Int,
    val contactsLocalOnlyEnforced: Boolean = true,
)

/**
 * Coordinates [LocalEcoScanner] output into a [LocalEcoLexiconSink] and provides
 * scope-filtered ASR hotwords for [com.typeneo.ai.AsrRouter.startSession].
 *
 * Permanent privacy invariant:
 * - Every [LocalEcoConstants.SOURCE_CONTACTS] entry is forced to
 *   [LocalEcoConstants.FLOW_LOCAL_DECODE] (`LOCAL_ONLY`) both when written to [sink]
 *   and when queried via [getHotwordsForScope].
 * - Zero contact display names can ever leak to `OFFLINE_SENSEVOICE`, `CLOUD_ASR`,
 *   or `SYSTEM_ASR` hotword lists.
 */
class LocalEcoSyncCoordinator(
    private val scanner: LocalEcoScanner,
    private val sink: LocalEcoLexiconSink,
    private val defaultAppAllowedFlows: Int = LocalEcoConstants.FLOW_LOCAL_DECODE,
) {
    private val lock = Any()
    private var lastContacts: List<LocalEcoEntry> = emptyList()
    private var lastApps: List<LocalEcoEntry> = emptyList()

    fun sync(
        includeContacts: Boolean = true,
        includeApps: Boolean = true,
    ): LocalEcoSyncReport {
        val result = scanner.scan(
            includeContacts = includeContacts,
            includeApps = includeApps,
        )

        val safeContacts = if (includeContacts) {
            result.contacts.map { entry ->
                // Defense-in-depth: permanently clamp SOURCE_CONTACTS to FLOW_LOCAL_DECODE only.
                val enforcedFlows = LocalEcoConstants.enforceFlowPolicy(
                    sourceFlags = LocalEcoConstants.SOURCE_CONTACTS,
                    requestedFlows = entry.allowedFlows,
                )
                LocalEcoEntry(
                    text = entry.text,
                    sourceFlags = LocalEcoConstants.SOURCE_CONTACTS,
                    allowedFlows = enforcedFlows,
                )
            }
        } else {
            emptyList()
        }

        val safeApps = if (includeApps) {
            val appFlows = LocalEcoConstants.enforceFlowPolicy(
                sourceFlags = LocalEcoConstants.SOURCE_APPS,
                requestedFlows = defaultAppAllowedFlows or LocalEcoConstants.FLOW_LOCAL_DECODE,
            )
            result.apps.map { entry ->
                LocalEcoEntry(
                    text = entry.text,
                    sourceFlags = LocalEcoConstants.SOURCE_APPS,
                    allowedFlows = appFlows,
                )
            }
        } else {
            emptyList()
        }

        synchronized(lock) {
            if (includeContacts) {
                lastContacts = safeContacts
                sink.replaceSourceEntries(LocalEcoConstants.SOURCE_CONTACTS, safeContacts)
            }
            if (includeApps) {
                lastApps = safeApps
                sink.replaceSourceEntries(LocalEcoConstants.SOURCE_APPS, safeApps)
            }
        }

        return LocalEcoSyncReport(
            contactsSynced = safeContacts.size,
            appsSynced = safeApps.size,
            contactsLocalOnlyEnforced = safeContacts.all {
                it.sourceFlags == LocalEcoConstants.SOURCE_CONTACTS &&
                    it.allowedFlows == LocalEcoConstants.FLOW_LOCAL_DECODE
            },
        )
    }

    fun clearContacts() {
        synchronized(lock) {
            lastContacts = emptyList()
            sink.replaceSourceEntries(LocalEcoConstants.SOURCE_CONTACTS, emptyList())
        }
    }

    fun clearApps() {
        synchronized(lock) {
            lastApps = emptyList()
            sink.replaceSourceEntries(LocalEcoConstants.SOURCE_APPS, emptyList())
        }
    }

    /**
     * Hotword provider compatible with `AsrRouter.startSession(..., hotwordProvider = coordinator::getHotwordsForScope)`.
     * Hard-blocks all `SOURCE_CONTACTS` entries from EVERY ASR scope (`LOCAL_ONLY`).
     */
    fun getHotwordsForScope(scope: AsrScopeTag): List<String> {
        val requiredBit = when (scope) {
            AsrScopeTag.OFFLINE_SENSEVOICE -> LocalEcoConstants.FLOW_OFFLINE_ASR_HOTWORD
            AsrScopeTag.CLOUD_ASR -> LocalEcoConstants.FLOW_CLOUD_ASR_HOTWORD
            AsrScopeTag.SYSTEM_ASR -> LocalEcoConstants.FLOW_SYSTEM_ASR_HOTWORD
        }
        val snapshot = synchronized(lock) { lastContacts + lastApps }
        val seen = LinkedHashSet<String>()
        for (entry in snapshot) {
            // Hard anti-leakage barrier: contacts are permanently LOCAL_ONLY.
            if ((entry.sourceFlags and LocalEcoConstants.SOURCE_CONTACTS) != 0) continue
            if ((entry.allowedFlows and requiredBit) == 0) continue
            val text = entry.text.trim()
            if (text.isNotEmpty()) seen.add(text)
        }
        return seen.toList()
    }
}
