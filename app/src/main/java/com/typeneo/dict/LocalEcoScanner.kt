package com.typeneo.dict

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.provider.ContactsContract

/**
 * Bitmasks aligned strictly with `contracts/rust_ime_core.udl` and `rust-core/crates/typeneo-core/src/engine.rs`.
 */
object LocalEcoConstants {
    const val SOURCE_CORE: Int = 1 shl 0
    const val SOURCE_EXT: Int = 1 shl 1
    const val SOURCE_CONTACTS: Int = 1 shl 2
    const val SOURCE_APPS: Int = 1 shl 3
    const val SOURCE_USER: Int = 1 shl 4

    const val FLOW_LOCAL_DECODE: Int = 1 shl 0
    const val FLOW_OFFLINE_ASR_HOTWORD: Int = 1 shl 1
    const val FLOW_CLOUD_ASR_HOTWORD: Int = 1 shl 2
    const val FLOW_SYSTEM_ASR_HOTWORD: Int = 1 shl 3

    /** Contacts are permanently restricted to local decoding only (zero hotword / cloud export). */
    fun enforceFlowPolicy(sourceFlags: Int, requestedFlows: Int): Int {
        return if ((sourceFlags and SOURCE_CONTACTS) != 0) {
            requestedFlows and FLOW_LOCAL_DECODE
        } else {
            requestedFlows
        }
    }
}

data class LocalEcoEntry(
    val text: String,
    val sourceFlags: Int,
    val allowedFlows: Int,
) {
    init {
        require((sourceFlags and LocalEcoConstants.SOURCE_CONTACTS) == 0 || allowedFlows == LocalEcoConstants.FLOW_LOCAL_DECODE) {
            "SOURCE_CONTACTS entries must permanently stay LOCAL_ONLY (FLOW_LOCAL_DECODE)"
        }
    }
}

data class LocalEcoScanResult(
    val contacts: List<LocalEcoEntry>,
    val apps: List<LocalEcoEntry>,
) {
    val allEntries: List<LocalEcoEntry> get() = contacts + apps
}

fun interface ContactsNameSource {
    /** Must return display names ONLY — zero phone numbers, emails, or notes. */
    fun readContactNames(): List<String>
}

fun interface LauncherAppNameSource {
    /** Must query ACTION_MAIN + CATEGORY_LAUNCHER activities (NO QUERY_ALL_PACKAGES). */
    fun readLauncherAppNames(): List<String>
}

/**
 * Scans device contacts (display names only, zero phone numbers) and launcher app labels
 * without requiring QUERY_ALL_PACKAGES.
 *
 * Security invariant: every contact entry is permanently tagged with
 * [LocalEcoConstants.SOURCE_CONTACTS] + [LocalEcoConstants.FLOW_LOCAL_DECODE] (LOCAL_ONLY).
 */
class LocalEcoScanner(
    private val contactsSource: ContactsNameSource,
    private val appsSource: LauncherAppNameSource,
) {
    fun scan(
        includeContacts: Boolean = true,
        includeApps: Boolean = true,
    ): LocalEcoScanResult {
        val contacts = if (includeContacts) {
            normalizeNames(contactsSource.readContactNames()).map { name ->
                LocalEcoEntry(
                    text = name,
                    sourceFlags = LocalEcoConstants.SOURCE_CONTACTS,
                    allowedFlows = LocalEcoConstants.FLOW_LOCAL_DECODE,
                )
            }
        } else {
            emptyList()
        }

        val apps = if (includeApps) {
            normalizeNames(appsSource.readLauncherAppNames()).map { name ->
                LocalEcoEntry(
                    text = name,
                    sourceFlags = LocalEcoConstants.SOURCE_APPS,
                    allowedFlows = LocalEcoConstants.FLOW_LOCAL_DECODE,
                )
            }
        } else {
            emptyList()
        }

        return LocalEcoScanResult(contacts = contacts, apps = apps)
    }

    private fun normalizeNames(raw: List<String>): List<String> {
        val seen = LinkedHashSet<String>()
        for (item in raw) {
            val cleaned = item.trim().replace(CONTROL_CHAR_REGEX, "")
            if (cleaned.isEmpty() || cleaned.length > MAX_ENTRY_LEN) continue
            seen.add(cleaned)
        }
        return seen.toList()
    }

    companion object {
        private const val MAX_ENTRY_LEN = 64
        private val CONTROL_CHAR_REGEX = Regex("[\\p{Cntrl}]")

        /** Explicit single-column projection: display name ONLY (never phone numbers). */
        val CONTACTS_PROJECTION: Array<String> = arrayOf(
            ContactsContract.Contacts.DISPLAY_NAME_PRIMARY,
        )

        fun fromContext(context: Context): LocalEcoScanner {
            val appCtx = context.applicationContext
            val contacts = ContactsNameSource {
                val names = mutableListOf<String>()
                try {
                    appCtx.contentResolver.query(
                        ContactsContract.Contacts.CONTENT_URI,
                        CONTACTS_PROJECTION,
                        null,
                        null,
                        null,
                    )?.use { cursor ->
                        val nameIdx = cursor.getColumnIndex(ContactsContract.Contacts.DISPLAY_NAME_PRIMARY)
                        if (nameIdx >= 0) {
                            while (cursor.moveToNext()) {
                                val name = cursor.getString(nameIdx)
                                if (!name.isNullOrBlank()) names.add(name)
                            }
                        }
                    }
                } catch (_: SecurityException) {
                    // Permission not granted; return empty gracefully.
                }
                names
            }

            val apps = LauncherAppNameSource {
                val pm = appCtx.packageManager
                val launcherIntent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
                val resolved = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    pm.queryIntentActivities(launcherIntent, PackageManager.ResolveInfoFlags.of(0L))
                } else {
                    @Suppress("DEPRECATION")
                    pm.queryIntentActivities(launcherIntent, 0)
                }
                resolved.mapNotNull { info ->
                    info.loadLabel(pm)?.toString()?.takeIf { it.isNotBlank() }
                }
            }

            return LocalEcoScanner(contactsSource = contacts, appsSource = apps)
        }
    }
}
