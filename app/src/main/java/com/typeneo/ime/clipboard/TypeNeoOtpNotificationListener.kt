package com.typeneo.ime.clipboard

import android.app.Notification
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.provider.Settings
import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification
import com.typeneo.settings.ExtraImePrefsStore

/**
 * Primary OTP capture path using Android's NotificationListenerService.
 * Requires zero SMS permissions and supports SMS, WeChat, email, and bank app notifications.
 *
 * Reads SharedPreferences directly to avoid eagerly booting TypeNeoAppGraph / Rust core.
 * Fails closed on error, skips group-summary notifications, and writes extracted codes
 * exclusively into [OtpMemoryVault] (RAM-only, 90s TTL, zero logging).
 */
class TypeNeoOtpNotificationListener : NotificationListenerService() {

    override fun onNotificationPosted(sbn: StatusBarNotification?) {
        if (sbn == null) return
        if (sbn.packageName == packageName) return
        if (sbn.isOngoing) return

        val enabled = runCatching {
            applicationContext
                .getSharedPreferences(ExtraImePrefsStore.PREFS_NAME, Context.MODE_PRIVATE)
                .getBoolean(ExtraImePrefsStore.KEY_OTP_AUTO_FILL_ON, true)
        }.getOrDefault(false)
        if (!enabled) return

        val notification = sbn.notification ?: return
        if ((notification.flags and Notification.FLAG_GROUP_SUMMARY) != 0) return

        val extras = notification.extras
        val parts = LinkedHashSet<String>()
        if (extras != null) {
            extras.getCharSequence(Notification.EXTRA_TITLE)?.toString()?.trim()?.takeIf { it.isNotEmpty() }?.let(parts::add)
            extras.getCharSequence(Notification.EXTRA_TEXT)?.toString()?.trim()?.takeIf { it.isNotEmpty() }?.let(parts::add)
            extras.getCharSequence(Notification.EXTRA_BIG_TEXT)?.toString()?.trim()?.takeIf { it.isNotEmpty() }?.let(parts::add)
            extras.getCharSequence(Notification.EXTRA_SUB_TEXT)?.toString()?.trim()?.takeIf { it.isNotEmpty() }?.let(parts::add)
            extras.getCharSequenceArray(Notification.EXTRA_TEXT_LINES)?.forEach { line ->
                line?.toString()?.trim()?.takeIf { it.isNotEmpty() }?.let(parts::add)
            }
        }
        notification.tickerText?.toString()?.trim()?.takeIf { it.isNotEmpty() }?.let(parts::add)
        if (parts.isEmpty()) return

        val combined = parts.joinToString("\n")
        OtpMemoryVault.offerFromMessage(combined, sourceLabel = "通知")
    }

    companion object {
        fun isNotificationListenerEnabled(context: Context): Boolean = runCatching {
            val flat = Settings.Secure.getString(
                context.contentResolver,
                "enabled_notification_listeners",
            ) ?: return@runCatching false
            val target = ComponentName(context, TypeNeoOtpNotificationListener::class.java)
            val full = target.flattenToString()
            val short = target.flattenToShortString()
            flat.split(':').any { it == full || it == short }
        }.getOrDefault(false)

        fun openNotificationListenerSettings(context: Context) {
            runCatching {
                val intent = Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                context.startActivity(intent)
            }
        }
    }
}
