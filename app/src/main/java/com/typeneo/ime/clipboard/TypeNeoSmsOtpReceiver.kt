package com.typeneo.ime.clipboard

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.provider.Telephony
import com.typeneo.settings.ExtraImePrefsStore

/**
 * Optional opt-in SMS broadcast fallback for OTP capture when system notification content is hidden.
 *
 * Reads SharedPreferences directly to avoid cold-starting TypeNeoAppGraph / Rust core on every SMS.
 * Strictly inactive unless both `otpAutoFillOn` and `otpSmsFallbackOn` are enabled by the user.
 * Extracted codes go exclusively to [OtpMemoryVault] (RAM-only, 90s TTL, zero logging).
 */
class TypeNeoSmsOtpReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context?, intent: Intent?) {
        if (context == null || intent?.action != Telephony.Sms.Intents.SMS_RECEIVED_ACTION) return
        val enabled = runCatching {
            val sp = context.applicationContext
                .getSharedPreferences(ExtraImePrefsStore.PREFS_NAME, Context.MODE_PRIVATE)
            sp.getBoolean(ExtraImePrefsStore.KEY_OTP_AUTO_FILL_ON, true) &&
                sp.getBoolean(ExtraImePrefsStore.KEY_OTP_SMS_FALLBACK_ON, false)
        }.getOrDefault(false)
        if (!enabled) return

        val messages = runCatching {
            Telephony.Sms.Intents.getMessagesFromIntent(intent)
        }.getOrNull() ?: return
        val body = messages.mapNotNull { it?.messageBody?.takeIf(String::isNotEmpty) }.joinToString("")
        if (body.isBlank()) return

        OtpMemoryVault.offerFromMessage(body, sourceLabel = "短信")
    }
}
