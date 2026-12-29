package com.typeneo.ime.clipboard

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Pure-RAM, zero-persistence vault holding at most one live OTP verification code.
 *
 * Guarantees:
 * - Never writes to disk, SharedPreferences, ClipboardStore history, logs, or network.
 * - Expires automatically after [DEFAULT_TTL_MS] (90s).
 * - Immediately wiped on [consume] and deduplicates repeat notification/SMS delivery of the same code.
 */
object OtpMemoryVault {
    const val DEFAULT_TTL_MS: Long = 90_000L

    data class OtpEntry(
        val code: String,
        val sourceLabel: String,
        val receivedAtMs: Long,
        val expiresAtMs: Long,
    )

    private val lock = Any()
    private val _activeOtp = MutableStateFlow<OtpEntry?>(null)
    val activeOtp: StateFlow<OtpEntry?> = _activeOtp.asStateFlow()

    private var lastConsumedCode: String? = null
    private var lastConsumedAtMs: Long = 0L

    fun offerFromMessage(
        text: String,
        sourceLabel: String,
        nowMs: Long = System.currentTimeMillis(),
        ttlMs: Long = DEFAULT_TTL_MS,
    ): OtpEntry? {
        if (text.isBlank()) return null
        val code = ClipboardSemanticAnalyzer.extractOtpCode(text) ?: return null
        val safeTtl = ttlMs.coerceAtLeast(1_000L)
        synchronized(lock) {
            if (lastConsumedCode == code && (nowMs - lastConsumedAtMs) in 0L until safeTtl) {
                return null
            }
            val current = _activeOtp.value
            if (current != null && current.code == code && nowMs < current.expiresAtMs) {
                return current
            }
            val entry = OtpEntry(
                code = code,
                sourceLabel = sourceLabel,
                receivedAtMs = nowMs,
                expiresAtMs = nowMs + safeTtl,
            )
            _activeOtp.value = entry
            return entry
        }
    }

    fun peekValid(nowMs: Long = System.currentTimeMillis()): OtpEntry? {
        synchronized(lock) {
            val current = _activeOtp.value ?: return null
            if (nowMs >= current.expiresAtMs) {
                _activeOtp.value = null
                return null
            }
            return current
        }
    }

    fun consume(code: String? = null, nowMs: Long = System.currentTimeMillis()) {
        synchronized(lock) {
            val current = _activeOtp.value
            val targetCode = code ?: current?.code
            if (!targetCode.isNullOrEmpty()) {
                lastConsumedCode = targetCode
                lastConsumedAtMs = nowMs
            }
            if (code == null || current == null || current.code == code) {
                _activeOtp.value = null
            }
        }
    }

    internal fun resetForTest() {
        synchronized(lock) {
            _activeOtp.value = null
            lastConsumedCode = null
            lastConsumedAtMs = 0L
        }
    }
}
