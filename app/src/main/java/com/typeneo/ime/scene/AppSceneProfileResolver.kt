package com.typeneo.ime.scene

import android.text.InputType
import android.view.inputmethod.EditorInfo

/**
 * Per-app adaptive punctuation & voice-polish style profile.
 *
 * All detection and recent-app recording remain strictly local on-device.
 */
enum class AppSceneKind(val label: String) {
    GENERAL("通用默认"),
    CHAT("聊天社交"),
    DOC_FORMAL("公文文档"),
    CODE_TERMINAL("代码终端"),
}

data class AppSceneProfile(
    val kind: AppSceneKind,
    val preferHalfWidthPunct: Boolean,
    val voicePolishHint: String?,
    val stripTrailingPeriodInVoice: Boolean,
)

object AppSceneProfileResolver {
    private val CHAT_PACKAGES = setOf(
        "com.tencent.mm",
        "com.tencent.mobileqq",
        "com.alibaba.android.rimet",
        "com.ss.android.lark",
        "com.larksuite.suite",
        "org.telegram.messenger",
        "com.whatsapp",
        "com.android.mms",
        "com.google.android.apps.messaging",
        "com.discord",
        "com.slack",
    )

    private val DOC_FORMAL_PACKAGES = setOf(
        "cn.wps.moffice_eng",
        "com.microsoft.office.word",
        "com.microsoft.office.outlook",
        "com.miui.notes",
        "com.samsung.android.app.notes",
        "com.android.notes",
        "notion.id",
        "com.google.android.gm",
        "com.tencent.androidqqmail",
        "com.netease.mail",
        "com.netease.mobimail",
        "com.google.android.apps.docs",
        "com.google.android.apps.docs.editors.docs",
        "com.tencent.docs",
    )

    private val CODE_TERMINAL_EXACT_PACKAGES = setOf(
        "com.termux",
        "com.github.android",
        "com.sonelli.juicessh",
        "com.server.auditor.ssh.client",
        "io.spck",
        "com.rhmsoft.code",
    )

    private val CODE_TERMINAL_PREFIXES = listOf(
        "com.foxdebug.acode",
    )

    const val MAX_RECENT_HOST_PACKAGES = 16

    fun profileForKind(kind: AppSceneKind): AppSceneProfile = when (kind) {
        AppSceneKind.CHAT -> AppSceneProfile(
            kind = AppSceneKind.CHAT,
            preferHalfWidthPunct = false,
            voicePolishHint = "语气自然简短，像日常聊天一样清晰顺畅，保留口语感，不要官腔。",
            stripTrailingPeriodInVoice = true,
        )

        AppSceneKind.DOC_FORMAL -> AppSceneProfile(
            kind = AppSceneKind.DOC_FORMAL,
            preferHalfWidthPunct = false,
            voicePolishHint = "措辞正式、准确、有条理，适合公文、邮件或文档正文。",
            stripTrailingPeriodInVoice = false,
        )

        AppSceneKind.CODE_TERMINAL -> AppSceneProfile(
            kind = AppSceneKind.CODE_TERMINAL,
            preferHalfWidthPunct = true,
            voicePolishHint = null,
            stripTrailingPeriodInVoice = true,
        )

        AppSceneKind.GENERAL -> AppSceneProfile(
            kind = AppSceneKind.GENERAL,
            preferHalfWidthPunct = false,
            voicePolishHint = null,
            stripTrailingPeriodInVoice = false,
        )
    }

    fun detectKind(
        packageName: String?,
        inputType: Int = 0,
        overrides: Map<String, AppSceneKind> = emptyMap(),
    ): AppSceneKind {
        val pkg = packageName?.trim().orEmpty()
        // Explicit user override takes precedence over heuristics (still respect URI/email below only when auto).
        if (pkg.isNotEmpty()) {
            overrides[pkg]?.let { return it }
        }

        // Input variation check for URI / Email fields -> half-width punctuation
        val cls = inputType and InputType.TYPE_MASK_CLASS
        val variation = inputType and InputType.TYPE_MASK_VARIATION
        if (cls == InputType.TYPE_CLASS_TEXT && (
                variation == InputType.TYPE_TEXT_VARIATION_URI ||
                    variation == InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS ||
                    variation == InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS
                )
        ) {
            return AppSceneKind.CODE_TERMINAL
        }

        if (pkg.isEmpty()) return AppSceneKind.GENERAL
        if (pkg in CODE_TERMINAL_EXACT_PACKAGES || CODE_TERMINAL_PREFIXES.any { pkg.startsWith(it) }) {
            return AppSceneKind.CODE_TERMINAL
        }
        if (pkg in CHAT_PACKAGES) return AppSceneKind.CHAT
        if (pkg in DOC_FORMAL_PACKAGES) return AppSceneKind.DOC_FORMAL
        return AppSceneKind.GENERAL
    }

    fun resolve(
        editorInfo: EditorInfo?,
        autoEnabled: Boolean,
        overrides: Map<String, AppSceneKind>,
    ): AppSceneProfile {
        if (!autoEnabled) return profileForKind(AppSceneKind.GENERAL)
        val kind = detectKind(
            packageName = editorInfo?.packageName,
            inputType = editorInfo?.inputType ?: 0,
            overrides = overrides,
        )
        return profileForKind(kind)
    }

    fun resolveByParams(
        packageName: String?,
        inputType: Int,
        autoEnabled: Boolean,
        overrides: Map<String, AppSceneKind>,
    ): AppSceneProfile {
        if (!autoEnabled) return profileForKind(AppSceneKind.GENERAL)
        return profileForKind(detectKind(packageName, inputType, overrides))
    }

    /**
     * Maps Chinese full-width punctuation to ASCII half-width when `halfWidth` is active.
     */
    fun mapPunctuation(ch: String, halfWidth: Boolean): String {
        if (!halfWidth) return ch
        return when (ch) {
            "，" -> ","
            "。" -> "."
            "、" -> "/"
            "；" -> ";"
            "：" -> ":"
            "？" -> "?"
            "！" -> "!"
            "（" -> "("
            "）" -> ")"
            else -> ch
        }
    }

    fun stripTrailingChinesePeriod(text: String): String {
        val trimmed = text.trimEnd()
        return if (trimmed.endsWith("。") && trimmed.length > 1) {
            trimmed.dropLast(1)
        } else {
            text
        }
    }

    fun recordRecentPackage(existing: List<String>, packageName: String?): List<String> {
        val pkg = packageName?.trim().orEmpty()
        if (pkg.isEmpty()) return existing
        val updated = ArrayList<String>(MAX_RECENT_HOST_PACKAGES)
        updated.add(pkg)
        for (item in existing) {
            if (item != pkg && item.isNotBlank() && updated.size < MAX_RECENT_HOST_PACKAGES) {
                updated.add(item)
            }
        }
        return updated
    }

    fun nextOverrideCycle(current: AppSceneKind?): AppSceneKind? = when (current) {
        null -> AppSceneKind.CHAT
        AppSceneKind.CHAT -> AppSceneKind.DOC_FORMAL
        AppSceneKind.DOC_FORMAL -> AppSceneKind.CODE_TERMINAL
        AppSceneKind.CODE_TERMINAL -> AppSceneKind.GENERAL
        AppSceneKind.GENERAL -> null // back to Auto
    }
}
