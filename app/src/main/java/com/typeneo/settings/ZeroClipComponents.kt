package com.typeneo.settings

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.text.InputType
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import androidx.appcompat.widget.SwitchCompat
import kotlin.math.ceil

/**
 * Color tokens aligned with TypeNeo light/dark settings theme (no Material dependency required).
 */
data class ZeroClipTheme(
    val isDark: Boolean,
    val bg: Int,
    val surface: Int,
    val border: Int,
    val text: Int,
    val subText: Int,
    val accent: Int,
    val accentSoft: Int,
    val success: Int,
    val successSoft: Int,
    val warning: Int,
    val warningSoft: Int,
    val danger: Int,
    val dangerSoft: Int,
    val mutedBg: Int,
    val bgColors: IntArray = intArrayOf(bg),
    val headerBg: Int = surface,
    val primaryBtnBg: Int = accent,
    val primaryBtnText: Int = Color.WHITE,
    val useObsidianHairline: Boolean = false,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is ZeroClipTheme) return false
        return isDark == other.isDark &&
            bg == other.bg &&
            surface == other.surface &&
            border == other.border &&
            text == other.text &&
            subText == other.subText &&
            accent == other.accent &&
            accentSoft == other.accentSoft &&
            success == other.success &&
            successSoft == other.successSoft &&
            warning == other.warning &&
            warningSoft == other.warningSoft &&
            danger == other.danger &&
            dangerSoft == other.dangerSoft &&
            mutedBg == other.mutedBg &&
            bgColors.contentEquals(other.bgColors) &&
            headerBg == other.headerBg &&
            primaryBtnBg == other.primaryBtnBg &&
            primaryBtnText == other.primaryBtnText &&
            useObsidianHairline == other.useObsidianHairline
    }

    override fun hashCode(): Int {
        var result = isDark.hashCode()
        result = 31 * result + bg
        result = 31 * result + surface
        result = 31 * result + border
        result = 31 * result + text
        result = 31 * result + subText
        result = 31 * result + accent
        result = 31 * result + accentSoft
        result = 31 * result + success
        result = 31 * result + successSoft
        result = 31 * result + warning
        result = 31 * result + warningSoft
        result = 31 * result + danger
        result = 31 * result + dangerSoft
        result = 31 * result + mutedBg
        result = 31 * result + bgColors.contentHashCode()
        result = 31 * result + headerBg
        result = 31 * result + primaryBtnBg
        result = 31 * result + primaryBtnText
        result = 31 * result + useObsidianHairline.hashCode()
        return result
    }

    companion object {
        fun of(isDark: Boolean): ZeroClipTheme = if (isDark) {
            ZeroClipTheme(
                isDark = true,
                bg = 0xFF07080C.toInt(),
                headerBg = 0xFF0C0E14.toInt(),
                surface = 0xFF11141C.toInt(),
                border = 0xFF232838.toInt(),
                text = 0xFFF4F6FA.toInt(),
                subText = 0xFF8E98AB.toInt(),
                accent = 0xFF8E9CFF.toInt(),
                accentSoft = 0xFF1C2036.toInt(),
                success = 0xFF34D399.toInt(),
                successSoft = 0xFF102822.toInt(),
                warning = 0xFFFBBF24.toInt(),
                warningSoft = 0xFF2C2210.toInt(),
                danger = 0xFFF87171.toInt(),
                dangerSoft = 0xFF2E1419.toInt(),
                mutedBg = 0xFF191E2A.toInt(),
                primaryBtnBg = 0xFFF4F6FA.toInt(),
                primaryBtnText = 0xFF090B10.toInt(),
                useObsidianHairline = true,
            )
        } else {
            ZeroClipTheme(
                isDark = false,
                bg = 0xFFF5F6F8.toInt(),
                surface = 0xFFFFFFFF.toInt(),
                border = 0xFFE5E7EB.toInt(),
                text = 0xFF181B20.toInt(),
                subText = 0xFF5B6472.toInt(),
                accent = 0xFF2563EB.toInt(),
                accentSoft = 0xFFEBF2FF.toInt(),
                success = 0xFF059669.toInt(),
                successSoft = 0xFFECFDF5.toInt(),
                warning = 0xFFB45309.toInt(),
                warningSoft = 0xFFFFFBEB.toInt(),
                danger = 0xFFDC2626.toInt(),
                dangerSoft = 0xFFFEF2F2.toInt(),
                mutedBg = 0xFFEEF0F4.toInt(),
            )
        }

        fun ofSkin(
            skin: KeyboardSkinSpec,
            customBgEnabled: Boolean = false,
            effectiveIsDark: Boolean = skin.isDark,
        ): ZeroClipTheme {
            if (customBgEnabled) return of(effectiveIsDark)
            return when (skin.id) {
                KeyboardSkinCatalog.ID_CLOUD_MIST -> ZeroClipTheme(
                    isDark = false,
                    bg = 0xFFF3F5F9.toInt(),
                    bgColors = intArrayOf(0xFFF3F5F9.toInt()),
                    headerBg = 0xFFFFFFFF.toInt(),
                    surface = 0xFFFFFFFF.toInt(),
                    border = 0xFFE2E7EE.toInt(),
                    text = 0xFF181B20.toInt(),
                    subText = 0xFF5B6472.toInt(),
                    accent = 0xFF2B7BF4.toInt(),
                    accentSoft = 0xFFEBF2FF.toInt(),
                    success = 0xFF059669.toInt(),
                    successSoft = 0xFFECFDF5.toInt(),
                    warning = 0xFFB45309.toInt(),
                    warningSoft = 0xFFFFFBEB.toInt(),
                    danger = 0xFFDC2626.toInt(),
                    dangerSoft = 0xFFFEF2F2.toInt(),
                    mutedBg = 0xFFEEF1F5.toInt(),
                )
                KeyboardSkinCatalog.ID_OBSIDIAN_NIGHT -> ZeroClipTheme(
                    isDark = true,
                    bg = 0xFF07080C.toInt(),
                    bgColors = intArrayOf(0xFF07080C.toInt()),
                    headerBg = 0xFF0C0E14.toInt(),
                    surface = 0xFF11141C.toInt(),
                    border = 0xFF232838.toInt(),
                    text = 0xFFF4F6FA.toInt(),
                    subText = 0xFF8E98AB.toInt(),
                    accent = 0xFF8E9CFF.toInt(),
                    accentSoft = 0xFF1C2036.toInt(),
                    success = 0xFF34D399.toInt(),
                    successSoft = 0xFF102822.toInt(),
                    warning = 0xFFFBBF24.toInt(),
                    warningSoft = 0xFF2C2210.toInt(),
                    danger = 0xFFF87171.toInt(),
                    dangerSoft = 0xFF2E1419.toInt(),
                    mutedBg = 0xFF191E2A.toInt(),
                    primaryBtnBg = 0xFFF4F6FA.toInt(),
                    primaryBtnText = 0xFF090B10.toInt(),
                    useObsidianHairline = true,
                )
                KeyboardSkinCatalog.ID_MIDNIGHT_AURORA -> ZeroClipTheme(
                    isDark = true,
                    bg = 0xFF141B35.toInt(),
                    bgColors = intArrayOf(0xFF10162B.toInt(), 0xFF192447.toInt(), 0xFF291D45.toInt()),
                    headerBg = 0xFF171F3F.toInt(),
                    surface = 0xFF1E274A.toInt(),
                    border = 0xFF44518E.toInt(),
                    text = 0xFFF4F7FF.toInt(),
                    subText = 0xFF9AA7D4.toInt(),
                    accent = 0xFF7589FF.toInt(),
                    accentSoft = 0xFF273262.toInt(),
                    success = 0xFF34D399.toInt(),
                    successSoft = 0xFF132D34.toInt(),
                    warning = 0xFFFBBF24.toInt(),
                    warningSoft = 0xFF332920.toInt(),
                    danger = 0xFFFDA4AF.toInt(),
                    dangerSoft = 0xFF3A1D36.toInt(),
                    mutedBg = 0xFF26305A.toInt(),
                )
                KeyboardSkinCatalog.ID_BLUE_WHALE -> ZeroClipTheme(
                    isDark = false,
                    bg = 0xFFFAF0E4.toInt(),
                    bgColors = intArrayOf(0xFFFDF8F1.toInt(), 0xFFFAEEE0.toInt(), 0xFFF4E0CA.toInt()),
                    headerBg = 0xFFFCF4EA.toInt(),
                    surface = 0xFFFFFDFA.toInt(),
                    border = 0xFFE7CEB5.toInt(),
                    text = 0xFF402A1C.toInt(),
                    subText = 0xFF8C6549.toInt(),
                    accent = 0xFFDE8444.toInt(),
                    accentSoft = 0xFFFBEBD9.toInt(),
                    success = 0xFF15803D.toInt(),
                    successSoft = 0xFFECFDF3.toInt(),
                    warning = 0xFFB45309.toInt(),
                    warningSoft = 0xFFFFF7E6.toInt(),
                    danger = 0xFFC6423A.toInt(),
                    dangerSoft = 0xFFFEF0EC.toInt(),
                    mutedBg = 0xFFF5E6D4.toInt(),
                )
                KeyboardSkinCatalog.ID_GEMINI_VIOLET -> ZeroClipTheme(
                    isDark = false,
                    bg = 0xFFF3ECFF.toInt(),
                    bgColors = intArrayOf(0xFFFAF6FF.toInt(), 0xFFF2EAFF.toInt(), 0xFFE6D9FC.toInt()),
                    headerBg = 0xFFF7F1FF.toInt(),
                    surface = 0xFFFFFDFF.toInt(),
                    border = 0xFFDCD0F8.toInt(),
                    text = 0xFF281E4A.toInt(),
                    subText = 0xFF7863A8.toInt(),
                    accent = 0xFF7D57EA.toInt(),
                    accentSoft = 0xFFEFE6FF.toInt(),
                    success = 0xFF059669.toInt(),
                    successSoft = 0xFFECFDF5.toInt(),
                    warning = 0xFFB45309.toInt(),
                    warningSoft = 0xFFFFFBEB.toInt(),
                    danger = 0xFFCC3E4A.toInt(),
                    dangerSoft = 0xFFFEF0F2.toInt(),
                    mutedBg = 0xFFEDE2FC.toInt(),
                )
                else -> of(skin.isDark)
            }
        }
    }
}

enum class ButtonStyle {
    PRIMARY,
    SECONDARY,
    DANGER,
}

enum class BadgeTone {
    OK,
    BLUE,
    WARN,
    DANGER,
    MUTED,
}

data class StatItem(
    val value: String,
    val label: String,
    val tone: BadgeTone = BadgeTone.MUTED,
)

/**
 * Single source of truth for zero-clipping layout metrics shared between Android View builders
 * and the JVM-runnable [LayoutSpecAudit].
 */
object ZeroClipDefaults {
    const val MIN_HEADER_HEIGHT_DP = 54
    const val MIN_ROW_HEIGHT_DP = 54
    const val MIN_CONTROL_HEIGHT_DP = 44
    const val MIN_CHIP_HEIGHT_DP = 32
    const val MIN_BOTTOM_SAFE_PADDING_DP = 36
    const val DEFAULT_BOTTOM_SAFE_PADDING_DP = 40

    const val MIN_LINE_HEIGHT_MULT = 1.45f
    const val MAX_LINE_HEIGHT_MULT = 1.50f
    const val TITLE_LINE_HEIGHT_MULT = 1.45f
    const val BODY_LINE_HEIGHT_MULT = 1.50f

    const val DEFAULT_AUDIT_FONT_SCALE = 1.3f

    const val PAGE_HORIZONTAL_PADDING_DP = 16
    const val PAGE_TOP_PADDING_DP = 12
    const val ROW_HORIZONTAL_PADDING_DP = 16
    const val ROW_VERTICAL_PADDING_DP = 14
    const val CARD_RADIUS_DP = 14
    const val MODERN_CARD_RADIUS_DP = 20
    const val INPUT_RADIUS_DP = 12
    const val BUTTON_RADIUS_DP = 14

    const val HEADER_TITLE_SP = 17.5f
    const val SECTION_TITLE_SP = 12.5f
    const val ROW_TITLE_SP = 14.5f
    const val ROW_SUB_SP = 12f
    const val LABEL_SP = 13.5f
    const val INPUT_SP = 14f
    const val BUTTON_SP = 14f
    const val CHIP_SP = 12f
    const val BADGE_SP = 11.5f
    const val STAT_VALUE_SP = 16f
    const val STAT_LABEL_SP = 11.5f
}

// ==================== JVM-Runnable 1.3x Font Scale Layout Audit ====================

enum class LayoutElementKind {
    ROOT,
    HEADER,
    SCROLL_CONTAINER,
    CARD,
    ROW,
    TEXT_TITLE,
    TEXT_SUB,
    LABEL,
    BUTTON,
    INPUT,
    CHIP,
    BADGE,
    STAT_VALUE,
    STAT_LABEL,
    MODAL_ACTION,
}

enum class HeightMode {
    WRAP_CONTENT,
    MATCH_PARENT,
    FIXED_DP,
}

data class LayoutSpecNode(
    val id: String,
    val kind: LayoutElementKind,
    val heightMode: HeightMode,
    val fixedHeightDp: Int? = null,
    val minHeightDp: Int? = null,
    val paddingTopDp: Int = 0,
    val paddingBottomDp: Int = 0,
    val fontSizeSp: Float = 0f,
    val lineHeightMultiplier: Float = 0f,
    val singleLine: Boolean = false,
    val maxLines: Int? = null,
    val hasEllipsizeClip: Boolean = false,
    val wrapsVertically: Boolean = true,
    val independentScroll: Boolean = false,
    val sampleLineCount: Int = 1,
    val children: List<LayoutSpecNode> = emptyList(),
)

data class AuditViolation(
    val nodeId: String,
    val kind: LayoutElementKind,
    val rule: String,
    val detail: String,
)

data class AuditReport(
    val viewName: String,
    val fontScale: Float,
    val checkedNodes: Int,
    val violations: List<AuditViolation>,
) {
    val passed: Boolean get() = violations.isEmpty()
}

/**
 * Verifies programmatically built settings view trees guarantee zero text clipping under large
 * accessibility font scales (default 1.3x).
 */
object LayoutSpecAudit {

    fun estimateRequiredHeightDp(
        fontSizeSp: Float,
        lineHeightMultiplier: Float,
        lines: Int,
        paddingTopDp: Int,
        paddingBottomDp: Int,
        fontScale: Float,
    ): Float {
        val safeLines = lines.coerceAtLeast(1)
        val effMult = if (lineHeightMultiplier > 0f) lineHeightMultiplier else 1.2f
        return (fontSizeSp * fontScale * effMult * safeLines) + paddingTopDp + paddingBottomDp
    }

    fun audit(
        viewName: String,
        root: LayoutSpecNode,
        fontScale: Float = ZeroClipDefaults.DEFAULT_AUDIT_FONT_SCALE,
    ): AuditReport {
        val violations = mutableListOf<AuditViolation>()
        var count = 0

        fun visit(node: LayoutSpecNode) {
            count++

            val isTextBearing = node.kind in TEXT_BEARING_KINDS
            val isRowOrHeader = node.kind == LayoutElementKind.ROW || node.kind == LayoutElementKind.HEADER
            val isControl = node.kind == LayoutElementKind.BUTTON ||
                node.kind == LayoutElementKind.INPUT ||
                node.kind == LayoutElementKind.MODAL_ACTION

            // Rule 1: Zero fixed height on text-bearing or expandable containers.
            if ((isTextBearing || isRowOrHeader || isControl || node.kind == LayoutElementKind.CARD) &&
                node.heightMode == HeightMode.FIXED_DP
            ) {
                val required = estimateRequiredHeightDp(
                    fontSizeSp = if (node.fontSizeSp > 0f) node.fontSizeSp else ZeroClipDefaults.ROW_TITLE_SP,
                    lineHeightMultiplier = if (node.lineHeightMultiplier > 0f) node.lineHeightMultiplier else ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
                    lines = node.sampleLineCount,
                    paddingTopDp = node.paddingTopDp,
                    paddingBottomDp = node.paddingBottomDp,
                    fontScale = fontScale,
                )
                val fixed = node.fixedHeightDp ?: 0
                violations.add(
                    AuditViolation(
                        nodeId = node.id,
                        kind = node.kind,
                        rule = "NO_FIXED_HEIGHT",
                        detail = "Fixed height ${fixed}dp is forbidden (requires >= ${ceil(required).toInt()}dp at ${fontScale}x font scale)",
                    ),
                )
            }

            // Rule 2: Explicit overflow check even if a fixedHeightDp is mistakenly attached.
            if (node.fixedHeightDp != null && node.fontSizeSp > 0f) {
                val required = estimateRequiredHeightDp(
                    fontSizeSp = node.fontSizeSp,
                    lineHeightMultiplier = node.lineHeightMultiplier,
                    lines = node.sampleLineCount,
                    paddingTopDp = node.paddingTopDp,
                    paddingBottomDp = node.paddingBottomDp,
                    fontScale = fontScale,
                )
                if (node.fixedHeightDp < required) {
                    violations.add(
                        AuditViolation(
                            nodeId = node.id,
                            kind = node.kind,
                            rule = "TEXT_CLIP_AT_FONT_SCALE",
                            detail = "Height ${node.fixedHeightDp}dp < required ${ceil(required).toInt()}dp at ${fontScale}x (${node.sampleLineCount} lines)",
                        ),
                    )
                }
            }

            // Rule 3: Independent vertical ScrollView with bottom safe padding >= 36dp.
            if (node.kind == LayoutElementKind.SCROLL_CONTAINER) {
                if (!node.independentScroll) {
                    violations.add(
                        AuditViolation(
                            nodeId = node.id,
                            kind = node.kind,
                            rule = "INDEPENDENT_SCROLL_REQUIRED",
                            detail = "Scroll container must allow independent vertical scrolling",
                        ),
                    )
                }
                if (node.paddingBottomDp < ZeroClipDefaults.MIN_BOTTOM_SAFE_PADDING_DP) {
                    violations.add(
                        AuditViolation(
                            nodeId = node.id,
                            kind = node.kind,
                            rule = "BOTTOM_SAFE_PADDING",
                            detail = "paddingBottomDp=${node.paddingBottomDp} < ${ZeroClipDefaults.MIN_BOTTOM_SAFE_PADDING_DP}dp",
                        ),
                    )
                }
            }

            // Rule 4: Rows and headers use WRAP_CONTENT with minHeight >= 54dp.
            if (isRowOrHeader) {
                if (node.heightMode != HeightMode.WRAP_CONTENT) {
                    violations.add(
                        AuditViolation(
                            nodeId = node.id,
                            kind = node.kind,
                            rule = "WRAP_CONTENT_REQUIRED",
                            detail = "${node.kind} must use WRAP_CONTENT, got ${node.heightMode}",
                        ),
                    )
                }
                val minH = node.minHeightDp ?: 0
                if (minH < ZeroClipDefaults.MIN_ROW_HEIGHT_DP) {
                    violations.add(
                        AuditViolation(
                            nodeId = node.id,
                            kind = node.kind,
                            rule = "MIN_ROW_HEIGHT_54DP",
                            detail = "minHeightDp=$minH < ${ZeroClipDefaults.MIN_ROW_HEIGHT_DP}dp",
                        ),
                    )
                }
            }

            // Rule 5: Buttons, inputs, and modal actions use WRAP_CONTENT with minHeight >= 44dp.
            if (isControl) {
                if (node.heightMode != HeightMode.WRAP_CONTENT) {
                    violations.add(
                        AuditViolation(
                            nodeId = node.id,
                            kind = node.kind,
                            rule = "CONTROL_WRAP_CONTENT",
                            detail = "${node.kind} must use WRAP_CONTENT, got ${node.heightMode}",
                        ),
                    )
                }
                val minH = node.minHeightDp ?: 0
                if (minH < ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP) {
                    violations.add(
                        AuditViolation(
                            nodeId = node.id,
                            kind = node.kind,
                            rule = "MIN_CONTROL_HEIGHT_44DP",
                            detail = "minHeightDp=$minH < ${ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP}dp",
                        ),
                    )
                }
            }

            // Rule 6: Text nodes wrap multi-line without ellipsize clipping and line height in 1.45..1.50.
            if (isTextBearing) {
                if (node.singleLine || node.maxLines == 1 || node.hasEllipsizeClip || !node.wrapsVertically) {
                    violations.add(
                        AuditViolation(
                            nodeId = node.id,
                            kind = node.kind,
                            rule = "MULTI_LINE_WRAP_REQUIRED",
                            detail = "Text node must wrap multi-line with no singleLine/ellipsize clipping",
                        ),
                    )
                }
                if (node.lineHeightMultiplier < ZeroClipDefaults.MIN_LINE_HEIGHT_MULT ||
                    node.lineHeightMultiplier > ZeroClipDefaults.MAX_LINE_HEIGHT_MULT
                ) {
                    violations.add(
                        AuditViolation(
                            nodeId = node.id,
                            kind = node.kind,
                            rule = "LINE_HEIGHT_MULT_RANGE",
                            detail = "lineHeightMultiplier=${node.lineHeightMultiplier} outside [${ZeroClipDefaults.MIN_LINE_HEIGHT_MULT}, ${ZeroClipDefaults.MAX_LINE_HEIGHT_MULT}]",
                        ),
                    )
                }
            }

            node.children.forEach(::visit)
        }

        visit(root)
        return AuditReport(
            viewName = viewName,
            fontScale = fontScale,
            checkedNodes = count,
            violations = violations,
        )
    }

    /** Canonical spec builder mirroring [ZeroClipComponents] for all 4 settings views. */
    fun buildCanonicalViewSpecs(): List<Pair<String, LayoutSpecNode>> = listOf(
        "View1_Overview" to buildCanonicalPageSpec(
            id = "v1",
            sections = listOf(
                cardSpec(
                    "v1_core_services_card",
                    listOf(
                        rowSpec("v1_byok_entry", subLines = 2),
                        rowSpec("v1_dict_entry", subLines = 2),
                        rowSpec("v1_email_redact", subLines = 2),
                    ),
                ),
                cardSpec(
                    "v1_appearance_card",
                    listOf(
                        rowSpec("v1_dark_mode", subLines = 2),
                        rowSpec("v1_height_tier", subLines = 2, hasControl = true),
                        rowSpec("v1_opacity", subLines = 2, hasControl = true),
                        rowSpec("v1_hand_mode", subLines = 2, hasControl = true),
                        rowSpec("v1_key_font_scale", subLines = 2, hasControl = true),
                        rowSpec("v1_sound", subLines = 2),
                        rowSpec("v1_vibrate", subLines = 2),
                        rowSpec("v1_float_capsule", subLines = 2),
                    ),
                ),
                cardSpec(
                    "v1_core_card",
                    listOf(
                        rowSpec("v1_layout_mode", subLines = 2, hasControl = true),
                        rowSpec("v1_syl_rail", subLines = 2, hasControl = true),
                        rowSpec("v1_suffix_suggest", subLines = 2),
                        rowSpec("v1_auto_caps", subLines = 2),
                        rowSpec("v1_touch_calib", subLines = 2),
                        rowSpec("v1_en_whitelist", subLines = 2),
                        rowSpec("v1_neural_rerank", subLines = 2),
                    ),
                ),
                cardSpec(
                    "v1_worker_card",
                    listOf(
                        rowSpec("v1_worker_toggle", subLines = 2),
                        rowSpec("v1_pack_asr", subLines = 2, hasControl = true),
                        rowSpec("v1_pack_slm", subLines = 2, hasControl = true),
                        rowSpec("v1_worker_reclaim", subLines = 2, hasControl = true),
                    ),
                ),
                cardSpec(
                    "v1_diag_card",
                    listOf(
                        statSpec("v1_stat_corpus"),
                        statSpec("v1_stat_tngm"),
                        statSpec("v1_stat_rerank"),
                        subTextSpec("v1_latency_summary", sampleLines = 3),
                        subTextSpec("v1_memory_summary", sampleLines = 2),
                    ),
                ),
            ),
        ),
        "View2_ByokGateway" to buildCanonicalPageSpec(
            id = "v2",
            sections = listOf(
                cardSpec(
                    "v2_routes_card",
                    listOf(
                        rowSpec("v2_scene_think", subLines = 3, hasControl = true),
                        rowSpec("v2_scene_voice", subLines = 3, hasControl = true),
                        rowSpec("v2_scene_asr", subLines = 4, hasControl = true),
                        rowSpec("v2_auto_fallback", subLines = 2),
                    ),
                ),
                buttonSpec("v2_probe_all_btn"),
                buttonSpec("v2_add_custom_btn"),
                cardSpec(
                    "v2_providers_card",
                    listOf(
                        rowSpec("v2_provider_preset", subLines = 2),
                        rowSpec("v2_provider_custom", subLines = 2),
                    ),
                ),
            ),
        ),
        "View3_ProviderEditor" to buildCanonicalPageSpec(
            id = "v3",
            sections = listOf(
                cardSpec(
                    "v3_editor_card",
                    listOf(
                        labelSpec("v3_name_lbl"),
                        inputSpec("v3_name_input"),
                        labelSpec("v3_key_lbl"),
                        inputSpec("v3_key_input"),
                        buttonSpec("v3_key_toggle"),
                        buttonSpec("v3_key_clear"),
                        labelSpec("v3_chat_model_lbl"),
                        inputSpec("v3_chat_model_input"),
                        labelSpec("v3_asr_model_lbl"),
                        inputSpec("v3_asr_model_input"),
                        labelSpec("v3_base_url_lbl"),
                        inputSpec("v3_base_url_input"),
                        subTextSpec("v3_reauth_hint", sampleLines = 3),
                        labelSpec("v3_scene_bind_lbl"),
                        chipSpec("v3_bind_think"),
                        chipSpec("v3_bind_voice"),
                        chipSpec("v3_bind_asr"),
                        subTextSpec("v3_probe_report", sampleLines = 6),
                    ),
                ),
                buttonSpec("v3_probe_btn"),
                buttonSpec("v3_save_btn"),
                buttonSpec("v3_delete_btn"),
                modalActionSpec("v3_reauth_confirm_btn"),
                modalActionSpec("v3_reauth_cancel_btn"),
            ),
        ),
        "View4_DictAndBackup" to buildCanonicalPageSpec(
            id = "v4",
            sections = listOf(
                cardSpec(
                    "v4_overview_card",
                    listOf(
                        statSpec("v4_stat_total"),
                        statSpec("v4_stat_shards"),
                        statSpec("v4_stat_hotword"),
                    ),
                ),
                cardSpec(
                    "v4_import_card",
                    listOf(
                        subTextSpec("v4_saf_filter_desc", sampleLines = 2),
                        buttonSpec("v4_saf_import_btn"),
                    ),
                ),
                cardSpec(
                    "v4_eco_card",
                    listOf(
                        rowSpec("v4_contacts_shard", subLines = 2, hasControl = true),
                        rowSpec("v4_apps_shard", subLines = 2, hasControl = true),
                    ),
                ),
                cardSpec(
                    "v4_shards_card",
                    listOf(
                        rowSpec("v4_core_shard", subLines = 2),
                        rowSpec("v4_imported_shard", subLines = 2, hasControl = true),
                    ),
                ),
                cardSpec(
                    "v4_learn_card",
                    listOf(
                        rowSpec("v4_learning_write_toggle", subLines = 2),
                        rowSpec("v4_personal_ranking_toggle", subLines = 2),
                        rowSpec("v4_hotword_offline_toggle", subLines = 2),
                        rowSpec("v4_hotword_cloud_toggle", subLines = 2),
                        buttonSpec("v4_tab_unigrams"),
                        buttonSpec("v4_tab_bigrams"),
                        buttonSpec("v4_tab_staging"),
                        inputSpec("v4_add_word_input"),
                        buttonSpec("v4_add_word_btn"),
                        buttonSpec("v4_prev_page_btn"),
                        buttonSpec("v4_next_page_btn"),
                        buttonSpec("v4_clear_staging_btn"),
                        buttonSpec("v4_reset_learn_btn"),
                    ),
                ),
                cardSpec(
                    "v4_backup_card",
                    listOf(
                        subTextSpec("v4_backup_desc", sampleLines = 3),
                        buttonSpec("v4_export_tnbak_btn"),
                        buttonSpec("v4_restore_tnbak_btn"),
                        modalActionSpec("v4_restore_confirm_btn"),
                    ),
                ),
            ),
        ),
    )

    fun auditAllSettingsViews(
        fontScale: Float = ZeroClipDefaults.DEFAULT_AUDIT_FONT_SCALE,
    ): List<AuditReport> = buildCanonicalViewSpecs().map { (name, spec) ->
        audit(viewName = name, root = spec, fontScale = fontScale)
    }

    private val TEXT_BEARING_KINDS = setOf(
        LayoutElementKind.TEXT_TITLE,
        LayoutElementKind.TEXT_SUB,
        LayoutElementKind.LABEL,
        LayoutElementKind.BUTTON,
        LayoutElementKind.INPUT,
        LayoutElementKind.CHIP,
        LayoutElementKind.BADGE,
        LayoutElementKind.STAT_VALUE,
        LayoutElementKind.STAT_LABEL,
        LayoutElementKind.MODAL_ACTION,
    )

    private fun buildCanonicalPageSpec(id: String, sections: List<LayoutSpecNode>): LayoutSpecNode =
        LayoutSpecNode(
            id = "${id}_root",
            kind = LayoutElementKind.ROOT,
            heightMode = HeightMode.MATCH_PARENT,
            children = listOf(
                LayoutSpecNode(
                    id = "${id}_header",
                    kind = LayoutElementKind.HEADER,
                    heightMode = HeightMode.WRAP_CONTENT,
                    minHeightDp = ZeroClipDefaults.MIN_HEADER_HEIGHT_DP,
                    paddingTopDp = 10,
                    paddingBottomDp = 10,
                    children = listOf(
                        LayoutSpecNode(
                            id = "${id}_header_title",
                            kind = LayoutElementKind.TEXT_TITLE,
                            heightMode = HeightMode.WRAP_CONTENT,
                            fontSizeSp = ZeroClipDefaults.HEADER_TITLE_SP,
                            lineHeightMultiplier = ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
                        ),
                    ),
                ),
                LayoutSpecNode(
                    id = "${id}_scroll",
                    kind = LayoutElementKind.SCROLL_CONTAINER,
                    heightMode = HeightMode.WRAP_CONTENT,
                    paddingTopDp = ZeroClipDefaults.PAGE_TOP_PADDING_DP,
                    paddingBottomDp = ZeroClipDefaults.DEFAULT_BOTTOM_SAFE_PADDING_DP,
                    independentScroll = true,
                    children = sections,
                ),
            ),
        )

    private fun cardSpec(id: String, children: List<LayoutSpecNode>): LayoutSpecNode =
        LayoutSpecNode(
            id = id,
            kind = LayoutElementKind.CARD,
            heightMode = HeightMode.WRAP_CONTENT,
            children = children,
        )

    private fun rowSpec(id: String, subLines: Int, hasControl: Boolean = false): LayoutSpecNode =
        LayoutSpecNode(
            id = id,
            kind = LayoutElementKind.ROW,
            heightMode = HeightMode.WRAP_CONTENT,
            minHeightDp = ZeroClipDefaults.MIN_ROW_HEIGHT_DP,
            paddingTopDp = ZeroClipDefaults.ROW_VERTICAL_PADDING_DP,
            paddingBottomDp = ZeroClipDefaults.ROW_VERTICAL_PADDING_DP,
            children = buildList {
                add(
                    LayoutSpecNode(
                        id = "${id}_title",
                        kind = LayoutElementKind.TEXT_TITLE,
                        heightMode = HeightMode.WRAP_CONTENT,
                        fontSizeSp = ZeroClipDefaults.ROW_TITLE_SP,
                        lineHeightMultiplier = ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
                        sampleLineCount = 2,
                    ),
                )
                add(subTextSpec("${id}_sub", sampleLines = subLines))
                if (hasControl) add(buttonSpec("${id}_action"))
            },
        )

    private fun subTextSpec(id: String, sampleLines: Int): LayoutSpecNode =
        LayoutSpecNode(
            id = id,
            kind = LayoutElementKind.TEXT_SUB,
            heightMode = HeightMode.WRAP_CONTENT,
            fontSizeSp = ZeroClipDefaults.ROW_SUB_SP,
            lineHeightMultiplier = ZeroClipDefaults.BODY_LINE_HEIGHT_MULT,
            sampleLineCount = sampleLines,
        )

    private fun labelSpec(id: String): LayoutSpecNode =
        LayoutSpecNode(
            id = id,
            kind = LayoutElementKind.LABEL,
            heightMode = HeightMode.WRAP_CONTENT,
            fontSizeSp = ZeroClipDefaults.LABEL_SP,
            lineHeightMultiplier = ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
        )

    private fun buttonSpec(id: String): LayoutSpecNode =
        LayoutSpecNode(
            id = id,
            kind = LayoutElementKind.BUTTON,
            heightMode = HeightMode.WRAP_CONTENT,
            minHeightDp = ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP,
            paddingTopDp = 10,
            paddingBottomDp = 10,
            fontSizeSp = ZeroClipDefaults.BUTTON_SP,
            lineHeightMultiplier = ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
        )

    private fun modalActionSpec(id: String): LayoutSpecNode =
        LayoutSpecNode(
            id = id,
            kind = LayoutElementKind.MODAL_ACTION,
            heightMode = HeightMode.WRAP_CONTENT,
            minHeightDp = ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP,
            paddingTopDp = 10,
            paddingBottomDp = 10,
            fontSizeSp = ZeroClipDefaults.BUTTON_SP,
            lineHeightMultiplier = ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
        )

    private fun inputSpec(id: String): LayoutSpecNode =
        LayoutSpecNode(
            id = id,
            kind = LayoutElementKind.INPUT,
            heightMode = HeightMode.WRAP_CONTENT,
            minHeightDp = ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP,
            paddingTopDp = 10,
            paddingBottomDp = 10,
            fontSizeSp = ZeroClipDefaults.INPUT_SP,
            lineHeightMultiplier = ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
        )

    private fun chipSpec(id: String): LayoutSpecNode =
        LayoutSpecNode(
            id = id,
            kind = LayoutElementKind.CHIP,
            heightMode = HeightMode.WRAP_CONTENT,
            minHeightDp = ZeroClipDefaults.MIN_CHIP_HEIGHT_DP,
            paddingTopDp = 6,
            paddingBottomDp = 6,
            fontSizeSp = ZeroClipDefaults.CHIP_SP,
            lineHeightMultiplier = ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
        )

    private fun statSpec(id: String): LayoutSpecNode =
        LayoutSpecNode(
            id = id,
            kind = LayoutElementKind.STAT_VALUE,
            heightMode = HeightMode.WRAP_CONTENT,
            fontSizeSp = ZeroClipDefaults.STAT_VALUE_SP,
            lineHeightMultiplier = ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
            children = listOf(
                LayoutSpecNode(
                    id = "${id}_lbl",
                    kind = LayoutElementKind.STAT_LABEL,
                    heightMode = HeightMode.WRAP_CONTENT,
                    fontSizeSp = ZeroClipDefaults.STAT_LABEL_SP,
                    lineHeightMultiplier = ZeroClipDefaults.BODY_LINE_HEIGHT_MULT,
                ),
            ),
        )
}

// ==================== Programmatic Zero-Clipping Android UI Kit ====================

/**
 * Lightweight wrapping flow container so chips and tags gracefully wrap onto multiple lines
 * even at 1.3x+ font scale without horizontal clipping or extra dependencies.
 */
class WrapChipGroup(
    context: Context,
    private val hGapPx: Int,
    private val vGapPx: Int,
) : ViewGroup(context) {

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val maxWidth = MeasureSpec.getSize(widthMeasureSpec) - paddingLeft - paddingRight
        val widthMode = MeasureSpec.getMode(widthMeasureSpec)
        val allowWrap = widthMode != MeasureSpec.UNSPECIFIED && maxWidth > 0

        var cursorX = 0
        var cursorY = 0
        var lineHeight = 0
        var maxLineWidth = 0

        for (i in 0 until childCount) {
            val child = getChildAt(i)
            if (child.visibility == View.GONE) continue
            val childWidthSpec = if (allowWrap) {
                MeasureSpec.makeMeasureSpec(maxWidth, MeasureSpec.AT_MOST)
            } else {
                MeasureSpec.makeMeasureSpec(0, MeasureSpec.UNSPECIFIED)
            }
            val childHeightSpec = MeasureSpec.makeMeasureSpec(0, MeasureSpec.UNSPECIFIED)
            child.measure(childWidthSpec, childHeightSpec)
            val cw = child.measuredWidth
            val ch = child.measuredHeight

            if (allowWrap && cursorX > 0 && cursorX + hGapPx + cw > maxWidth) {
                maxLineWidth = maxOf(maxLineWidth, cursorX)
                cursorX = cw
                cursorY += lineHeight + vGapPx
                lineHeight = ch
            } else {
                cursorX = if (cursorX == 0) cw else cursorX + hGapPx + cw
                lineHeight = maxOf(lineHeight, ch)
            }
        }
        maxLineWidth = maxOf(maxLineWidth, cursorX)

        val desiredWidth = maxLineWidth + paddingLeft + paddingRight
        val desiredHeight = cursorY + lineHeight + paddingTop + paddingBottom

        setMeasuredDimension(
            resolveSize(desiredWidth, widthMeasureSpec),
            resolveSize(desiredHeight, heightMeasureSpec),
        )
    }

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        val maxWidth = (r - l) - paddingLeft - paddingRight
        var cursorX = paddingLeft
        var cursorY = paddingTop
        var lineHeight = 0

        for (i in 0 until childCount) {
            val child = getChildAt(i)
            if (child.visibility == View.GONE) continue
            val cw = child.measuredWidth
            val ch = child.measuredHeight
            if (cursorX > paddingLeft && (cursorX - paddingLeft) + cw > maxWidth) {
                cursorX = paddingLeft
                cursorY += lineHeight + vGapPx
                lineHeight = 0
            }
            child.layout(cursorX, cursorY, cursorX + cw, cursorY + ch)
            cursorX += cw + hGapPx
            lineHeight = maxOf(lineHeight, ch)
        }
    }
}

object ZeroClipComponents {

    fun dp(context: Context, value: Int): Int =
        TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP,
            value.toFloat(),
            context.resources.displayMetrics,
        ).toInt()

    fun dpF(context: Context, value: Float): Float =
        TypedValue.applyDimension(
            TypedValue.COMPLEX_UNIT_DIP,
            value,
            context.resources.displayMetrics,
        )

    private fun roundedBg(fillColor: Int, radiusPx: Float, strokeColor: Int? = null, strokeWidthPx: Int = 0): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = radiusPx
            setColor(fillColor)
            if (strokeColor != null && strokeWidthPx > 0) {
                setStroke(strokeWidthPx, strokeColor)
            }
        }

    fun defaultRippleColor(theme: ZeroClipTheme, isPrimaryFilled: Boolean = false): Int = when {
        isPrimaryFilled -> {
            val r = (theme.primaryBtnBg ushr 16) and 0xFF
            val g = (theme.primaryBtnBg ushr 8) and 0xFF
            val b = theme.primaryBtnBg and 0xFF
            val luma = (299 * r + 587 * g + 114 * b) / 1000
            if (luma >= 180) 0x22000000 else 0x38FFFFFF
        }
        theme.isDark -> 0x29FFFFFF
        else -> 0x1F000000
    }

    fun pressableRoundedBg(
        fillColor: Int,
        radiusPx: Float,
        strokeColor: Int? = null,
        strokeWidthPx: Int = 0,
        rippleColor: Int = 0x24000000,
    ): Drawable {
        val base = roundedBg(fillColor, radiusPx, strokeColor, strokeWidthPx)
        val mask = roundedBg(Color.WHITE, radiusPx)
        return RippleDrawable(ColorStateList.valueOf(rippleColor), base, mask)
    }

    fun attachPressScale(
        view: View,
        pressedScale: Float = 0.98f,
        durationMs: Long = 60L,
    ) {
        view.setOnTouchListener { v, event ->
            if (!v.isEnabled) return@setOnTouchListener false
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    v.animate().cancel()
                    v.animate()
                        .scaleX(pressedScale)
                        .scaleY(pressedScale)
                        .setDuration(durationMs)
                        .start()
                }
                MotionEvent.ACTION_UP,
                MotionEvent.ACTION_CANCEL,
                -> {
                    v.animate().cancel()
                    v.animate()
                        .scaleX(1f)
                        .scaleY(1f)
                        .setDuration(durationMs)
                        .start()
                }
            }
            false
        }
    }

    fun applyMultiLineStyle(
        textView: TextView,
        fontSizeSp: Float,
        lineHeightMultiplier: Float,
        color: Int,
        bold: Boolean = false,
    ) {
        textView.setTextSize(TypedValue.COMPLEX_UNIT_SP, fontSizeSp)
        textView.setTextColor(color)
        textView.setTypeface(null, if (bold) Typeface.BOLD else Typeface.NORMAL)
        textView.setSingleLine(false)
        textView.ellipsize = null
        textView.maxLines = Int.MAX_VALUE
        textView.includeFontPadding = true
        val clampedMult = lineHeightMultiplier.coerceIn(
            ZeroClipDefaults.MIN_LINE_HEIGHT_MULT,
            ZeroClipDefaults.MAX_LINE_HEIGHT_MULT,
        )
        textView.setLineSpacing(0f, clampedMult)
    }

    private const val ROW_SUBTITLE_TAG = "typeneo_row_subtitle"

    fun softHairlineColor(theme: ZeroClipTheme): Int {
        if (theme.useObsidianHairline) return 0x22FFFFFF
        val alpha = if (theme.isDark) 0x24 else 0x18
        return (theme.border and 0x00FFFFFF) or (alpha shl 24)
    }

    fun softDividerColor(theme: ZeroClipTheme): Int {
        if (theme.useObsidianHairline) return 0x16FFFFFF
        val alpha = if (theme.isDark) 0x1E else 0x14
        return (theme.border and 0x00FFFFFF) or (alpha shl 24)
    }

    fun hairlineStrokePx(context: Context): Int =
        dpF(context, 0.5f).toInt().coerceAtLeast(1)

    fun updateRowSubtitle(row: View, newSubtitle: String): Boolean {
        val tv = row.findViewWithTag<TextView>(ROW_SUBTITLE_TAG) ?: return false
        tv.text = newSubtitle
        return true
    }

    fun applyPageRootBackground(root: View, theme: ZeroClipTheme) {
        if (theme.bgColors.size >= 2) {
            root.background = GradientDrawable(
                GradientDrawable.Orientation.TOP_BOTTOM,
                theme.bgColors.copyOf(),
            )
        } else {
            root.setBackgroundColor(theme.bg)
        }
    }

    fun createPageRoot(context: Context, theme: ZeroClipTheme): LinearLayout =
        LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            applyPageRootBackground(this, theme)
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
            clipChildren = true
            clipToPadding = true
        }

    data class HeaderViews(
        val container: LinearLayout,
        val backButton: View,
        val titleView: TextView,
        val rightView: TextView,
        val backIconDrawable: SettingsIconDrawable,
    )

    fun createHeader(
        context: Context,
        theme: ZeroClipTheme,
        title: String,
        rightText: String,
        showBack: Boolean,
        onBack: () -> Unit,
    ): HeaderViews {
        val container = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(theme.headerBg)
            elevation = 0f
            minimumHeight = dp(context, ZeroClipDefaults.MIN_HEADER_HEIGHT_DP)
            setPadding(dp(context, 8), dp(context, 8), dp(context, 16), dp(context, 8))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

        val d = context.resources.displayMetrics.density
        val backDrawable = SettingsIconDrawable(SettingsIconKind.CHEVRON_LEFT, theme.text, d, strokeWidthDp = 2.1f)
        val backBtn = android.widget.FrameLayout(context).apply {
            minimumWidth = dp(context, ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP)
            minimumHeight = dp(context, ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP)
            isClickable = true
            isFocusable = true
            contentDescription = "返回"
            background = pressableRoundedBg(
                fillColor = Color.TRANSPARENT,
                radiusPx = dpF(context, 999f),
                rippleColor = defaultRippleColor(theme),
            )
            addView(
                android.widget.ImageView(context).apply {
                    setImageDrawable(backDrawable)
                    scaleType = android.widget.ImageView.ScaleType.FIT_CENTER
                    layoutParams = android.widget.FrameLayout.LayoutParams(
                        dp(context, 22),
                        dp(context, 22),
                        Gravity.CENTER,
                    )
                },
            )
            visibility = if (showBack) View.VISIBLE else View.GONE
            attachPressScale(this, pressedScale = 0.92f)
            setOnClickListener { onBack() }
            layoutParams = LinearLayout.LayoutParams(
                dp(context, ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP),
                dp(context, ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP),
            ).apply { rightMargin = dp(context, 6) }
        }

        val titleView = TextView(context).apply {
            text = title
            applyMultiLineStyle(this, ZeroClipDefaults.HEADER_TITLE_SP, ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT, theme.text, bold = true)
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                rightMargin = dp(context, 8)
            }
        }

        val rightView = TextView(context).apply {
            text = rightText
            gravity = Gravity.END
            fontFeatureSettings = "tnum"
            applyMultiLineStyle(this, ZeroClipDefaults.ROW_SUB_SP, ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT, theme.subText, bold = false)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

        container.addView(backBtn)
        container.addView(titleView)
        container.addView(rightView)
        return HeaderViews(container, backBtn, titleView, rightView, backDrawable)
    }

    fun createScrollBody(context: Context, theme: ZeroClipTheme): Pair<ScrollView, LinearLayout> {
        val scroll = ScrollView(context).apply {
            setBackgroundColor(Color.TRANSPARENT)
            isFillViewport = false
            clipToPadding = false
            clipChildren = true
            isVerticalScrollBarEnabled = true
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                0,
                1f,
            )
        }
        val content = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            clipToPadding = false
            clipChildren = false
            setPadding(
                dp(context, ZeroClipDefaults.PAGE_HORIZONTAL_PADDING_DP),
                dp(context, ZeroClipDefaults.PAGE_TOP_PADDING_DP),
                dp(context, ZeroClipDefaults.PAGE_HORIZONTAL_PADDING_DP),
                dp(context, ZeroClipDefaults.DEFAULT_BOTTOM_SAFE_PADDING_DP),
            )
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        scroll.addView(content)
        return scroll to content
    }

    fun createSectionTitle(context: Context, theme: ZeroClipTheme, text: String): TextView =
        TextView(context).apply {
            this.text = text
            applyMultiLineStyle(
                this,
                ZeroClipDefaults.SECTION_TITLE_SP,
                ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
                theme.subText,
                bold = true,
            )
            setPadding(dp(context, 6), dp(context, 16), dp(context, 6), dp(context, 8))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

    fun createCard(context: Context, theme: ZeroClipTheme): LinearLayout =
        LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            clipChildren = false
            clipToPadding = false
            elevation = dpF(context, if (theme.isDark) 1.0f else 1.5f)
            background = roundedBg(
                fillColor = theme.surface,
                radiusPx = dpF(context, ZeroClipDefaults.MODERN_CARD_RADIUS_DP.toFloat()),
                strokeColor = softHairlineColor(theme),
                strokeWidthPx = hairlineStrokePx(context),
            )
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                bottomMargin = dp(context, 12)
            }
        }

    fun createFullDivider(context: Context, theme: ZeroClipTheme): View =
        View(context).apply {
            setBackgroundColor(softDividerColor(theme))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                hairlineStrokePx(context),
            )
        }

    fun createInsetDivider(
        context: Context,
        theme: ZeroClipTheme,
        startInsetDp: Int = 16,
        endInsetDp: Int = 16,
    ): View = View(context).apply {
        setBackgroundColor(softDividerColor(theme))
        layoutParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            hairlineStrokePx(context),
        ).apply {
            marginStart = dp(context, startInsetDp)
            marginEnd = dp(context, endInsetDp)
        }
    }

    fun createDivider(context: Context, theme: ZeroClipTheme): View =
        createInsetDivider(context, theme, startInsetDp = 16, endInsetDp = 16)

    fun createRow(
        context: Context,
        theme: ZeroClipTheme,
        title: String,
        subtitle: String? = null,
        trailing: View? = null,
        onClick: (() -> Unit)? = null,
        leadingIcon: SettingsIconKind? = null,
        leadingTint: Int? = null,
        leadingBg: Int? = null,
        trailingText: String? = null,
        showChevron: Boolean = false,
    ): LinearLayout {
        val row = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            minimumHeight = dp(context, ZeroClipDefaults.MIN_ROW_HEIGHT_DP)
            setPadding(
                dp(context, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                dp(context, ZeroClipDefaults.ROW_VERTICAL_PADDING_DP),
                dp(context, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                dp(context, ZeroClipDefaults.ROW_VERTICAL_PADDING_DP),
            )
            clipChildren = false
            clipToPadding = false
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            if (onClick != null) {
                isClickable = true
                isFocusable = true
                background = pressableRoundedBg(
                    fillColor = Color.TRANSPARENT,
                    radiusPx = dpF(context, ZeroClipDefaults.MODERN_CARD_RADIUS_DP.toFloat()),
                    rippleColor = defaultRippleColor(theme),
                )
                attachPressScale(this, pressedScale = 0.99f)
                setOnClickListener { onClick() }
            }
        }

        if (leadingIcon != null) {
            val badge = SettingsIconDrawable.createBadge(
                context = context,
                kind = leadingIcon,
                iconColor = leadingTint ?: theme.accent,
                bgColor = leadingBg ?: theme.accentSoft,
            ).apply {
                layoutParams = LinearLayout.LayoutParams(dp(context, 34), dp(context, 34)).apply {
                    marginEnd = dp(context, 12)
                }
            }
            row.addView(badge)
        }

        val hasRightSlot = trailing != null || !trailingText.isNullOrBlank() || showChevron
        val textCol = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                0,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                1f,
            ).apply {
                if (hasRightSlot) rightMargin = dp(context, 10)
            }
        }

        val titleView = TextView(context).apply {
            text = title
            applyMultiLineStyle(
                this,
                ZeroClipDefaults.ROW_TITLE_SP,
                ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
                theme.text,
                bold = false,
            )
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        textCol.addView(titleView)

        if (!subtitle.isNullOrEmpty()) {
            val subView = TextView(context).apply {
                tag = ROW_SUBTITLE_TAG
                text = subtitle
                applyMultiLineStyle(
                    this,
                    ZeroClipDefaults.ROW_SUB_SP,
                    ZeroClipDefaults.BODY_LINE_HEIGHT_MULT,
                    theme.subText,
                    bold = false,
                )
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { topMargin = dp(context, 2) }
            }
            textCol.addView(subView)
        }

        row.addView(textCol)
        if (trailing != null) {
            row.addView(trailing)
        } else if (!trailingText.isNullOrBlank() || showChevron) {
            val rightBox = LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                )
            }
            if (!trailingText.isNullOrBlank()) {
                rightBox.addView(
                    TextView(context).apply {
                        text = trailingText
                        fontFeatureSettings = "tnum"
                        gravity = Gravity.END
                        applyMultiLineStyle(
                            this,
                            ZeroClipDefaults.ROW_SUB_SP,
                            ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
                            theme.subText,
                            bold = false,
                        )
                        layoutParams = LinearLayout.LayoutParams(
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                            ViewGroup.LayoutParams.WRAP_CONTENT,
                        ).apply {
                            if (showChevron) marginEnd = dp(context, 4)
                        }
                    },
                )
            }
            if (showChevron) {
                val d = context.resources.displayMetrics.density
                rightBox.addView(
                    android.widget.ImageView(context).apply {
                        setImageDrawable(
                            SettingsIconDrawable(
                                SettingsIconKind.CHEVRON_RIGHT,
                                (theme.subText and 0x00FFFFFF) or (0xA8 shl 24),
                                d,
                                strokeWidthDp = 2.0f,
                            ),
                        )
                        scaleType = android.widget.ImageView.ScaleType.FIT_CENTER
                        layoutParams = LinearLayout.LayoutParams(dp(context, 15), dp(context, 15))
                    },
                )
            }
            row.addView(rightBox)
        }
        return row
    }

    fun createBentoCard(
        context: Context,
        theme: ZeroClipTheme,
        icon: SettingsIconKind,
        iconColor: Int,
        iconBg: Int,
        title: String,
        subtitle: String,
        badgeText: String? = null,
        badgeTone: BadgeTone = BadgeTone.BLUE,
        onClick: (() -> Unit)? = null,
    ): LinearLayout = LinearLayout(context).apply {
        orientation = LinearLayout.VERTICAL
        clipChildren = false
        clipToPadding = false
        minimumHeight = dp(context, ZeroClipDefaults.MIN_ROW_HEIGHT_DP)
        setPadding(dp(context, 14), dp(context, 14), dp(context, 14), dp(context, 14))
        elevation = dpF(context, if (theme.isDark) 1.0f else 1.5f)
        background = if (onClick != null) {
            pressableRoundedBg(
                fillColor = theme.surface,
                radiusPx = dpF(context, ZeroClipDefaults.MODERN_CARD_RADIUS_DP.toFloat()),
                strokeColor = softHairlineColor(theme),
                strokeWidthPx = hairlineStrokePx(context),
                rippleColor = defaultRippleColor(theme),
            )
        } else {
            roundedBg(
                fillColor = theme.surface,
                radiusPx = dpF(context, ZeroClipDefaults.MODERN_CARD_RADIUS_DP.toFloat()),
                strokeColor = softHairlineColor(theme),
                strokeWidthPx = hairlineStrokePx(context),
            )
        }
        if (onClick != null) {
            isClickable = true
            isFocusable = true
            attachPressScale(this, pressedScale = 0.98f)
            setOnClickListener { onClick() }
        }
        val topRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        topRow.addView(
            SettingsIconDrawable.createBadge(context, icon, iconColor, iconBg).apply {
                layoutParams = LinearLayout.LayoutParams(dp(context, 34), dp(context, 34))
            },
        )
        topRow.addView(
            View(context).apply {
                layoutParams = LinearLayout.LayoutParams(0, 1, 1f)
            },
        )
        if (!badgeText.isNullOrBlank()) {
            topRow.addView(createBadge(context, theme, badgeText, badgeTone))
        }
        addView(topRow)

        addView(
            TextView(context).apply {
                text = title
                fontFeatureSettings = "tnum"
                applyMultiLineStyle(
                    this,
                    15.5f,
                    ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
                    theme.text,
                    bold = true,
                )
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { topMargin = dp(context, 12) }
            },
        )
        addView(
            TextView(context).apply {
                text = subtitle
                applyMultiLineStyle(
                    this,
                    11.5f,
                    ZeroClipDefaults.BODY_LINE_HEIGHT_MULT,
                    theme.subText,
                    bold = false,
                )
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { topMargin = dp(context, 2) }
            },
        )
    }

    fun createBentoRow(context: Context, left: LinearLayout, right: LinearLayout): LinearLayout =
        LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            clipChildren = false
            clipToPadding = false
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(context, 12) }
            left.layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f).apply {
                marginEnd = dp(context, 6)
            }
            right.layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT, 1f).apply {
                marginStart = dp(context, 6)
            }
            addView(left)
            addView(right)
        }

    fun createVerticalBlock(context: Context): LinearLayout =
        LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            minimumHeight = dp(context, ZeroClipDefaults.MIN_ROW_HEIGHT_DP)
            setPadding(
                dp(context, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                dp(context, ZeroClipDefaults.ROW_VERTICAL_PADDING_DP),
                dp(context, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                dp(context, ZeroClipDefaults.ROW_VERTICAL_PADDING_DP),
            )
            clipChildren = false
            clipToPadding = false
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

    fun createStatGrid(context: Context, theme: ZeroClipTheme, items: List<StatItem>): LinearLayout {
        val grid = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(dp(context, 10), dp(context, 14), dp(context, 10), dp(context, 12))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        items.forEach { item ->
            val col = LinearLayout(context).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                setPadding(dp(context, 4), 0, dp(context, 4), 0)
                layoutParams = LinearLayout.LayoutParams(
                    0,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    1f,
                )
            }
            val valColor = when (item.tone) {
                BadgeTone.OK -> theme.success
                BadgeTone.BLUE -> theme.accent
                BadgeTone.WARN -> theme.warning
                BadgeTone.DANGER -> theme.danger
                BadgeTone.MUTED -> theme.text
            }
            val valueView = TextView(context).apply {
                text = item.value
                gravity = Gravity.CENTER
                fontFeatureSettings = "tnum"
                applyMultiLineStyle(
                    this,
                    ZeroClipDefaults.STAT_VALUE_SP,
                    ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
                    valColor,
                    bold = true,
                )
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                )
            }
            val labelView = TextView(context).apply {
                text = item.label
                gravity = Gravity.CENTER
                applyMultiLineStyle(
                    this,
                    ZeroClipDefaults.STAT_LABEL_SP,
                    ZeroClipDefaults.BODY_LINE_HEIGHT_MULT,
                    theme.subText,
                    bold = false,
                )
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { topMargin = dp(context, 3) }
            }
            col.addView(valueView)
            col.addView(labelView)
            grid.addView(col)
        }
        return grid
    }

    fun createBodyText(context: Context, theme: ZeroClipTheme, text: String, color: Int = theme.subText): TextView =
        TextView(context).apply {
            this.text = text
            applyMultiLineStyle(
                this,
                ZeroClipDefaults.ROW_SUB_SP,
                ZeroClipDefaults.BODY_LINE_HEIGHT_MULT,
                color,
                bold = false,
            )
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

    fun createLabel(context: Context, theme: ZeroClipTheme, text: String): TextView =
        TextView(context).apply {
            this.text = text
            applyMultiLineStyle(
                this,
                ZeroClipDefaults.LABEL_SP,
                ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
                theme.text,
                bold = true,
            )
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

    fun createSwitch(
        context: Context,
        checked: Boolean,
        enabled: Boolean = true,
        theme: ZeroClipTheme? = null,
        onChanged: (Boolean) -> Unit,
    ): JellySwitchView {
        val activeColor = theme?.accent ?: Color.parseColor("#2B7BF4")
        val inactiveColor = theme?.mutedBg ?: if (theme?.isDark == true) Color.parseColor("#303846") else Color.parseColor("#D8DEE8")
        return JellySwitchView(
            context = context,
            initialChecked = checked,
            activeColor = activeColor,
            inactiveColor = inactiveColor,
            thumbColor = Color.WHITE,
            compact = false,
            onCheckedChanged = onChanged,
        ).apply {
            isEnabled = enabled
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
    }

    fun createButton(
        context: Context,
        theme: ZeroClipTheme,
        text: String,
        style: ButtonStyle = ButtonStyle.SECONDARY,
        enabled: Boolean = true,
        onClick: () -> Unit,
    ): Button {
        val (bg, fg, stroke) = when (style) {
            ButtonStyle.PRIMARY -> Triple(theme.primaryBtnBg, theme.primaryBtnText, theme.primaryBtnBg)
            ButtonStyle.SECONDARY -> Triple(theme.surface, theme.text, if (theme.useObsidianHairline) 0x2AFFFFFF else theme.border)
            ButtonStyle.DANGER -> Triple(theme.dangerSoft, theme.danger, theme.danger)
        }
        return Button(context).apply {
            stateListAnimator = null
            elevation = 0f
            this.text = text
            isAllCaps = false
            isEnabled = enabled
            alpha = if (enabled) 1f else 0.55f
            minimumHeight = dp(context, ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP)
            setPadding(dp(context, 14), dp(context, 10), dp(context, 14), dp(context, 10))
            background = pressableRoundedBg(
                fillColor = bg,
                radiusPx = dpF(context, ZeroClipDefaults.BUTTON_RADIUS_DP.toFloat()),
                strokeColor = stroke,
                strokeWidthPx = dp(context, 1).coerceAtLeast(1),
                rippleColor = defaultRippleColor(theme, isPrimaryFilled = style == ButtonStyle.PRIMARY),
            )
            applyMultiLineStyle(
                this,
                ZeroClipDefaults.BUTTON_SP,
                ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
                fg,
                bold = true,
            )
            gravity = Gravity.CENTER
            attachPressScale(this)
            setOnClickListener { onClick() }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
    }

    fun createButtonRow(context: Context, buttons: List<Button>): LinearLayout =
        LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(context, 10) }
            buttons.forEachIndexed { idx, btn ->
                btn.layoutParams = LinearLayout.LayoutParams(
                    0,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    1f,
                ).apply {
                    if (idx > 0) leftMargin = dp(context, 10)
                }
                addView(btn)
            }
        }

    fun createInput(
        context: Context,
        theme: ZeroClipTheme,
        hint: String,
        initialValue: String = "",
        isPassword: Boolean = false,
        inputType: Int = InputType.TYPE_CLASS_TEXT,
    ): EditText = EditText(context).apply {
        this.hint = hint
        setText(initialValue)
        setHintTextColor(theme.subText)
        minimumHeight = dp(context, ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP)
        setPadding(dp(context, 12), dp(context, 10), dp(context, 12), dp(context, 10))
        background = roundedBg(
            fillColor = theme.bg,
            radiusPx = dpF(context, ZeroClipDefaults.INPUT_RADIUS_DP.toFloat()),
            strokeColor = softHairlineColor(theme),
            strokeWidthPx = dp(context, 1).coerceAtLeast(1),
        )
        setOnFocusChangeListener { v, hasFocus ->
            v.background = roundedBg(
                fillColor = theme.bg,
                radiusPx = dpF(context, ZeroClipDefaults.INPUT_RADIUS_DP.toFloat()),
                strokeColor = if (hasFocus) theme.accent else softHairlineColor(theme),
                strokeWidthPx = dp(context, if (hasFocus) 2 else 1).coerceAtLeast(1),
            )
        }
        applyMultiLineStyle(
            this,
            ZeroClipDefaults.INPUT_SP,
            ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
            theme.text,
            bold = false,
        )
        if (isPassword) {
            this.inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD
            setSingleLine(true)
            maxLines = 1
        } else {
            this.inputType = inputType or InputType.TYPE_TEXT_FLAG_MULTI_LINE
            setSingleLine(false)
            maxLines = 4
            ellipsize = null
        }
        layoutParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        )
    }

    fun createChipGroup(context: Context): WrapChipGroup =
        WrapChipGroup(context, hGapPx = dp(context, 6), vGapPx = dp(context, 6)).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(context, 8) }
        }

    fun createChip(
        context: Context,
        theme: ZeroClipTheme,
        text: String,
        active: Boolean,
        onClick: () -> Unit,
    ): TextView = TextView(context).apply {
        this.text = text
        gravity = Gravity.CENTER
        minimumHeight = dp(context, ZeroClipDefaults.MIN_CHIP_HEIGHT_DP)
        setPadding(dp(context, 11), dp(context, 6), dp(context, 11), dp(context, 6))
        background = pressableRoundedBg(
            fillColor = if (active) theme.accentSoft else theme.bg,
            radiusPx = dpF(context, 999f),
            strokeColor = if (active) theme.accent else theme.border,
            strokeWidthPx = dp(context, 1).coerceAtLeast(1),
            rippleColor = defaultRippleColor(theme),
        )
        applyMultiLineStyle(
            this,
            ZeroClipDefaults.CHIP_SP,
            ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
            if (active) theme.accent else theme.text,
            bold = active,
        )
        isClickable = true
        isFocusable = true
        attachPressScale(this)
        setOnClickListener { onClick() }
        layoutParams = ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        )
    }

    fun createSegmentedControl(
        context: Context,
        theme: ZeroClipTheme,
        options: List<Pair<String, String>>,
        selectedKey: String,
        onSelect: (String) -> Unit,
    ): SpringSegmentedControl {
        val thumbBg = if (theme.isDark) {
            Color.rgb(
                (Color.red(theme.surface) + 22).coerceAtMost(255),
                (Color.green(theme.surface) + 24).coerceAtMost(255),
                (Color.blue(theme.surface) + 32).coerceAtMost(255),
            )
        } else {
            theme.surface
        }
        return SpringSegmentedControl(
            context = context,
            options = options,
            initialSelectedKey = selectedKey,
            trackBgColor = theme.mutedBg,
            thumbBgColor = thumbBg,
            activeTextColor = theme.text,
            inactiveTextColor = theme.subText,
            thumbStrokeColor = softHairlineColor(theme),
            compact = false,
            onSelected = onSelect,
        ).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(context, 8) }
        }
    }

    fun createBadge(context: Context, theme: ZeroClipTheme, text: String, tone: BadgeTone): TextView {
        val (bg, fg) = when (tone) {
            BadgeTone.OK -> theme.successSoft to theme.success
            BadgeTone.BLUE -> theme.accentSoft to theme.accent
            BadgeTone.WARN -> theme.warningSoft to theme.warning
            BadgeTone.DANGER -> theme.dangerSoft to theme.danger
            BadgeTone.MUTED -> theme.mutedBg to theme.subText
        }
        return TextView(context).apply {
            this.text = text
            setPadding(dp(context, 10), dp(context, 4), dp(context, 10), dp(context, 4))
            background = roundedBg(bg, dpF(context, 999f))
            applyMultiLineStyle(
                this,
                ZeroClipDefaults.BADGE_SP,
                ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
                fg,
                bold = true,
            )
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
    }

    fun createInfoBox(context: Context, theme: ZeroClipTheme, text: String, tone: BadgeTone): TextView {
        val (bg, stroke, fg) = when (tone) {
            BadgeTone.OK -> Triple(theme.successSoft, theme.success, theme.text)
            BadgeTone.BLUE -> Triple(theme.accentSoft, theme.accent, theme.text)
            BadgeTone.WARN -> Triple(theme.warningSoft, theme.warning, theme.text)
            BadgeTone.DANGER -> Triple(theme.dangerSoft, theme.danger, theme.text)
            BadgeTone.MUTED -> Triple(theme.bg, theme.border, theme.subText)
        }
        return TextView(context).apply {
            this.text = text
            setPadding(dp(context, 12), dp(context, 10), dp(context, 12), dp(context, 10))
            background = roundedBg(
                fillColor = bg,
                radiusPx = dpF(context, ZeroClipDefaults.INPUT_RADIUS_DP.toFloat()),
                strokeColor = stroke,
                strokeWidthPx = dp(context, 1).coerceAtLeast(1),
            )
            applyMultiLineStyle(
                this,
                ZeroClipDefaults.ROW_SUB_SP,
                ZeroClipDefaults.BODY_LINE_HEIGHT_MULT,
                fg,
                bold = false,
            )
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(context, 10) }
        }
    }

    fun createTagPill(
        context: Context,
        theme: ZeroClipTheme,
        text: String,
        tone: BadgeTone,
        onRemove: (() -> Unit)? = null,
    ): LinearLayout {
        val (bg, fg) = when (tone) {
            BadgeTone.OK -> theme.successSoft to theme.success
            BadgeTone.BLUE -> theme.accentSoft to theme.accent
            BadgeTone.WARN -> theme.warningSoft to theme.warning
            BadgeTone.DANGER -> theme.dangerSoft to theme.danger
            BadgeTone.MUTED -> theme.mutedBg to theme.subText
        }
        return LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(context, 10), dp(context, 4), dp(context, 8), dp(context, 4))
            background = roundedBg(bg, dpF(context, 999f))
            addView(
                TextView(context).apply {
                    this.text = text
                    applyMultiLineStyle(this, ZeroClipDefaults.CHIP_SP, ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT, fg, bold = false)
                    layoutParams = LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                        ViewGroup.LayoutParams.WRAP_CONTENT,
                    )
                },
            )
            if (onRemove != null) {
                addView(
                    TextView(context).apply {
                        this.text = " ×"
                        minimumWidth = dp(context, 24)
                        minimumHeight = dp(context, 24)
                        gravity = Gravity.CENTER
                        applyMultiLineStyle(this, ZeroClipDefaults.LABEL_SP, ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT, fg, bold = true)
                        setOnClickListener { onRemove() }
                    },
                )
            }
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
    }

    fun createProgressBar(
        context: Context,
        progressPercent: Int,
        theme: ZeroClipTheme? = null,
    ): ProgressBar =
        ProgressBar(context, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = progressPercent.coerceIn(0, 100)
            if (theme != null) {
                progressTintList = ColorStateList.valueOf(theme.accent)
                progressBackgroundTintList = ColorStateList.valueOf(theme.border)
            }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(context, 6),
            ).apply { topMargin = dp(context, 8) }
        }

    fun createSpacer(context: Context, heightDp: Int): View =
        View(context).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(context, heightDp),
            )
        }

    fun createFormLabelRow(
        context: Context,
        theme: ZeroClipTheme,
        label: String,
        actionText: String? = null,
        onAction: (() -> Unit)? = null,
    ): LinearLayout = LinearLayout(context).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        layoutParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        ).apply { bottomMargin = dp(context, 7) }
        addView(
            TextView(context).apply {
                text = label
                applyMultiLineStyle(this, ZeroClipDefaults.LABEL_SP, ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT, theme.text, bold = true)
                layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f)
            },
        )
        if (!actionText.isNullOrBlank() && onAction != null) {
            addView(
                TextView(context).apply {
                    text = actionText
                    setPadding(dp(context, 8), dp(context, 4), dp(context, 4), dp(context, 4))
                    applyMultiLineStyle(this, ZeroClipDefaults.CHIP_SP, ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT, theme.accent, bold = true)
                    isClickable = true
                    isFocusable = true
                    setOnClickListener { onAction() }
                },
            )
        }
    }

    fun createSliderRow(
        context: Context,
        theme: ZeroClipTheme,
        title: String,
        initialPercent: Int,
        onProgressChanged: (Int) -> Unit,
        onStopTracking: (Int) -> Unit,
        minValue: Int = 0,
        maxValue: Int = 100,
        valueFormatter: (Int) -> String = { if (it == 0) "关闭" else "${it}%" },
        subtitle: String? = null,
        defaultValue: Int? = null,
    ): LinearLayout {
        val safeMax = maxValue.coerceAtLeast(minValue + 1)
        val clampedInitial = initialPercent.coerceIn(minValue, safeMax)
        val container = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            minimumHeight = dp(context, ZeroClipDefaults.MIN_ROW_HEIGHT_DP)
            setPadding(
                dp(context, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                dp(context, ZeroClipDefaults.ROW_VERTICAL_PADDING_DP),
                dp(context, ZeroClipDefaults.ROW_HORIZONTAL_PADDING_DP),
                dp(context, ZeroClipDefaults.ROW_VERTICAL_PADDING_DP),
            )
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

        val headerRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = dp(context, if (subtitle.isNullOrBlank()) 4 else 2) }
        }

        val titleView = TextView(context).apply {
            text = title
            applyMultiLineStyle(
                this,
                ZeroClipDefaults.ROW_TITLE_SP,
                ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
                theme.text,
                bold = false,
            )
            layoutParams = LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginEnd = dp(context, 12)
            }
        }

        val percentView = TextView(context).apply {
            text = valueFormatter(clampedInitial)
            gravity = Gravity.END
            fontFeatureSettings = "tnum"
            applyMultiLineStyle(
                this,
                ZeroClipDefaults.ROW_TITLE_SP,
                ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
                theme.accent,
                bold = true,
            )
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

        headerRow.addView(titleView)
        headerRow.addView(percentView)
        container.addView(headerRow)

        if (!subtitle.isNullOrBlank()) {
            val subView = TextView(context).apply {
                text = subtitle
                applyMultiLineStyle(
                    this,
                    ZeroClipDefaults.ROW_SUB_SP,
                    ZeroClipDefaults.BODY_LINE_HEIGHT_MULT,
                    theme.subText,
                    bold = false,
                )
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                ).apply { bottomMargin = dp(context, 4) }
            }
            container.addView(subView)
        }

        val slider = CapsuleSliderView(
            context = context,
            minValue = minValue,
            maxValue = safeMax,
            initialValue = clampedInitial,
            activeColor = theme.accent,
            trackColor = theme.mutedBg,
            thumbDotColor = Color.WHITE,
            defaultValue = defaultValue,
            compact = false,
            onValueChanged = { value ->
                percentView.text = valueFormatter(value)
                onProgressChanged(value)
            },
            onStopTracking = { value ->
                percentView.text = valueFormatter(value)
                onStopTracking(value)
            },
        ).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }
        container.addView(slider)
        return container
    }

    /** API 26-safe check ensuring no ellipsize or single-line clipping on multi-line TextViews. */
    fun hasNoEllipsizeClip(textView: TextView): Boolean =
        textView.ellipsize == null && textView.maxLines != 1 &&
            textView.ellipsize != TextUtils.TruncateAt.END
}
