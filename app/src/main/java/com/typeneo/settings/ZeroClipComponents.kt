package com.typeneo.settings

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.text.InputType
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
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
) {
    companion object {
        fun of(isDark: Boolean): ZeroClipTheme = if (isDark) {
            ZeroClipTheme(
                isDark = true,
                bg = Color.parseColor("#111317"),
                surface = Color.parseColor("#1A1E25"),
                border = Color.parseColor("#2A303B"),
                text = Color.parseColor("#F1F5F9"),
                subText = Color.parseColor("#9AA4B2"),
                accent = Color.parseColor("#60A5FA"),
                accentSoft = Color.parseColor("#1E2C42"),
                success = Color.parseColor("#34D399"),
                successSoft = Color.parseColor("#132A23"),
                warning = Color.parseColor("#FBBF24"),
                warningSoft = Color.parseColor("#332712"),
                danger = Color.parseColor("#F87171"),
                dangerSoft = Color.parseColor("#361B1D"),
                mutedBg = Color.parseColor("#252B35"),
            )
        } else {
            ZeroClipTheme(
                isDark = false,
                bg = Color.parseColor("#F5F6F8"),
                surface = Color.parseColor("#FFFFFF"),
                border = Color.parseColor("#E5E7EB"),
                text = Color.parseColor("#181B20"),
                subText = Color.parseColor("#5B6472"),
                accent = Color.parseColor("#2563EB"),
                accentSoft = Color.parseColor("#EBF2FF"),
                success = Color.parseColor("#059669"),
                successSoft = Color.parseColor("#ECFDF5"),
                warning = Color.parseColor("#B45309"),
                warningSoft = Color.parseColor("#FFFBEB"),
                danger = Color.parseColor("#DC2626"),
                dangerSoft = Color.parseColor("#FEF2F2"),
                mutedBg = Color.parseColor("#EEF0F4"),
            )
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

    const val PAGE_HORIZONTAL_PADDING_DP = 14
    const val PAGE_TOP_PADDING_DP = 14
    const val ROW_HORIZONTAL_PADDING_DP = 15
    const val ROW_VERTICAL_PADDING_DP = 13
    const val CARD_RADIUS_DP = 14
    const val INPUT_RADIUS_DP = 10
    const val BUTTON_RADIUS_DP = 11

    const val HEADER_TITLE_SP = 16f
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

    fun createPageRoot(context: Context, theme: ZeroClipTheme): LinearLayout =
        LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(theme.bg)
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT,
            )
            clipChildren = true
            clipToPadding = true
        }

    data class HeaderViews(
        val container: LinearLayout,
        val backButton: Button,
        val titleView: TextView,
        val rightView: TextView,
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
            setBackgroundColor(theme.surface)
            elevation = dp(context, 2).toFloat()
            minimumHeight = dp(context, ZeroClipDefaults.MIN_HEADER_HEIGHT_DP)
            setPadding(dp(context, 12), dp(context, 10), dp(context, 14), dp(context, 10))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

        val backBtn = Button(context).apply {
            stateListAnimator = null
            elevation = 0f
            text = "←"
            gravity = Gravity.CENTER
            isAllCaps = false
            includeFontPadding = false
            minWidth = dp(context, ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP)
            minHeight = dp(context, ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP)
            minimumWidth = dp(context, ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP)
            minimumHeight = dp(context, ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP)
            setPadding(0, 0, 0, 0)
            background = roundedBg(theme.bg, dpF(context, 10f))
            applyMultiLineStyle(this, ZeroClipDefaults.HEADER_TITLE_SP, ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT, theme.text, bold = true)
            visibility = if (showBack) View.VISIBLE else View.GONE
            setOnClickListener { onBack() }
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply { rightMargin = dp(context, 10) }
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
            applyMultiLineStyle(this, ZeroClipDefaults.ROW_SUB_SP, ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT, theme.subText, bold = false)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
        }

        container.addView(backBtn)
        container.addView(titleView)
        container.addView(rightView)
        return HeaderViews(container, backBtn, titleView, rightView)
    }

    fun createScrollBody(context: Context, theme: ZeroClipTheme): Pair<ScrollView, LinearLayout> {
        val scroll = ScrollView(context).apply {
            setBackgroundColor(theme.bg)
            isFillViewport = false
            clipToPadding = true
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
            clipToPadding = true
            clipChildren = true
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
            setPadding(dp(context, 4), dp(context, 16), dp(context, 4), dp(context, 8))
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
            background = roundedBg(
                fillColor = theme.surface,
                radiusPx = dpF(context, ZeroClipDefaults.CARD_RADIUS_DP.toFloat()),
                strokeColor = theme.border,
                strokeWidthPx = dp(context, 1).coerceAtLeast(1),
            )
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            ).apply {
                bottomMargin = dp(context, 12)
            }
        }

    fun createDivider(context: Context, theme: ZeroClipTheme): View =
        View(context).apply {
            setBackgroundColor(theme.border)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                dp(context, 1).coerceAtLeast(1),
            )
        }

    fun createRow(
        context: Context,
        theme: ZeroClipTheme,
        title: String,
        subtitle: String? = null,
        trailing: View? = null,
        onClick: (() -> Unit)? = null,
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
                setOnClickListener { onClick() }
            }
        }

        val textCol = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                0,
                ViewGroup.LayoutParams.WRAP_CONTENT,
                1f,
            ).apply {
                if (trailing != null) rightMargin = dp(context, 12)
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
                ).apply { topMargin = dp(context, 3) }
            }
            textCol.addView(subView)
        }

        row.addView(textCol)
        if (trailing != null) {
            row.addView(trailing)
        }
        return row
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
    ): SwitchCompat = SwitchCompat(context).apply {
        val checkedAccent = theme?.accent ?: Color.parseColor("#2B7BF4")
        val checkedTrack = Color.argb(
            0x78,
            Color.red(checkedAccent),
            Color.green(checkedAccent),
            Color.blue(checkedAccent),
        )
        val uncheckedThumb = if (theme?.isDark == true) Color.parseColor("#CBD5E1") else Color.parseColor("#FFFFFF")
        val uncheckedTrack = if (theme?.isDark == true) Color.parseColor("#3B4252") else Color.parseColor("#C5CBD4")
        val states = arrayOf(
            intArrayOf(android.R.attr.state_checked),
            intArrayOf(-android.R.attr.state_checked),
        )
        thumbTintList = ColorStateList(states, intArrayOf(checkedAccent, uncheckedThumb))
        trackTintList = ColorStateList(states, intArrayOf(checkedTrack, uncheckedTrack))
        isChecked = checked
        isEnabled = enabled
        minimumHeight = dp(context, ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP)
        minimumWidth = dp(context, 48)
        setOnCheckedChangeListener { _, isChecked ->
            onChanged(isChecked)
        }
        layoutParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        )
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
            ButtonStyle.PRIMARY -> Triple(theme.accent, Color.WHITE, theme.accent)
            ButtonStyle.SECONDARY -> Triple(theme.surface, theme.text, theme.border)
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
            background = roundedBg(
                fillColor = bg,
                radiusPx = dpF(context, ZeroClipDefaults.BUTTON_RADIUS_DP.toFloat()),
                strokeColor = stroke,
                strokeWidthPx = dp(context, 1).coerceAtLeast(1),
            )
            applyMultiLineStyle(
                this,
                ZeroClipDefaults.BUTTON_SP,
                ZeroClipDefaults.TITLE_LINE_HEIGHT_MULT,
                fg,
                bold = true,
            )
            gravity = Gravity.CENTER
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
            strokeColor = theme.border,
            strokeWidthPx = dp(context, 1).coerceAtLeast(1),
        )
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
        background = roundedBg(
            fillColor = if (active) theme.accentSoft else theme.bg,
            radiusPx = dpF(context, 999f),
            strokeColor = if (active) theme.accent else theme.border,
            strokeWidthPx = dp(context, 1).coerceAtLeast(1),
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
    ): WrapChipGroup {
        val group = createChipGroup(context)
        options.forEach { (key, label) ->
            group.addView(
                createChip(context, theme, label, active = key == selectedKey) {
                    onSelect(key)
                },
            )
        }
        return group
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

    fun createProgressBar(context: Context, progressPercent: Int): ProgressBar =
        ProgressBar(context, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 100
            progress = progressPercent.coerceIn(0, 100)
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
    ): LinearLayout {
        val clampedInitial = initialPercent.coerceIn(0, 100)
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
            ).apply { bottomMargin = dp(context, 6) }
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
            text = if (clampedInitial == 0) "关闭" else "${clampedInitial}%"
            gravity = Gravity.END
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

        val accentTint = ColorStateList.valueOf(theme.accent)
        val trackTint = ColorStateList.valueOf(theme.border)
        val seekBar = SeekBar(context).apply {
            max = 100
            progress = clampedInitial
            progressTintList = accentTint
            thumbTintList = accentTint
            progressBackgroundTintList = trackTint
            minimumHeight = dp(context, ZeroClipDefaults.MIN_CONTROL_HEIGHT_DP)
            setPadding(dp(context, 8), 0, dp(context, 8), 0)
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT,
            )
            setOnSeekBarChangeListener(
                object : SeekBar.OnSeekBarChangeListener {
                    override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                        val pct = progress.coerceIn(0, 100)
                        percentView.text = if (pct == 0) "关闭" else "${pct}%"
                        if (fromUser) {
                            onProgressChanged(pct)
                        }
                    }

                    override fun onStartTrackingTouch(seekBar: SeekBar?) = Unit

                    override fun onStopTrackingTouch(seekBar: SeekBar?) {
                        val pct = (seekBar?.progress ?: 0).coerceIn(0, 100)
                        onStopTracking(pct)
                    }
                },
            )
        }
        container.addView(seekBar)
        return container
    }

    /** API 26-safe check ensuring no ellipsize or single-line clipping on multi-line TextViews. */
    fun hasNoEllipsizeClip(textView: TextView): Boolean =
        textView.ellipsize == null && textView.maxLines != 1 &&
            textView.ellipsize != TextUtils.TruncateAt.END
}
