package com.typeneo.settings

import android.content.Context
import com.typeneo.ime.R
import kotlin.math.roundToInt

enum class SkinDecorKind {
    NONE,
    AURORA_GLOW,
    PLEATED_CREAM_LACE,
    NEBULA_STARS,
}

enum class FloatIconStyle {
    WAVE_LIGHT,
    WAVE_DARK,
    WAVE_AURORA,
    AVATAR_DEEPSEEK,
    AVATAR_GEMINI,
}

enum class CustomBgTextPolarity(val label: String) {
    AUTO("自动适配"),
    LIGHT("浅色文字"),
    DARK("深色文字"),
}

data class FloatIconSkinPalette(
    val style: FloatIconStyle,
    val bgColor: Int,
    val bgActiveColor: Int,
    val bgGradientEnd: Int = bgColor,
    val strokeColor: Int,
    val strokeRecordingColor: Int,
    val waveOrAccentColor: Int,
    val sparkleColor: Int = 0,
    val sparkleKind: Int = 0, // 0=none, 1=8-ray, 2=4-point
    val idleAvatarResName: String? = null,
    val recordingAvatarResName: String? = null,
)

data class MeetingCardSkinPalette(
    val isDark: Boolean,
    val cardBg: Int,
    val cardBorder: Int,
    val headerBg: Int,
    val titleColor: Int,
    val subColor: Int,
    val accentColor: Int,
    val pillBg: Int,
    val pillBorder: Int,
    val pillText: Int,
    val bubbleBg: Int,
    val bubbleBorder: Int,
    val levelTrack: Int,
    val levelFill: Int,
    val primaryBtnBg: Int,
    val primaryBtnText: Int,
    val primaryBtnBorder: Int,
    val secondaryBtnBg: Int,
    val secondaryBtnText: Int,
    val secondaryBtnBorder: Int,
    val dangerBtnBg: Int,
    val dangerBtnText: Int,
    val dangerBtnBorder: Int,
    val dividerColor: Int,
    val summaryBg: Int,
    val summaryBorder: Int,
    val summaryTitleColor: Int,
    val summaryTextColor: Int,
    val headerAvatarResName: String? = null,
    val headerAvatarRim: Int = 0,
    val watermarkResName: String? = null,
    val watermarkAlpha: Float = 0.18f,
    val usePrismaticDark: Boolean = false,
)

data class VoiceOverlaySkinPalette(
    val isDark: Boolean,
    val scrimColors: IntArray,
    val compactBarBg: Int,
    val releasePadBg: Int,
    val releasePadBorder: Int,
    val releasePadText: Int,
    val accentText: Int,
    val orbBg: Int,
    val orbBorder: Int,
    val orbMainText: Int,
    val orbSubText: Int,
    val orbActiveBg: Int,
    val orbActiveBgEnd: Int = orbActiveBg,
    val orbActiveBorder: Int,
    val orbActiveMainText: Int,
    val orbActiveSubText: Int,
    val cancelBg: Int,
    val cancelBorder: Int,
    val cancelActiveBg: Int,
    val cancelActiveBorder: Int,
    val cancelPadBg: Int,
    val cancelPadBorder: Int,
    val cancelPadText: Int,
    val usePrismaticDark: Boolean = false,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is VoiceOverlaySkinPalette) return false
        return isDark == other.isDark &&
            scrimColors.contentEquals(other.scrimColors) &&
            compactBarBg == other.compactBarBg &&
            releasePadBg == other.releasePadBg &&
            releasePadBorder == other.releasePadBorder &&
            releasePadText == other.releasePadText &&
            accentText == other.accentText &&
            orbBg == other.orbBg &&
            orbBorder == other.orbBorder &&
            orbMainText == other.orbMainText &&
            orbSubText == other.orbSubText &&
            orbActiveBg == other.orbActiveBg &&
            orbActiveBgEnd == other.orbActiveBgEnd &&
            orbActiveBorder == other.orbActiveBorder &&
            orbActiveMainText == other.orbActiveMainText &&
            orbActiveSubText == other.orbActiveSubText &&
            cancelBg == other.cancelBg &&
            cancelBorder == other.cancelBorder &&
            cancelActiveBg == other.cancelActiveBg &&
            cancelActiveBorder == other.cancelActiveBorder &&
            cancelPadBg == other.cancelPadBg &&
            cancelPadBorder == other.cancelPadBorder &&
            cancelPadText == other.cancelPadText &&
            usePrismaticDark == other.usePrismaticDark
    }

    override fun hashCode(): Int {
        var result = isDark.hashCode()
        result = 31 * result + scrimColors.contentHashCode()
        result = 31 * result + compactBarBg
        result = 31 * result + releasePadBg
        result = 31 * result + releasePadBorder
        result = 31 * result + releasePadText
        result = 31 * result + accentText
        result = 31 * result + orbBg
        result = 31 * result + orbBorder
        result = 31 * result + orbMainText
        result = 31 * result + orbSubText
        result = 31 * result + orbActiveBg
        result = 31 * result + orbActiveBgEnd
        result = 31 * result + orbActiveBorder
        result = 31 * result + orbActiveMainText
        result = 31 * result + orbActiveSubText
        result = 31 * result + cancelBg
        result = 31 * result + cancelBorder
        result = 31 * result + cancelActiveBg
        result = 31 * result + cancelActiveBorder
        result = 31 * result + cancelPadBg
        result = 31 * result + cancelPadBorder
        result = 31 * result + cancelPadText
        result = 31 * result + usePrismaticDark.hashCode()
        return result
    }
}

data class PanelSkinPalette(
    val isDark: Boolean,
    val bgColors: IntArray,
    val bgSolid: Int,
    val railBg: Int,
    val surface: Int,
    val fnSurface: Int,
    val border: Int,
    val text: Int,
    val sub: Int,
    val accent: Int,
    val accentSoft: Int,
    val onAccent: Int = 0xFFFFFFFF.toInt(),
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is PanelSkinPalette) return false
        return isDark == other.isDark &&
            bgColors.contentEquals(other.bgColors) &&
            bgSolid == other.bgSolid &&
            railBg == other.railBg &&
            surface == other.surface &&
            fnSurface == other.fnSurface &&
            border == other.border &&
            text == other.text &&
            sub == other.sub &&
            accent == other.accent &&
            accentSoft == other.accentSoft &&
            onAccent == other.onAccent
    }

    override fun hashCode(): Int {
        var result = isDark.hashCode()
        result = 31 * result + bgColors.contentHashCode()
        result = 31 * result + bgSolid
        result = 31 * result + railBg
        result = 31 * result + surface
        result = 31 * result + fnSurface
        result = 31 * result + border
        result = 31 * result + text
        result = 31 * result + sub
        result = 31 * result + accent
        result = 31 * result + accentSoft
        result = 31 * result + onAccent
        return result
    }
}

data class KeyboardSkinSpec(
    val id: String,
    val name: String,
    val subtitle: String,
    val isDark: Boolean,
    val bgColors: IntArray,
    val decorKind: SkinDecorKind = SkinDecorKind.NONE,
    val kbdCharResName: String? = null,
    val defaultKeyOpacity: Float = 1.0f,
    val topBarBg: Int,
    val topBarBorder: Int,
    val topBarAvatarResName: String? = null,
    val topBarAvatarRim: Int = 0,
    val railBg: Int,
    val keyNormal: Int,
    val keyPress: Int,
    val keyFn: Int,
    val keyFnPress: Int,
    val keyStroke: Int = 0,
    val keyFnStroke: Int = 0,
    val shadowColor: Int,
    val textColor: Int,
    val subColor: Int,
    val hintColor: Int,
    val accent: Int,
    val accentEnd: Int = accent,
    val accentPressed: Int,
    val accentSoft: Int,
    val enterSparkleKind: Int = 0, // 0=none, 1=8-ray, 2=4-point
    val spaceSparkleColor: Int = 0,
    val floatIcon: FloatIconSkinPalette,
    val meetingCard: MeetingCardSkinPalette,
    val voiceOverlay: VoiceOverlaySkinPalette,
    val panel: PanelSkinPalette,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is KeyboardSkinSpec) return false
        return id == other.id
    }

    override fun hashCode(): Int = id.hashCode()
}

data class KeyboardSkinState(
    val skinId: String,
    val customBgEnabled: Boolean,
    val customBgRevision: Long,
    val customBgAvgLuma: Int,
    val keyOpacity: Float,
    val bgVeilOpacity: Float,
    val customBgTextPolarity: CustomBgTextPolarity,
    val customFloatIconEnabled: Boolean,
    val customFloatIconRevision: Long,
) {
    val activeSkin: KeyboardSkinSpec
        get() = KeyboardSkinCatalog.byId(skinId)

    val effectiveIsDark: Boolean
        get() = KeyboardSkinCatalog.resolveEffectiveIsDark(
            skin = activeSkin,
            customBgEnabled = customBgEnabled,
            polarity = customBgTextPolarity,
            customBgAvgLuma = customBgAvgLuma,
        )
}

object KeyboardSkinCatalog {
    const val MIN_KEY_OPACITY = 0.15f
    const val MAX_KEY_OPACITY = 1.0f
    const val MIN_BG_VEIL_OPACITY = 0.0f
    const val MAX_BG_VEIL_OPACITY = 0.80f
    const val AUTO_DARK_LUMA_THRESHOLD = 140

    const val ID_CLOUD_MIST = "cloud_mist"
    const val ID_OBSIDIAN_NIGHT = "obsidian_night"
    const val ID_MIDNIGHT_AURORA = "midnight_aurora"
    const val ID_BLUE_WHALE = "blue_whale"
    const val ID_GEMINI_VIOLET = "gemini_violet"

    const val RES_DEEPSEEK_KBD_CHAR = "skin_deepseek_kbd_char"
    const val RES_DEEPSEEK_AVATAR_IDLE = "skin_deepseek_avatar_idle"
    const val RES_DEEPSEEK_AVATAR_REC = "skin_deepseek_avatar_rec"
    const val RES_DEEPSEEK_WATERMARK = "skin_deepseek_watermark"

    const val RES_GEMINI_KBD_CHAR = "skin_gemini_kbd_char"
    const val RES_GEMINI_AVATAR_IDLE = "skin_gemini_avatar_idle"
    const val RES_GEMINI_AVATAR_REC = "skin_gemini_avatar_rec"
    const val RES_GEMINI_WATERMARK = "skin_gemini_watermark"

    val CLOUD_MIST = KeyboardSkinSpec(
        id = ID_CLOUD_MIST,
        name = "云雾极简",
        subtitle = "清爽浅灰白 · 高辨识度",
        isDark = false,
        bgColors = intArrayOf(0xFFEEF1F5.toInt()),
        decorKind = SkinDecorKind.NONE,
        defaultKeyOpacity = 1.0f,
        topBarBg = 0xFFF4F6F8.toInt(),
        topBarBorder = 0xFFE5E7EB.toInt(),
        railBg = 0xFFF4F6F8.toInt(),
        keyNormal = 0xFFFFFFFF.toInt(),
        keyPress = 0xFFE2E6EC.toInt(),
        keyFn = 0xFFDFE5EE.toInt(),
        keyFnPress = 0xFFC3C8D1.toInt(),
        keyStroke = 0,
        keyFnStroke = 0,
        shadowColor = 0x29000000,
        textColor = 0xFF1A1D22.toInt(),
        subColor = 0xFF88909C.toInt(),
        hintColor = 0xFF2B6FD6.toInt(),
        accent = 0xFF2B7BF4.toInt(),
        accentEnd = 0xFF2B7BF4.toInt(),
        accentPressed = 0xFF1D64D8.toInt(),
        accentSoft = 0x1F2B7BF4,
        floatIcon = FloatIconSkinPalette(
            style = FloatIconStyle.WAVE_LIGHT,
            bgColor = 0xE6FFFFFF.toInt(),
            bgActiveColor = 0xF5FFFFFF.toInt(),
            strokeColor = 0xFFDCE3EE.toInt(),
            strokeRecordingColor = 0xFF1B5FE6.toInt(),
            waveOrAccentColor = 0xFF1B5FE6.toInt(),
        ),
        meetingCard = MeetingCardSkinPalette(
            isDark = false,
            cardBg = 0xFAFFFFFF.toInt(),
            cardBorder = 0xFFDCE3EE.toInt(),
            headerBg = 0xFFF5F8FD.toInt(),
            titleColor = 0xFF0F172A.toInt(),
            subColor = 0xFF64748B.toInt(),
            accentColor = 0xFF1B5FE6.toInt(),
            pillBg = 0xFFEFF4FF.toInt(),
            pillBorder = 0xFFBFDBFE.toInt(),
            pillText = 0xFF1B5FE6.toInt(),
            bubbleBg = 0xFFF8FAFC.toInt(),
            bubbleBorder = 0xFFE2E8F0.toInt(),
            levelTrack = 0xFFE5ECF6.toInt(),
            levelFill = 0xFF1B5FE6.toInt(),
            primaryBtnBg = 0xFF1B5FE6.toInt(),
            primaryBtnText = 0xFFFFFFFF.toInt(),
            primaryBtnBorder = 0xFF1B5FE6.toInt(),
            secondaryBtnBg = 0xFFF1F5F9.toInt(),
            secondaryBtnText = 0xFF0F172A.toInt(),
            secondaryBtnBorder = 0xFFE2E8F0.toInt(),
            dangerBtnBg = 0xFFFEF2F2.toInt(),
            dangerBtnText = 0xFFDC2626.toInt(),
            dangerBtnBorder = 0xFFFECACA.toInt(),
            dividerColor = 0xFFE5ECF6.toInt(),
            summaryBg = 0xFFF0F6FF.toInt(),
            summaryBorder = 0xFFBFDBFE.toInt(),
            summaryTitleColor = 0xFF1B5FE6.toInt(),
            summaryTextColor = 0xFF1E293B.toInt(),
        ),
        voiceOverlay = VoiceOverlaySkinPalette(
            isDark = false,
            scrimColors = intArrayOf(0xD4E9EFF6.toInt(), 0xE6DDE5F0.toInt()),
            compactBarBg = 0xF0EDF2F8.toInt(),
            releasePadBg = 0xF7FFFFFF.toInt(),
            releasePadBorder = 0xFFD4DCE8.toInt(),
            releasePadText = 0xFF2B3544.toInt(),
            accentText = 0xFF1D64D8.toInt(),
            orbBg = 0xFAFFFFFF.toInt(),
            orbBorder = 0xFFC9D5E6.toInt(),
            orbMainText = 0xFF1A2230.toInt(),
            orbSubText = 0xFF5A687C.toInt(),
            orbActiveBg = 0xFF2B7BF4.toInt(),
            orbActiveBgEnd = 0xFF1D64D8.toInt(),
            orbActiveBorder = 0xFFFFFFFF.toInt(),
            orbActiveMainText = 0xFFFFFFFF.toInt(),
            orbActiveSubText = 0xEBF2F7FF.toInt(),
            cancelBg = 0x28E5484D.toInt(),
            cancelBorder = 0x80E5484D.toInt(),
            cancelActiveBg = 0xFFE5484D.toInt(),
            cancelActiveBorder = 0xFFFFB4B6.toInt(),
            cancelPadBg = 0xF5FDECEC.toInt(),
            cancelPadBorder = 0xFFF5B8BA.toInt(),
            cancelPadText = 0xFFC62828.toInt(),
        ),
        panel = PanelSkinPalette(
            isDark = false,
            bgColors = intArrayOf(0xFFEEF1F5.toInt()),
            bgSolid = 0xFFE6EBF1.toInt(),
            railBg = 0xFFF4F6F8.toInt(),
            surface = 0xFFFFFFFF.toInt(),
            fnSurface = 0xFFDFE5EE.toInt(),
            border = 0xFFD7DCE4.toInt(),
            text = 0xFF1A1D22.toInt(),
            sub = 0xFF7D8594.toInt(),
            accent = 0xFF2B7BF4.toInt(),
            accentSoft = 0x1F2B7BF4,
        ),
    )

    val OBSIDIAN_NIGHT = KeyboardSkinSpec(
        id = ID_OBSIDIAN_NIGHT,
        name = "曜石暗夜",
        subtitle = "OLED 碳黑 · 棱镜微光",
        isDark = true,
        bgColors = intArrayOf(0xFF07080C.toInt()),
        decorKind = SkinDecorKind.NONE,
        defaultKeyOpacity = 1.0f,
        topBarBg = 0xF20D0F15.toInt(),
        topBarBorder = 0x24FFFFFF,
        railBg = 0xFF0D0F15.toInt(),
        keyNormal = 0xFF161922.toInt(),
        keyPress = 0xFF232838.toInt(),
        keyFn = 0xFF0E1118.toInt(),
        keyFnPress = 0xFF1B202E.toInt(),
        keyStroke = 0x22FFFFFF,
        keyFnStroke = 0x16FFFFFF,
        shadowColor = 0x99000000.toInt(),
        textColor = 0xFFF4F6FA.toInt(),
        subColor = 0xFF7C8598.toInt(),
        hintColor = 0xFFA4B0FF.toInt(),
        accent = 0xFF8E9CFF.toInt(),
        accentEnd = 0xFF69C8FF.toInt(),
        accentPressed = 0xFF7382EE.toInt(),
        accentSoft = 0x288E9CFF,
        floatIcon = FloatIconSkinPalette(
            style = FloatIconStyle.WAVE_DARK,
            bgColor = 0xF20C0E14.toInt(),
            bgActiveColor = 0xFA141824.toInt(),
            strokeColor = 0x38FFFFFF,
            strokeRecordingColor = 0xFF8E9CFF.toInt(),
            waveOrAccentColor = 0xFFF4F6FA.toInt(),
        ),
        meetingCard = MeetingCardSkinPalette(
            isDark = true,
            cardBg = 0xFA0B0D13.toInt(),
            cardBorder = 0x2EFFFFFF,
            headerBg = 0xFF10131C.toInt(),
            titleColor = 0xFFF4F6FA.toInt(),
            subColor = 0xFF8B95A8.toInt(),
            accentColor = 0xFF8E9CFF.toInt(),
            pillBg = 0xFF181C28.toInt(),
            pillBorder = 0x30FFFFFF,
            pillText = 0xFFB8C2FF.toInt(),
            bubbleBg = 0xFF141824.toInt(),
            bubbleBorder = 0x22FFFFFF,
            levelTrack = 0xFF1A1E2A.toInt(),
            levelFill = 0xFF8E9CFF.toInt(),
            primaryBtnBg = 0xFFF4F6FA.toInt(),
            primaryBtnText = 0xFF090B10.toInt(),
            primaryBtnBorder = 0x55FFFFFF,
            secondaryBtnBg = 0xFF181C28.toInt(),
            secondaryBtnText = 0xFFE6ECF7.toInt(),
            secondaryBtnBorder = 0x28FFFFFF,
            dangerBtnBg = 0xFF2E1419.toInt(),
            dangerBtnText = 0xFFFCA5A5.toInt(),
            dangerBtnBorder = 0xFF5A232D.toInt(),
            dividerColor = 0x1EFFFFFF,
            summaryBg = 0xFF131724.toInt(),
            summaryBorder = 0x388E9CFF,
            summaryTitleColor = 0xFFB8C2FF.toInt(),
            summaryTextColor = 0xFFE6ECF7.toInt(),
            usePrismaticDark = true,
        ),
        voiceOverlay = VoiceOverlaySkinPalette(
            isDark = true,
            scrimColors = intArrayOf(0xE6050609.toInt(), 0xF4080A10.toInt()),
            compactBarBg = 0xF20C0E14.toInt(),
            releasePadBg = 0xF50E1118.toInt(),
            releasePadBorder = 0x32FFFFFF,
            releasePadText = 0xFFDCE2EE.toInt(),
            accentText = 0xFF9EA9FF.toInt(),
            orbBg = 0xF2141824.toInt(),
            orbBorder = 0x34FFFFFF,
            orbMainText = 0xFFF4F6FA.toInt(),
            orbSubText = 0xFF9AA5BA.toInt(),
            orbActiveBg = 0xFFF4F6FA.toInt(),
            orbActiveBgEnd = 0xFFE7ECF8.toInt(),
            orbActiveBorder = 0xFFFFFFFF.toInt(),
            orbActiveMainText = 0xFF090B10.toInt(),
            orbActiveSubText = 0xCC2A3142.toInt(),
            cancelBg = 0x36E5484D,
            cancelBorder = 0x7AFF8286,
            cancelActiveBg = 0xFFE5484D.toInt(),
            cancelActiveBorder = 0xFFFF9C9F.toInt(),
            cancelPadBg = 0xF22C1218.toInt(),
            cancelPadBorder = 0xFF6B2834.toInt(),
            cancelPadText = 0xFFFFA8AD.toInt(),
            usePrismaticDark = true,
        ),
        panel = PanelSkinPalette(
            isDark = true,
            bgColors = intArrayOf(0xFF07080C.toInt()),
            bgSolid = 0xFF0C0E14.toInt(),
            railBg = 0xFF0E1118.toInt(),
            surface = 0xFF161A24.toInt(),
            fnSurface = 0xFF10131B.toInt(),
            border = 0x26FFFFFF,
            text = 0xFFF4F6FA.toInt(),
            sub = 0xFF8892A6.toInt(),
            accent = 0xFF8E9CFF.toInt(),
            accentSoft = 0x288E9CFF,
            onAccent = 0xFF090B10.toInt(),
        ),
    )

    val MIDNIGHT_AURORA = KeyboardSkinSpec(
        id = ID_MIDNIGHT_AURORA,
        name = "星海霓光",
        subtitle = "蓝紫渐变 · 磨砂霓光描边",
        isDark = true,
        bgColors = intArrayOf(0xFF10162B.toInt(), 0xFF192447.toInt(), 0xFF291D45.toInt()),
        decorKind = SkinDecorKind.AURORA_GLOW,
        defaultKeyOpacity = 0.86f,
        topBarBg = 0xD9161E3B.toInt(),
        topBarBorder = 0xFF3A467A.toInt(),
        railBg = 0xCC161E3B.toInt(),
        keyNormal = 0xFF242E52.toInt(),
        keyPress = 0xFF334173.toInt(),
        keyFn = 0xFF1B2342.toInt(),
        keyFnPress = 0xFF283460.toInt(),
        keyStroke = 0x807A8BFF.toInt(),
        keyFnStroke = 0x557A8BFF,
        shadowColor = 0x80080C1A.toInt(),
        textColor = 0xFFF4F7FF.toInt(),
        subColor = 0xFF9AA7D4.toInt(),
        hintColor = 0xFF9CB4FF.toInt(),
        accent = 0xFF5478FF.toInt(),
        accentEnd = 0xFF7C6BFF.toInt(),
        accentPressed = 0xFF4262DB.toInt(),
        accentSoft = 0x3D6E78FF,
        floatIcon = FloatIconSkinPalette(
            style = FloatIconStyle.WAVE_AURORA,
            bgColor = 0xED172042.toInt(),
            bgActiveColor = 0xFA222F5E.toInt(),
            bgGradientEnd = 0xED2D1F4D.toInt(),
            strokeColor = 0xCC8A96FF.toInt(),
            strokeRecordingColor = 0xFF8B7BFF.toInt(),
            waveOrAccentColor = 0xFFB8C4FF.toInt(),
        ),
        meetingCard = MeetingCardSkinPalette(
            isDark = true,
            cardBg = 0xF2151B33.toInt(),
            cardBorder = 0xFF434E88.toInt(),
            headerBg = 0xFF1C2444.toInt(),
            titleColor = 0xFFF4F7FF.toInt(),
            subColor = 0xFF9AA7D4.toInt(),
            accentColor = 0xFF90A2FF.toInt(),
            pillBg = 0xFF232D54.toInt(),
            pillBorder = 0xFF4D5C99.toInt(),
            pillText = 0xFFBAC8FF.toInt(),
            bubbleBg = 0xFF1D2545.toInt(),
            bubbleBorder = 0xFF39457A.toInt(),
            levelTrack = 0xFF252E56.toInt(),
            levelFill = 0xFF7C6BFF.toInt(),
            primaryBtnBg = 0xFF6670FF.toInt(),
            primaryBtnText = 0xFFFFFFFF.toInt(),
            primaryBtnBorder = 0xFF8A96FF.toInt(),
            secondaryBtnBg = 0xFF222B4F.toInt(),
            secondaryBtnText = 0xFFE6ECFF.toInt(),
            secondaryBtnBorder = 0xFF3D4A82.toInt(),
            dangerBtnBg = 0xFF3A1D36.toInt(),
            dangerBtnText = 0xFFFDA4AF.toInt(),
            dangerBtnBorder = 0xFF68325E.toInt(),
            dividerColor = 0xFF323C6B.toInt(),
            summaryBg = 0xFF20294F.toInt(),
            summaryBorder = 0xFF4B5B9C.toInt(),
            summaryTitleColor = 0xFFBAC8FF.toInt(),
            summaryTextColor = 0xFFE6ECFF.toInt(),
        ),
        voiceOverlay = VoiceOverlaySkinPalette(
            isDark = true,
            scrimColors = intArrayOf(0xD60F152B.toInt(), 0xE41B2348.toInt(), 0xEB281B45.toInt()),
            compactBarBg = 0xF0161E3C.toInt(),
            releasePadBg = 0xF21A2246.toInt(),
            releasePadBorder = 0xFF4B5899.toInt(),
            releasePadText = 0xFFD8E0FF.toInt(),
            accentText = 0xFFA8B8FF.toInt(),
            orbBg = 0xEE222C56.toInt(),
            orbBorder = 0xCC8A96FF.toInt(),
            orbMainText = 0xFFF4F7FF.toInt(),
            orbSubText = 0xFFB0BCEB.toInt(),
            orbActiveBg = 0xFF5478FF.toInt(),
            orbActiveBgEnd = 0xFF7C6BFF.toInt(),
            orbActiveBorder = 0xFFD0D8FF.toInt(),
            orbActiveMainText = 0xFFFFFFFF.toInt(),
            orbActiveSubText = 0xEBF2F4FF.toInt(),
            cancelBg = 0x42E5484D.toInt(),
            cancelBorder = 0x73FF8286.toInt(),
            cancelActiveBg = 0xFFE5484D.toInt(),
            cancelActiveBorder = 0xFFFFA4A8.toInt(),
            cancelPadBg = 0xF2381C38.toInt(),
            cancelPadBorder = 0xFF7A3668.toInt(),
            cancelPadText = 0xFFFDA4AF.toInt(),
        ),
        panel = PanelSkinPalette(
            isDark = true,
            bgColors = intArrayOf(0xFF10162B.toInt(), 0xFF192447.toInt(), 0xFF291D45.toInt()),
            bgSolid = 0xFF18203E.toInt(),
            railBg = 0xFF151C38.toInt(),
            surface = 0xFF222C52.toInt(),
            fnSurface = 0xFF1A2242.toInt(),
            border = 0xFF485594.toInt(),
            text = 0xFFF4F7FF.toInt(),
            sub = 0xFF9AA7D4.toInt(),
            accent = 0xFF647BFF.toInt(),
            accentSoft = 0x3D6E78FF,
        ),
    )

    val BLUE_WHALE = KeyboardSkinSpec(
        id = ID_BLUE_WHALE,
        name = "蓝色大肥鱼",
        subtitle = "暖白百褶 · 角色双态",
        isDark = false,
        bgColors = intArrayOf(0xFFFDF8F1.toInt(), 0xFFFAEEE0.toInt(), 0xFFF4E0CA.toInt()),
        decorKind = SkinDecorKind.PLEATED_CREAM_LACE,
        kbdCharResName = RES_DEEPSEEK_KBD_CHAR,
        defaultKeyOpacity = 0.64f,
        topBarBg = 0xE8FDF8F2.toInt(),
        topBarBorder = 0xFFECDAC6.toInt(),
        topBarAvatarResName = RES_DEEPSEEK_AVATAR_IDLE,
        topBarAvatarRim = 0xFFCF9564.toInt(),
        railBg = 0xFFF6E8D8.toInt(),
        keyNormal = 0xFFFFFDFA.toInt(),
        keyPress = 0xFFF5E7D7.toInt(),
        keyFn = 0xFFF5E5D2.toInt(),
        keyFnPress = 0xFFEAD2B7.toInt(),
        keyStroke = 0xD8E8D0B8.toInt(),
        keyFnStroke = 0xD2DEBE9E.toInt(),
        shadowColor = 0x289C7252,
        textColor = 0xFF402A1C.toInt(),
        subColor = 0xFF987052.toInt(),
        hintColor = 0xFFA86234.toInt(),
        accent = 0xFFE69250.toInt(),
        accentEnd = 0xFFCE7034.toInt(),
        accentPressed = 0xFFBA6028.toInt(),
        accentSoft = 0x28E69250,
        enterSparkleKind = 1,
        spaceSparkleColor = 0xFFE28E50.toInt(),
        floatIcon = FloatIconSkinPalette(
            style = FloatIconStyle.AVATAR_DEEPSEEK,
            bgColor = 0xFFFEF8F0.toInt(),
            bgActiveColor = 0xFFFFF6EE.toInt(),
            strokeColor = 0xFFCF9564.toInt(),
            strokeRecordingColor = 0xFFE28444.toInt(),
            waveOrAccentColor = 0xFFA86234.toInt(),
            sparkleColor = 0xFFE28E50.toInt(),
            sparkleKind = 1,
            idleAvatarResName = RES_DEEPSEEK_AVATAR_IDLE,
            recordingAvatarResName = RES_DEEPSEEK_AVATAR_REC,
        ),
        meetingCard = MeetingCardSkinPalette(
            isDark = false,
            cardBg = 0xFAFFFDF9.toInt(),
            cardBorder = 0xFFE8D0B8.toInt(),
            headerBg = 0xFFFAF0E4.toInt(),
            titleColor = 0xFF402A1C.toInt(),
            subColor = 0xFF8A6448.toInt(),
            accentColor = 0xFFA86234.toInt(),
            pillBg = 0xFFF7E8D7.toInt(),
            pillBorder = 0xFFE0C3A4.toInt(),
            pillText = 0xFF845636.toInt(),
            bubbleBg = 0xECFFFFFF.toInt(),
            bubbleBorder = 0xFFEBD8C4.toInt(),
            levelTrack = 0xFFF2E2D0.toInt(),
            levelFill = 0xFFD6884E.toInt(),
            primaryBtnBg = 0xFFE08A4C.toInt(),
            primaryBtnText = 0xFFFFFFFF.toInt(),
            primaryBtnBorder = 0xFFCC7236.toInt(),
            secondaryBtnBg = 0xFFF9ECDE.toInt(),
            secondaryBtnText = 0xFF684228.toInt(),
            secondaryBtnBorder = 0xFFE4C8AC.toInt(),
            dangerBtnBg = 0xFFFEF0EC.toInt(),
            dangerBtnText = 0xFFC6423A.toInt(),
            dangerBtnBorder = 0xFFF2CCC6.toInt(),
            dividerColor = 0xFFEBD8C4.toInt(),
            summaryBg = 0xFFFBF3EA.toInt(),
            summaryBorder = 0xFFE4C8AC.toInt(),
            summaryTitleColor = 0xFFA86234.toInt(),
            summaryTextColor = 0xFF4E3422.toInt(),
            headerAvatarResName = RES_DEEPSEEK_AVATAR_IDLE,
            headerAvatarRim = 0xFFCF9564.toInt(),
            watermarkResName = RES_DEEPSEEK_WATERMARK,
            watermarkAlpha = 0.18f,
        ),
        voiceOverlay = VoiceOverlaySkinPalette(
            isDark = false,
            scrimColors = intArrayOf(0xD8FDF8F1.toInt(), 0xE4FAEEE0.toInt(), 0xECF4E0CA.toInt()),
            compactBarBg = 0xF2FAF0E4.toInt(),
            releasePadBg = 0xFAFFFDF9.toInt(),
            releasePadBorder = 0xFFE2C6A8.toInt(),
            releasePadText = 0xFF4E3422.toInt(),
            accentText = 0xFFB86228.toInt(),
            orbBg = 0xFCFFFDF9.toInt(),
            orbBorder = 0xFFDEBFA0.toInt(),
            orbMainText = 0xFF402A1C.toInt(),
            orbSubText = 0xFF9E663C.toInt(),
            orbActiveBg = 0xFFE69250.toInt(),
            orbActiveBgEnd = 0xFFCE7034.toInt(),
            orbActiveBorder = 0xFFFFE4C8.toInt(),
            orbActiveMainText = 0xFFFFFFFF.toInt(),
            orbActiveSubText = 0xEBFFF5EB.toInt(),
            cancelBg = 0x28D64B45.toInt(),
            cancelBorder = 0x80D64B45.toInt(),
            cancelActiveBg = 0xFFD64B45.toInt(),
            cancelActiveBorder = 0xFFFFBDB8.toInt(),
            cancelPadBg = 0xF7FEF0EC.toInt(),
            cancelPadBorder = 0xFFF0C2BA.toInt(),
            cancelPadText = 0xFFC6423A.toInt(),
        ),
        panel = PanelSkinPalette(
            isDark = false,
            bgColors = intArrayOf(0xFFFDF8F1.toInt(), 0xFFFAEEE0.toInt(), 0xFFF4E0CA.toInt()),
            bgSolid = 0xFFF6E7D6.toInt(),
            railBg = 0xFFF7E9D9.toInt(),
            surface = 0xFFFFFDFA.toInt(),
            fnSurface = 0xFFF4E3CF.toInt(),
            border = 0xFFE6CDB3.toInt(),
            text = 0xFF402A1C.toInt(),
            sub = 0xFF966E50.toInt(),
            accent = 0xFFE08A4C.toInt(),
            accentSoft = 0x2CE69250,
        ),
    )

    val GEMINI_VIOLET = KeyboardSkinSpec(
        id = ID_GEMINI_VIOLET,
        name = "哈基米星紫",
        subtitle = "星云紫韵 · 双态头像",
        isDark = false,
        bgColors = intArrayOf(0xFFFAF6FF.toInt(), 0xFFF2EAFF.toInt(), 0xFFE6D9FC.toInt()),
        decorKind = SkinDecorKind.NEBULA_STARS,
        kbdCharResName = RES_GEMINI_KBD_CHAR,
        defaultKeyOpacity = 0.64f,
        topBarBg = 0xE8FAF6FF.toInt(),
        topBarBorder = 0xFFDFD0F8.toInt(),
        topBarAvatarResName = RES_GEMINI_AVATAR_IDLE,
        topBarAvatarRim = 0xFF8A6AE8.toInt(),
        railBg = 0xFFF1E8FF.toInt(),
        keyNormal = 0xFFFFFDFF.toInt(),
        keyPress = 0xFFEDE4FF.toInt(),
        keyFn = 0xFFE9DEFC.toInt(),
        keyFnPress = 0xFFD9C8FA.toInt(),
        keyStroke = 0xD8D8C8F6.toInt(),
        keyFnStroke = 0xD4C8B2F2.toInt(),
        shadowColor = 0x267456BA,
        textColor = 0xFF281E4A.toInt(),
        subColor = 0xFF8870B8.toInt(),
        hintColor = 0xFF754EDB.toInt(),
        accent = 0xFF8A64F4.toInt(),
        accentEnd = 0xFF6546DC.toInt(),
        accentPressed = 0xFF5638C8.toInt(),
        accentSoft = 0x267D57EA,
        enterSparkleKind = 2,
        spaceSparkleColor = 0xFFF2C14E.toInt(),
        floatIcon = FloatIconSkinPalette(
            style = FloatIconStyle.AVATAR_GEMINI,
            bgColor = 0xFFF8F2FF.toInt(),
            bgActiveColor = 0xFFFBF0FF.toInt(),
            strokeColor = 0xFF8A6AE8.toInt(),
            strokeRecordingColor = 0xFFC462EA.toInt(),
            waveOrAccentColor = 0xFF7D57EA.toInt(),
            sparkleColor = 0xFFF2C14E.toInt(),
            sparkleKind = 2,
            idleAvatarResName = RES_GEMINI_AVATAR_IDLE,
            recordingAvatarResName = RES_GEMINI_AVATAR_REC,
        ),
        meetingCard = MeetingCardSkinPalette(
            isDark = false,
            cardBg = 0xFAFDFBFF.toInt(),
            cardBorder = 0xFFDED0F8.toInt(),
            headerBg = 0xFFF2EAFF.toInt(),
            titleColor = 0xFF281E4A.toInt(),
            subColor = 0xFF7666A2.toInt(),
            accentColor = 0xFF754EDB.toInt(),
            pillBg = 0xFFEBE0FC.toInt(),
            pillBorder = 0xFFCEBAF6.toInt(),
            pillText = 0xFF60489E.toInt(),
            bubbleBg = 0xECFFFFFF.toInt(),
            bubbleBorder = 0xFFE3D6FA.toInt(),
            levelTrack = 0xFFE6DCFA.toInt(),
            levelFill = 0xFF825CEB.toInt(),
            primaryBtnBg = 0xFF7D57EA.toInt(),
            primaryBtnText = 0xFFFFFFFF.toInt(),
            primaryBtnBorder = 0xFF6844D4.toInt(),
            secondaryBtnBg = 0xFFF0E8FF.toInt(),
            secondaryBtnText = 0xFF4C368A.toInt(),
            secondaryBtnBorder = 0xFFD6C6F6.toInt(),
            dangerBtnBg = 0xFFFEF0F2.toInt(),
            dangerBtnText = 0xFFCC3E4A.toInt(),
            dangerBtnBorder = 0xFFF4CED4.toInt(),
            dividerColor = 0xFFE3D6FA.toInt(),
            summaryBg = 0xFFF6F1FF.toInt(),
            summaryBorder = 0xFFD6C6F6.toInt(),
            summaryTitleColor = 0xFF754EDB.toInt(),
            summaryTextColor = 0xFF362A5E.toInt(),
            headerAvatarResName = RES_GEMINI_AVATAR_IDLE,
            headerAvatarRim = 0xFF8A6AE8.toInt(),
            watermarkResName = RES_GEMINI_WATERMARK,
            watermarkAlpha = 0.18f,
        ),
        voiceOverlay = VoiceOverlaySkinPalette(
            isDark = false,
            scrimColors = intArrayOf(0xD8FAF6FF.toInt(), 0xE4F2EAFF.toInt(), 0xECE6D9FC.toInt()),
            compactBarBg = 0xF2F2EAFF.toInt(),
            releasePadBg = 0xFAFDFBFF.toInt(),
            releasePadBorder = 0xFFD5C3F6.toInt(),
            releasePadText = 0xFF3A2B66.toInt(),
            accentText = 0xFF6A44D8.toInt(),
            orbBg = 0xFCFFFDFF.toInt(),
            orbBorder = 0xFFC8B2F4.toInt(),
            orbMainText = 0xFF281E4A.toInt(),
            orbSubText = 0xFF754EDB.toInt(),
            orbActiveBg = 0xFF8A64F4.toInt(),
            orbActiveBgEnd = 0xFF6546DC.toInt(),
            orbActiveBorder = 0xFFE8DCFF.toInt(),
            orbActiveMainText = 0xFFFFFFFF.toInt(),
            orbActiveSubText = 0xEBF5F0FF.toInt(),
            cancelBg = 0x28D9465A.toInt(),
            cancelBorder = 0x80D9465A.toInt(),
            cancelActiveBg = 0xFFD9465A.toInt(),
            cancelActiveBorder = 0xFFFFBCC6.toInt(),
            cancelPadBg = 0xF7FEF0F3.toInt(),
            cancelPadBorder = 0xFFF2C2CC.toInt(),
            cancelPadText = 0xFFCC3E4A.toInt(),
        ),
        panel = PanelSkinPalette(
            isDark = false,
            bgColors = intArrayOf(0xFFFAF6FF.toInt(), 0xFFF2EAFF.toInt(), 0xFFE6D9FC.toInt()),
            bgSolid = 0xFFEDE2FC.toInt(),
            railBg = 0xFFF1E8FF.toInt(),
            surface = 0xFFFFFDFF.toInt(),
            fnSurface = 0xFFE8DCFC.toInt(),
            border = 0xFFD8C8F6.toInt(),
            text = 0xFF281E4A.toInt(),
            sub = 0xFF7D68AE.toInt(),
            accent = 0xFF7D57EA.toInt(),
            accentSoft = 0x267D57EA,
        ),
    )

    val PRESETS: List<KeyboardSkinSpec> = listOf(
        CLOUD_MIST,
        OBSIDIAN_NIGHT,
        MIDNIGHT_AURORA,
        BLUE_WHALE,
        GEMINI_VIOLET,
    )

    private val BY_ID: Map<String, KeyboardSkinSpec> = PRESETS.associateBy { it.id }

    fun byId(id: String?): KeyboardSkinSpec = BY_ID[id] ?: CLOUD_MIST

    fun resolveEffectiveIsDark(
        skin: KeyboardSkinSpec,
        customBgEnabled: Boolean,
        polarity: CustomBgTextPolarity,
        customBgAvgLuma: Int,
    ): Boolean {
        if (!customBgEnabled) return skin.isDark
        return when (polarity) {
            CustomBgTextPolarity.LIGHT -> true
            CustomBgTextPolarity.DARK -> false
            CustomBgTextPolarity.AUTO -> customBgAvgLuma < AUTO_DARK_LUMA_THRESHOLD
        }
    }

    fun resolveCompanionSkinForDarkToggle(
        currentSkinId: String,
        targetDark: Boolean,
        lastLightSkinId: String,
        lastDarkSkinId: String,
    ): String {
        val current = byId(currentSkinId)
        if (current.isDark == targetDark) return current.id
        return if (targetDark) {
            byId(lastDarkSkinId).takeIf { it.isDark }?.id ?: ID_OBSIDIAN_NIGHT
        } else {
            byId(lastLightSkinId).takeIf { !it.isDark }?.id ?: ID_CLOUD_MIST
        }
    }

    fun applyAlpha(argb: Int, opacity: Float): Int {
        val clamped = opacity.coerceIn(MIN_KEY_OPACITY, MAX_KEY_OPACITY)
        val origAlpha = (argb ushr 24) and 0xFF
        val outAlpha = (origAlpha * clamped).roundToInt().coerceIn(0, 255)
        return (argb and 0x00FFFFFF) or (outAlpha shl 24)
    }

    /**
     * Concentric inner corner radius formula: `R_inner = max(R_min, R_outer - border - padding)`.
     * Sanitizes non-finite/negative inputs so nested containers never bulge visually.
     */
    fun computeConcentricRadiusDp(
        outerRadiusDp: Float,
        borderWidthDp: Float = 0f,
        paddingDp: Float = 0f,
        minRadiusDp: Float = 4f,
    ): Float {
        val safeMin = if (minRadiusDp.isFinite()) minRadiusDp.coerceAtLeast(0f) else 4f
        if (!outerRadiusDp.isFinite()) return safeMin
        val safeOuter = outerRadiusDp.coerceAtLeast(0f)
        val safeBorder = if (borderWidthDp.isFinite()) borderWidthDp.coerceAtLeast(0f) else 0f
        val safePadding = if (paddingDp.isFinite()) paddingDp.coerceAtLeast(0f) else 0f
        return maxOf(safeMin, safeOuter - safeBorder - safePadding)
    }

    /** 4-stop prismatic rim spectrum (Warm Peach-Gold -> Orchid Magenta -> Electric Indigo -> Ice Cyan). */
    val PRISMATIC_SPECTRUM_COLORS: IntArray = intArrayOf(
        0xFFF5A67E.toInt(),
        0xFFD968C8.toInt(),
        0xFF7C7BFF.toInt(),
        0xFF59C8FF.toInt(),
    )

    /** Closed 5-stop loop for circular `SweepGradient` prismatic halo rings. */
    val PRISMATIC_SPECTRUM_CLOSED: IntArray = intArrayOf(
        0xFFF5A67E.toInt(),
        0xFFD968C8.toInt(),
        0xFF7C7BFF.toInt(),
        0xFF59C8FF.toInt(),
        0xFFF5A67E.toInt(),
    )

    fun resolveVoiceOverlayPalette(
        skin: KeyboardSkinSpec,
        customBgEnabled: Boolean,
        effectiveIsDark: Boolean,
    ): VoiceOverlaySkinPalette {
        if (!customBgEnabled) return skin.voiceOverlay
        return if (effectiveIsDark) {
            OBSIDIAN_NIGHT.voiceOverlay.copy(
                scrimColors = intArrayOf(0xC8050609.toInt(), 0xDC080A10.toInt()),
            )
        } else {
            CLOUD_MIST.voiceOverlay.copy(
                scrimColors = intArrayOf(0xC8EDF2F8.toInt(), 0xDCE1E9F4.toInt()),
            )
        }
    }

    fun resolvePanelPalette(
        skin: KeyboardSkinSpec,
        customBgEnabled: Boolean,
        effectiveIsDark: Boolean,
    ): PanelSkinPalette {
        if (!customBgEnabled) return skin.panel
        return if (effectiveIsDark) {
            OBSIDIAN_NIGHT.panel.copy(
                bgColors = intArrayOf(0xB407080C.toInt()),
                railBg = 0xCC0D0F15.toInt(),
                surface = 0xE6161A24.toInt(),
                fnSurface = 0xDC10131B.toInt(),
                border = 0x48FFFFFF,
            )
        } else {
            CLOUD_MIST.panel.copy(
                bgColors = intArrayOf(0xB4EEF2F7.toInt()),
                railBg = 0xD4F4F6F8.toInt(),
                surface = 0xEDFFFFFF.toInt(),
                fnSurface = 0xE0DFE5EE.toInt(),
                border = 0x55000000,
            )
        }
    }

    fun resolveDrawableResId(resName: String?): Int = when (resName) {
        RES_DEEPSEEK_KBD_CHAR -> R.drawable.skin_deepseek_kbd_char
        RES_DEEPSEEK_AVATAR_IDLE -> R.drawable.skin_deepseek_avatar_idle
        RES_DEEPSEEK_AVATAR_REC -> R.drawable.skin_deepseek_avatar_rec
        RES_DEEPSEEK_WATERMARK -> R.drawable.skin_deepseek_watermark
        RES_GEMINI_KBD_CHAR -> R.drawable.skin_gemini_kbd_char
        RES_GEMINI_AVATAR_IDLE -> R.drawable.skin_gemini_avatar_idle
        RES_GEMINI_AVATAR_REC -> R.drawable.skin_gemini_avatar_rec
        RES_GEMINI_WATERMARK -> R.drawable.skin_gemini_watermark
        else -> 0
    }

    fun resolveDrawableResId(@Suppress("UNUSED_PARAMETER") context: Context, resName: String?): Int =
        resolveDrawableResId(resName)
}
