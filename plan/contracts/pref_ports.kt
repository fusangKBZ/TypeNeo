// contracts/pref_ports.kt
// Contract C-6 (Wave 0 Frozen — Aligned with typeneo_wave_0_p0.md)
// 实现方：Agent-0 (PrefStore + BackupCoordinator + ConfigSyncBridge)

package com.typeneo.contracts

import android.view.inputmethod.EditorInfo
import kotlinx.coroutines.flow.StateFlow

enum class KeyboardHeightTier(val totalHeightDp: Int) {
    COMPACT(240),
    STANDARD(268),
    TALL(296),
}

enum class SylRailPolicy {
    EXPAND_ONLY,
    ALWAYS_RESERVED,
    HIDDEN,
}

enum class LayoutPref {
    STANDARD_14,
    LOW_CONFLICT_14,
}

enum class HandModePref {
    OFF,
    LEFT,
    RIGHT,
}

/** 唯一持久化偏好快照（仅通过 PrefStorePort 单一入口修改，每次变更递增 prefRev） */
data class TypeNeoPrefs(
    val prefRev: Long = 1L,
    val darkMode: Boolean = false,
    val heightTier: KeyboardHeightTier = KeyboardHeightTier.STANDARD,
    val opacity: Float = 1.0f,
    val keyFontScale: Float = 1.0f,
    val handMode: HandModePref = HandModePref.OFF,
    val soundOn: Boolean = true,
    val vibrateOn: Boolean = true,
    val layout: LayoutPref = LayoutPref.STANDARD_14,
    val sylRailPolicy: SylRailPolicy = SylRailPolicy.EXPAND_ONLY,
    val suffixSuggestOn: Boolean = true,
    val autoCapsOn: Boolean = true,
    val touchCalibOn: Boolean = true,
    val enWhitelistOn: Boolean = true,          // 中文态高频英文白名单次选开关（TNENW1）
    val neuralRerankOn: Boolean = false,        // 默认状态由 M3 决策 B 最终定案
    val learningWriteOn: Boolean = true,
    val personalRankingOn: Boolean = true,
    val hotwordToOfflineAsrOn: Boolean = true,
    val hotwordToCloudAsrOn: Boolean = false,   // 默认不向云端 ASR 发送个人热词
    val autoFallbackOn: Boolean = false,        // 独立自动回退开关（解绑或失败时严禁静默越界回落）
    val optionalEmailRedactionOn: Boolean = true,
    val voiceDefaultPolishOn: Boolean = true,
    val voiceLeftLang: String = "EN",
    val voiceRightLang: String = "JA",
    val workerEnabled: Boolean = false,
    val floatCapsuleOn: Boolean = false,        // 默认关闭
    val toolbarItemIds: List<String> = listOf("menu", "emoji", "cursor", "clip", "rewrite", "ask", "hide"),
)

interface PrefStorePort {
    val prefs: StateFlow<TypeNeoPrefs>
    fun update(transform: (TypeNeoPrefs) -> TypeNeoPrefs): TypeNeoPrefs
}

/** 统一策略合成器：BaseType ∩ Incognito ∩ UserPrefs ∩ HostCapabilities */
interface PolicySynthesizerPort {
    fun synthesize(
        editorInfo: EditorInfo?,
        prefs: TypeNeoPrefs,
        hostSupportsComposing: Boolean,
    ): InputCapabilityPolicy
}

/** Kotlin -> Rust (C-1) / :ai_worker (C-4) 唯一配置下发桥 */
interface ConfigSyncBridgePort {
    fun pushPolicyToActiveSessions(policy: InputCapabilityPolicy, prefs: TypeNeoPrefs)
    fun pushWorkerConfigIfRunning(prefs: TypeNeoPrefs)
}

// ==================== 跨库单提交点恢复协调器 (active_restore.json) ====================

enum class RestoreRecordState {
    PREPARING,
    COMMITTED,
}

/**
 * 持久化单提交点文件 active_restore.json 契约：
 * - 落盘前进程崩溃 -> 重启继续读旧代次并清理 staging；
 * - 落盘后进程崩溃 -> 重启按此记录幂等补完代次切换，绝不重复合并。
 */
data class ActiveRestoreRecord(
    val restoreId: String,
    val rustGen: Long,
    val phraseGen: Long,
    val state: RestoreRecordState,
    val committedAtEpochMs: Long,
)

enum class BackupRestoreMode {
    MERGE,
    OVERWRITE,
}

sealed interface BackupResult {
    data class Success(val restoreId: String?, val summary: String) : BackupResult
    data class Failed(val reason: String) : BackupResult
}

interface BackupCoordinatorPort {
    /** 导出前对 Rust 个人库与 PhraseStore 加短暂联合读快照锁，保证同一逻辑时间点 */
    suspend fun exportTnbak(passphrase: String, dstPath: String): BackupResult

    /**
     * 两阶段恢复：
     * 1. 分配唯一 restoreId；
     * 2. Rust 与 PhraseStore 分别写入 staging 并校验；
     * 3. 原子写入 active_restore.json (COMMITTED) 后激活双方代次。
     */
    suspend fun restoreTnbak(
        srcPath: String,
        passphrase: String,
        mode: BackupRestoreMode,
        importTouchCalib: Boolean = false,
    ): BackupResult

    /** 应用启动时调用：检查并幂等收尾未完成的恢复记录或清理孤立 staging */
    fun reconcileOnStartup(): ActiveRestoreRecord?
}
