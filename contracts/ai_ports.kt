// contracts/ai_ports.kt
// Contract C-3 (Wave 0 Frozen — Aligned with typeneo_wave_0_p0.md)
// 归属：Agent-0 冻结维护

package com.typeneo.contracts

import android.os.ParcelFileDescriptor

// ==================== 1. 3 场景独立路由与生效状态 ====================

enum class AiScene {
    THINK_REWRITE_ASK,
    VOICE_POST_PROCESS,
    ONLINE_ASR,
}

sealed interface RouteBinding {
    data object Unconfigured : RouteBinding               // 解绑或删供应商后的显式状态，绝不静默回落
    data object OfflineOnly : RouteBinding                // 纯离线，离线包不可用时明确报错不越界
    data object SystemNativeAsr : RouteBinding            // 零 Key 系统兜底
    data class Provider(val providerId: String) : RouteBinding
}

data class EffectiveRouteInfo(
    val scene: AiScene,
    val selected: RouteBinding,
    val actualLabel: String,
    val actualScope: AsrScopeTag?, // ASR 场景明确给出本次实际作用域，供热词先选后滤使用
    val reason: String,
    val isAvailable: Boolean,
)

enum class AsrScopeTag {
    OFFLINE_SENSEVOICE,
    CLOUD_ASR,
    SYSTEM_ASR,
}

// ==================== 2. BYOK 供应商、可撤销凭据与改端点重授权 ====================

data class ProviderConfig(
    val id: String,
    val name: String,
    val isBuiltinPreset: Boolean,
    val baseUrl: String,
    val authorizedBaseUrl: String?, // 修改 baseUrl 后与 baseUrl 不等，测速与正式请求均须重授权
    val credRef: String?,           // 受控密钥句柄（Android Keystore / EncryptedPrefs），严禁明文放备份目录
    val chatModelId: String,
    val asrModelId: String?,
    val presetModels: List<String>,
) {
    val requiresEndpointReauth: Boolean
        get() = !credRef.isNullOrBlank() && authorizedBaseUrl != baseUrl
}

enum class ProbeErrorKind {
    NONE,
    MISSING_CREDENTIAL,
    ENDPOINT_REAUTH_REQUIRED,
    AUTH_FAILED,
    TIMEOUT,
    NETWORK_UNREACHABLE,
    UNSUPPORTED_ASR,
    UNKNOWN,
}

data class ProbeReport(
    val chatOk: Boolean,
    val streamTtftMs: Long?,
    val tokPerSec: Double?,
    val asrCapable: Boolean,
    val errorKind: ProbeErrorKind,
    val detail: String,
)

interface ByokGatewayPort {
    fun listProviders(): List<ProviderConfig>
    fun getBinding(scene: AiScene): RouteBinding
    fun bindScene(scene: AiScene, binding: RouteBinding)
    fun unbindScene(scene: AiScene) // 置为 RouteBinding.Unconfigured

    fun saveProvider(config: ProviderConfig, rawApiKeyUpdate: String? = null)
    fun authorizeEndpointChange(providerId: String, newBaseUrl: String)

    /** 删除供应商即彻底销毁 credRef 对应凭据，并把原绑定场景置为 Unconfigured */
    fun deleteProvider(providerId: String)

    /**
     * W1-00 迁移旧凭据专用：移交至受控 credRef 并向旧目录写入撤销标记，
     * 确保重启或回切旧引擎绝不复活已删除的授权。
     */
    fun migrateLegacyCredential(providerId: String, legacyPlainKey: String): String

    fun resolveEffectiveRoute(scene: AiScene): EffectiveRouteInfo
    suspend fun probeProvider(providerId: String): ProbeReport
}

// ==================== 3. 统一脱敏出口（强制含 bank vs 可选规则） ====================

enum class RedactionRuleKind(val isMandatory: Boolean) {
    PHONE(true),
    ID_CARD(true),
    BANK_CARD(true),
    API_KEY(true),
    EMAIL(false),
}

data class RedactionEntry(
    val placeholder: String,
    val original: String,
    val kind: RedactionRuleKind,
)

data class SanitizedPayload(
    val sanitizedText: String,
    val redactions: List<RedactionEntry>,
    val disclaimer: String, // 明确提示：仅覆盖已识别文本字段，无法保护已发出的原始音频
)

interface PrivacySanitizerPort {
    fun sanitize(rawText: String, enabledOptionalRules: Set<RedactionRuleKind>): SanitizedPayload
    fun restore(text: String, redactions: List<RedactionEntry>): String
}

// ==================== 4. AI 文本请求与防盲覆盖事务 ====================

data class AiActionTxn(
    val aiTxnId: Long,
    val target: InputTarget,
    val sessionId: Long,
    val conversationId: Long?, // 问 AI 新对话独立换发，作废旧流式回调
    val editVersion: Long,
    val policyRev: Long,
    val readScope: ScopedRead,
    val sanitizedRequest: SanitizedPayload,
)

interface AiTextClientPort {
    fun streamRewrite(
        txn: AiActionTxn,
        styleId: String,
        onDelta: (aiTxnId: Long, chunk: String) -> Unit,
        onComplete: (aiTxnId: Long, fullSanitized: String) -> Unit,
        onError: (aiTxnId: Long, errorKind: ProbeErrorKind, msg: String) -> Unit,
    )

    fun streamAsk(
        txn: AiActionTxn,
        historyPairs: List<Pair<String, String>>,
        onDelta: (aiTxnId: Long, chunk: String) -> Unit,
        onComplete: (aiTxnId: Long, fullSanitized: String) -> Unit,
        onError: (aiTxnId: Long, errorKind: ProbeErrorKind, msg: String) -> Unit,
    )

    fun cancelRequest(aiTxnId: Long)
}

// ==================== 5. 语音 5 终态与 ASR 路由（麦克风归属权与先选后滤） ====================

enum class AudioCaptureMode {
    /** :ime 后台线程采集 PCM 16kHz/16-bit/mono 并写入 pcmSinkPipe（适用于 OFFLINE_SENSEVOICE / CLOUD_ASR） */
    IME_PIPE_PCM,
    /** 系统原生 SpeechRecognizer 独占麦克风（适用于 SYSTEM_ASR，pcmSinkPipe 必须为 null） */
    SYSTEM_OWNED_MIC,
}

data class AsrSessionHandle(
    val route: EffectiveRouteInfo,
    val captureMode: AudioCaptureMode,
    val pcmSinkPipe: ParcelFileDescriptor?, // 仅当 captureMode == IME_PIPE_PCM 时非 null
    val supportsPostReleaseBatchFallback: Boolean,
)

enum class VoiceTerminalState {
    COMMITTED,
    CANCELLED,
    ASR_INCOMPLETE_NO_AUTO_COMMIT, // 终态②：绝不把中间片段当最终结果自动上屏
    POST_PROCESS_FALLBACK_RAW,     // 终态③：ASR 成功但顺句/翻译失败或 4s 超时，仅落一次最终原文
    INTERRUPTED,                   // 终态⑤：等待中任何编辑/切框/切目标，停掉旧等待且绝不盲写
}

enum class VoicePostAction {
    DIRECT_RAW,
    POLISH,
    TRANSLATE_LEFT,
    TRANSLATE_RIGHT,
    ASK_AI,
}

interface AsrStreamListener {
    fun onPartial(voiceTxnId: Long, captureId: Long, text: String)
    fun onFinal(voiceTxnId: Long, captureId: Long, finalText: String, readyMonotonicMs: Long)
    fun onIncompleteOrFailed(
        voiceTxnId: Long,
        captureId: Long,
        lastPartial: String?,
        reason: String,
    )
}

interface AsrRouterPort {
    /**
     * 音频归属权、热词过滤与回退边界铁律：
     * 1. AsrRouter 必须先解析本次实际生效的 actualScope，再回调 hotwordProvider(actualScope) 按 allowed_flows 过滤热词，
     *    并据此决定 AudioCaptureMode。
     * 2. OFFLINE_SENSEVOICE / CLOUD_ASR：返回 captureMode = IME_PIPE_PCM 与写端 pcmSinkPipe；
     *    :ime 仅在后台线程采集 PCM 写入 pcmSinkPipe（并可选保留单句 PCM 环形缓冲用于松手后批量回退），
     *    收音结束写完尾帧后必须显式 close() pcmSinkPipe 以产生 EOF。
     * 3. SYSTEM_ASR：返回 captureMode = SYSTEM_OWNED_MIC（pcmSinkPipe == null）；
     *    :ime 严禁打开 AudioRecord，确保 Android < 13 / OEM SpeechRecognizer 独占麦克风零争抢。
     * 4. 严禁会话中途从云端 ASR 实时回退至 SystemNativeAsr；松手结束采音后的回退仅允许针对已缓冲 PCM
     *    提交至 Offline SenseVoice 或其他云端批量端点，且必须以回退目标作用域重新调用 hotwordProvider 过滤热词。
     */
    fun startSession(
        sessionId: Long,
        voiceTxnId: Long,
        captureId: Long,
        hotwordProvider: (scope: AsrScopeTag) -> List<String>,
        listener: AsrStreamListener,
    ): AsrSessionHandle

    fun reportDroppedFrames(voiceTxnId: Long, captureId: Long, droppedFramesTotal: Long)
    fun finishAudio(voiceTxnId: Long, captureId: Long, deadlineMs: Long = 3_000L)
    fun cancelSession(voiceTxnId: Long, captureId: Long)

    fun runVoicePostProcess(
        sessionId: Long,
        voiceTxnId: Long,
        action: VoicePostAction,
        targetLangCode: String?,
        finalAsrText: String,
        timeoutMs: Long = 4_000L,
        onSuccess: (voiceTxnId: Long, finalText: String, usedRouteLabel: String) -> Unit,
        onTimeoutOrFail: (voiceTxnId: Long, reason: String) -> Unit,
    )

    fun cancelVoicePostProcess(voiceTxnId: Long)
}
