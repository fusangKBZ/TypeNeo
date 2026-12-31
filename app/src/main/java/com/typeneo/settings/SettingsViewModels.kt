package com.typeneo.settings

import com.typeneo.ai.AsrCapabilityProfile
import com.typeneo.ai.AsrCapabilityResolver
import com.typeneo.ai.ByokGateway
import com.typeneo.ai.XfyunRtasrWebSocketClient
import com.typeneo.ai.gateway.AiGatewayCatalog
import com.typeneo.ai.gateway.AiGatewayRoutingStore
import com.typeneo.ai.gateway.ModelCapability
import com.typeneo.ai.gateway.ModelOption
import com.typeneo.ai.gateway.SceneModelTarget
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.AsrScopeTag
import com.typeneo.contracts.BackupCoordinatorPort
import com.typeneo.contracts.BackupRestoreMode
import com.typeneo.contracts.BackupResult
import com.typeneo.contracts.ByokGatewayPort
import com.typeneo.contracts.EffectiveRouteInfo
import com.typeneo.contracts.HandModePref
import com.typeneo.contracts.KeyboardHeightTier
import com.typeneo.contracts.LayoutPref
import com.typeneo.contracts.PrefStorePort
import com.typeneo.contracts.ProbeErrorKind
import com.typeneo.contracts.ProbeReport
import com.typeneo.contracts.ProviderConfig
import com.typeneo.contracts.RouteBinding
import com.typeneo.contracts.SylRailPolicy
import com.typeneo.contracts.TypeNeoPrefs
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import com.typeneo.dict.DictImportExecutionResult
import com.typeneo.dict.RustPersonalDictRepository
import com.typeneo.worker.DownloadResult
import com.typeneo.worker.ModelDownloader
import com.typeneo.worker.ModelPackKind
import com.typeneo.worker.ModelPackRegistry
import com.typeneo.worker.ModelPackSpec
import java.io.File
import java.util.UUID
import kotlin.math.ceil

// ==================== Navigation ====================

enum class SettingsViewRoute {
    OVERVIEW,
    KEYBOARD_UX,
    KEYBOARD_SKINS,
    APP_SCENES,
    VOICE_AND_MEETING,
    BYOK_GATEWAY,
    PROVIDER_EDITOR,
    DICT_MANAGER,
    PRIVACY_AND_DIAG,
}

enum class VoiceSolutionPreset(
    val id: String,
    val title: String,
    val badge: String,
    val composition: String,
    val summary: String,
    val requiredPackIds: List<String>,
) {
    HYBRID_FLAGSHIP(
        id = "hybrid_flagship",
        title = "极速混合旗舰（推荐）",
        badge = "推荐",
        composition = "本地流式 24 MB + 云端高精度 ASR + 本地声纹 27 MB",
        summary = "说话 ~100 ms 逐字实时显示，松手/停顿由云端大模型精校标点与专业术语。",
        requiredPackIds = listOf("streaming_asr", "speaker"),
    ),
    LOCAL_ALL_IN_ONE(
        id = "local_all_in_one",
        title = "纯本地零上传全能",
        badge = "全离线",
        composition = "本地流式 24 MB + 离线 SenseVoice 228 MB + 本地声纹 27 MB",
        summary = "100% 离线断网可用、语音全程不离机、零 API 费用；适合隐私敏感或无网环境。",
        requiredPackIds = listOf("streaming_asr", "asr", "speaker"),
    ),
    CLOUD_LIGHTWEIGHT(
        id = "cloud_lightweight",
        title = "轻量纯云端（省存储）",
        badge = "零下载",
        composition = "仅云端 ASR（0 MB 必装离线包，可选声纹 27 MB）",
        summary = "最省手机存储与内存；依赖网络与云端 API，说话期间无本地逐字流式预览。",
        requiredPackIds = emptyList(),
    ),
    SYSTEM_BUILTIN(
        id = "system_builtin",
        title = "仅系统内置语音",
        badge = "系统",
        composition = "Android 系统内置语音服务（零下载、零配置）",
        summary = "直接使用系统提供的识别能力，效果与可用性取决于手机厂商系统组件。",
        requiredPackIds = emptyList(),
    ),
}

// ==================== View 1: Overview & Reference Config ====================

data class ReferenceConfigCard(
    val title: String = "体验优先参考配置",
    val corpusGoal: String = "20–30万",
    val modelSizeBlockingThresholdMb: Int? = null, // Explicitly ZERO blocking threshold
    val sizePolicyLabel: String = "无文件大小门槛（TNGM1 不限体积）",
    val frameP99TargetMs: Int = 16,
    val firstPassP95TargetMs: Int = 5,
    val firstPassP99TargetMs: Int = 8,
    val rerankP95TargetMs: Int = 15,
    val rerankP99TargetMs: Int = 25,
)

data class MemoryMonitorSummary(
    val pssMb: Double = 0.0,
    val nativeHeapMb: Double = 0.0,
    val workerRunning: Boolean = false,
    val workerIdleAutoReclaimSec: Int = 180,
)

data class OfflinePackItem(
    val id: String,
    val name: String,
    val sizeLabel: String,
    val downloaded: Boolean = false,
    val downloading: Boolean = false,
    val progressPercent: Int = 0,
    val policyNote: String = "仅用户主动点击下载（严禁静默下载）",
    val roleSummary: String = "",
    val pros: String = "",
    val cons: String = "",
    val bypassedByActiveCloud: Boolean = false,
)

data class OverviewUiState(
    val referenceConfig: ReferenceConfigCard = ReferenceConfigCard(),
    val memorySummary: MemoryMonitorSummary = MemoryMonitorSummary(),
    val zeroSilentDownloadPolicy: Boolean = true,
    val prefs: TypeNeoPrefs = TypeNeoPrefs(),
    val offlinePacks: List<OfflinePackItem> = defaultOfflinePacks(),
    val thinkRouteLabel: String = "未配置",
    val asrActualLabel: String = "未配置",
    val totalDictWords: Int = 0,
    val userUnigramCount: Int = 0,
    val userBigramCount: Int = 0,
    val statusMessage: String? = null,
    val postProcessRouteLabel: String = "未配置",
    val offlineRouteConflictNotice: String? = null,
    val autoFallbackOn: Boolean = false,
    val activeVoiceSolution: VoiceSolutionPreset = VoiceSolutionPreset.SYSTEM_BUILTIN,
    val activeAsrCapability: AsrCapabilityProfile = AsrCapabilityResolver.resolveForBinding(RouteBinding.Unconfigured),
) {
    companion object {
        fun defaultOfflinePacks(): List<OfflinePackItem> = listOf(
            OfflinePackItem(
                id = "asr",
                name = "离线 SenseVoice 语音包",
                sizeLabel = "外置可选包 · 约 228 MB（SenseVoice INT8）",
                downloaded = false,
                policyNote = "内置 HF-Mirror 国内直连 + HuggingFace 双镜像，仅用户主动点击下载（严禁静默下载）",
                roleSummary = "端侧离线语音识别（ASR）",
                pros = "优点：断网/弱网可用、零 API 费用、语音纯本地不离机（高隐私）、无云端排队抖动；内置 HF-Mirror + HuggingFace 双镜像自动切换",
                cons = "缺点：约占 ~228 MB 存储；专业术语、方言、长句与多说话人分离精度弱于云端大模型（如豆包 / 千问 ASR）",
            ),
            OfflinePackItem(
                id = "streaming_asr",
                name = "实时逐字流式包（Zipformer-14M INT8 · 24 MB）",
                sizeLabel = "外置可选包 · 约 24 MB（Zipformer-14M INT8）",
                downloaded = false,
                policyNote = "内置 HF-Mirror 国内直连 + HuggingFace 双镜像，仅用户主动点击下载（严禁静默下载）",
                roleSummary = "提供 ~100ms 逐字实时显示，松手/停顿由 SenseVoice 或云端精校定稿；未下载自动降级 0.6s 滚动预览",
                pros = "优点：仅 ~24 MB、纯本地 CPU 低延迟流式推理，键盘离线/云端语音与会议记录均支持逐字实时显示",
                cons = "缺点：流式初稿不含标点，定稿仍依赖 SenseVoice 或云端 ASR 精校（单装时直接输出流式文本）",
            ),
            OfflinePackItem(
                id = "speaker",
                name = "会议声纹识别包（CAM++）",
                sizeLabel = "外置可选包 · 约 27 MB（3D-Speaker CAM++）",
                downloaded = false,
                policyNote = "内置 HF-Mirror + GitHub + HuggingFace 三镜像，仅用户主动点击下载（严禁静默下载）",
                roleSummary = "会议模式多人声纹分离与性别识别",
                pros = "优点：仅 ~27 MB、纯本地 CPU 推理、大幅提升同音高/多人交替发言的一致性与男女标签准确度",
                cons = "缺点：仅对会议实录模式生效；极短片段（<0.4s）或强烈背景噪音下自动回退至轻量声学特征",
            ),
            OfflinePackItem(
                id = "slm",
                name = "端侧小模型离线包",
                sizeLabel = "外置可选包 · 约 300–500 MB",
                downloaded = false,
                roleSummary = "端侧轻量口语顺句、改写与基础问答（SLM）",
                pros = "优点：无网可用、零 API 费用、文本全程不离机",
                cons = "缺点：占存储与内存较大（空闲 3 分钟自动回收）、推理耗时较长；长文润色与复杂问答能力明显弱于在线大模型（如 DeepSeek / Qwen）",
            ),
        )
    }
}

class OverviewSettingsController(
    private val prefStore: PrefStorePort,
    private val byokGateway: ByokGatewayPort,
    private val dictRepository: PersonalDictRepository,
    private val memoryReader: () -> MemoryMonitorSummary = { MemoryMonitorSummary() },
    private val onWorkerReclaim: () -> Unit = {},
    private val modelPackRegistry: ModelPackRegistry? = null,
    private val modelDownloader: ModelDownloader? = null,
    private val packSpecsById: Map<String, ModelPackSpec> = emptyMap(),
    private val packSpecResolver: ((packId: String) -> ModelPackSpec?)? = null,
    private val onSpeakerPackRemoved: () -> Unit = {},
    private val onStreamingAsrPackRemoved: () -> Unit = {},
    private val aiGatewayRoutingStore: AiGatewayRoutingStore? = null,
) {
    private class DownloadSession(
        val specPackId: String,
        val cancelled: java.util.concurrent.atomic.AtomicBoolean = java.util.concurrent.atomic.AtomicBoolean(false),
    )

    private val stateLock = Any()
    private val activeDownloads = java.util.concurrent.ConcurrentHashMap<String, DownloadSession>()

    private fun resolveSpec(packId: String): ModelPackSpec? =
        packSpecResolver?.invoke(packId) ?: packSpecsById[packId]
    private val _state = MutableStateFlow(buildState(syncPacksFromRegistry(OverviewUiState.defaultOfflinePacks()), null))
    val state: StateFlow<OverviewUiState> = _state.asStateFlow()

    fun refresh() = synchronized(stateLock) {
        val current = _state.value
        val rebuilt = buildState(syncPacksFromRegistry(current.offlinePacks), current.statusMessage)
        val cleanedMessage = if (rebuilt.offlineRouteConflictNotice == null &&
            current.statusMessage?.contains("当前绑定为“仅离线”") == true
        ) {
            null
        } else {
            rebuilt.statusMessage
        }
        _state.value = if (cleanedMessage != rebuilt.statusMessage) {
            rebuilt.copy(statusMessage = cleanedMessage)
        } else {
            rebuilt
        }
    }

    private fun packKindForId(packId: String): ModelPackKind? = when (packId) {
        "asr" -> ModelPackKind.OFFLINE_ASR
        "streaming_asr" -> ModelPackKind.OFFLINE_STREAMING_ASR
        "speaker" -> ModelPackKind.OFFLINE_SPEAKER_ID
        "slm" -> ModelPackKind.OFFLINE_SLM
        else -> null
    }

    private fun syncPacksFromRegistry(packs: List<OfflinePackItem>): List<OfflinePackItem> {
        val reg = modelPackRegistry ?: return packs
        return packs.map { pack ->
            val kind = packKindForId(pack.id) ?: return@map pack
            pack.copy(downloaded = reg.isKindReady(kind))
        }
    }

    private fun matchingOfflineOnlySceneNames(packId: String?): List<String> {
        val scenes = when (packId) {
            "asr" -> listOf(AiScene.ONLINE_ASR to "语音识别")
            "slm" -> listOf(
                AiScene.THINK_REWRITE_ASK to "帮写与问 AI",
                AiScene.VOICE_POST_PROCESS to "语音后处理",
            )
            null -> listOf(
                AiScene.ONLINE_ASR to "语音识别",
                AiScene.THINK_REWRITE_ASK to "帮写与问 AI",
                AiScene.VOICE_POST_PROCESS to "语音后处理",
            )
            else -> emptyList()
        }
        return scenes
            .filter { (scene, _) -> byokGateway.getBinding(scene) == RouteBinding.OfflineOnly }
            .map { it.second }
    }

    private fun buildState(packs: List<OfflinePackItem>, message: String?): OverviewUiState {
        val prefs = prefStore.prefs.value
        val thinkSelected = byokGateway.getBinding(AiScene.THINK_REWRITE_ASK)
        val postSelected = byokGateway.getBinding(AiScene.VOICE_POST_PROCESS)
        val asrSelected = byokGateway.getBinding(AiScene.ONLINE_ASR)

        val thinkRoute = byokGateway.resolveEffectiveRoute(AiScene.THINK_REWRITE_ASK)
        val postRoute = byokGateway.resolveEffectiveRoute(AiScene.VOICE_POST_PROCESS)
        val asrRoute = byokGateway.resolveEffectiveRoute(AiScene.ONLINE_ASR)

        val affectedScenes = listOf(
            Triple("语音识别", asrSelected, asrRoute),
            Triple("帮写与问 AI", thinkSelected, thinkRoute),
            Triple("语音后处理", postSelected, postRoute),
        ).filter { (_, selected, effective) ->
            selected == RouteBinding.OfflineOnly && (!prefs.workerEnabled || !effective.isAvailable)
        }

        val offlineConflictNotice = if (affectedScenes.isNotEmpty()) {
            val names = affectedScenes.joinToString("、") { it.first }
            val reason = if (!prefs.workerEnabled) {
                "独立离线进程已关闭"
            } else {
                val reasons = affectedScenes.mapNotNull { (_, _, eff) -> eff.reason.takeIf { it.isNotBlank() } }.distinct()
                if (reasons.isNotEmpty()) reasons.joinToString("；") else "对应离线包未下载或不可用"
            }
            "注意：$names 当前绑定为“仅离线”，但$reason；请开启独立离线进程并下载对应离线包，或前往「AI 与语音网关」切回在线模型。"
        } else {
            null
        }

        val mem = memoryReader().copy(workerRunning = prefs.workerEnabled)
        val boundProvider = (asrSelected as? RouteBinding.Provider)?.let { route ->
            byokGateway.listProviders().firstOrNull { it.id == route.providerId }
        }
        val asrModelOverride = aiGatewayRoutingStore?.getPrimaryModelOverride(AiScene.ONLINE_ASR)
        val activeCapability = AsrCapabilityResolver.resolveForBinding(
            binding = asrSelected,
            provider = boundProvider,
            modelIdOverride = asrModelOverride,
        )
        val packsWithBypass = packs.map { pack ->
            pack.copy(
                bypassedByActiveCloud = isPackBypassedByCapability(
                    packId = pack.id,
                    cap = activeCapability,
                    asrBinding = asrSelected,
                ),
            )
        }
        return OverviewUiState(
            referenceConfig = ReferenceConfigCard(),
            memorySummary = mem,
            zeroSilentDownloadPolicy = true,
            prefs = prefs,
            offlinePacks = packsWithBypass,
            thinkRouteLabel = thinkRoute.actualLabel,
            asrActualLabel = asrRoute.actualLabel,
            totalDictWords = dictRepository.totalActiveWords(),
            userUnigramCount = dictRepository.unigramCount(),
            userBigramCount = dictRepository.bigramCount(),
            statusMessage = message,
            postProcessRouteLabel = postRoute.actualLabel,
            offlineRouteConflictNotice = offlineConflictNotice,
            autoFallbackOn = prefs.autoFallbackOn,
            activeVoiceSolution = detectActiveVoiceSolution(
                asrBinding = asrSelected,
                streamingReady = packs.firstOrNull { it.id == "streaming_asr" }?.downloaded == true,
                senseVoiceReady = packs.firstOrNull { it.id == "asr" }?.downloaded == true,
                workerEnabled = prefs.workerEnabled,
                activeCapability = activeCapability,
            ),
            activeAsrCapability = activeCapability,
        )
    }

    fun applyVoiceSolutionPreset(
        preset: VoiceSolutionPreset,
        preferredCloudProviderId: String? = null,
    ): String = synchronized(stateLock) {
        val msg = when (preset) {
            VoiceSolutionPreset.HYBRID_FLAGSHIP -> {
                val cloudProviderId = resolveCloudAsrProviderId(preferredCloudProviderId)
                prefStore.update { it.copy(workerEnabled = true) }
                if (cloudProviderId != null) {
                    byokGateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.Provider(cloudProviderId))
                    "已切换为「${preset.title}」（云端识别 + 本地逐字流式/声纹协同）"
                } else {
                    "已启用离线进程；请先配置至少一个云端语音供应商，再补齐 24 MB 流式包。"
                }
            }
            VoiceSolutionPreset.LOCAL_ALL_IN_ONE -> {
                prefStore.update { it.copy(workerEnabled = true) }
                byokGateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.OfflineOnly)
                val readyCount = preset.requiredPackIds.count { id ->
                    _state.value.offlinePacks.firstOrNull { it.id == id }?.downloaded == true
                }
                if (readyCount == preset.requiredPackIds.size) {
                    "已切换为「${preset.title}」，所有离线语音包已就绪！"
                } else {
                    "已切换为「${preset.title}」并绑定仅离线；点击下方「一键补齐缺失模型」即可完成部署。"
                }
            }
            VoiceSolutionPreset.CLOUD_LIGHTWEIGHT -> {
                val cloudProviderId = resolveCloudAsrProviderId(preferredCloudProviderId)
                if (cloudProviderId != null) {
                    byokGateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.Provider(cloudProviderId))
                    "已切换为「${preset.title}」（不依赖本地流式/离线包，最省空间）"
                } else {
                    "请前往「AI 助手与云端网关」配置至少一个云端 ASR 供应商。"
                }
            }
            VoiceSolutionPreset.SYSTEM_BUILTIN -> {
                byokGateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.SystemNativeAsr)
                "已切换为「${preset.title}」（零下载、零云端费用）"
            }
        }
        _state.value = buildState(syncPacksFromRegistry(_state.value.offlinePacks), msg)
        msg
    }

    private fun resolveCloudAsrProviderId(preferredId: String?): String? {
        val providers = byokGateway.listProviders()
        val configuredAsr = providers.filter {
            !it.credRef.isNullOrBlank() && !it.asrModelId.isNullOrBlank()
        }
        if (configuredAsr.isEmpty()) return null
        if (!preferredId.isNullOrBlank()) {
            configuredAsr.firstOrNull { it.id == preferredId }?.let { return it.id }
        }
        val current = byokGateway.getBinding(AiScene.ONLINE_ASR)
        if (current is RouteBinding.Provider) {
            configuredAsr.firstOrNull { it.id == current.providerId }?.let { return it.id }
        }
        return configuredAsr.first().id
    }

    companion object {
        fun requiredPackIdsFor(preset: VoiceSolutionPreset): List<String> = preset.requiredPackIds

        fun missingPackIdsFor(
            preset: VoiceSolutionPreset,
            packs: List<OfflinePackItem>,
            activeCapability: AsrCapabilityProfile? = null,
        ): List<String> {
            val required = if (activeCapability != null &&
                activeCapability.protocol != com.typeneo.ai.AsrTransportProtocol.OFFLINE_SENSEVOICE &&
                activeCapability.protocol != com.typeneo.ai.AsrTransportProtocol.SYSTEM_NATIVE &&
                (preset == VoiceSolutionPreset.HYBRID_FLAGSHIP || preset == VoiceSolutionPreset.CLOUD_LIGHTWEIGHT)
            ) {
                AsrCapabilityResolver.requiredLocalPackIds(activeCapability, forOfflineOnly = false)
            } else {
                preset.requiredPackIds
            }
            return required.filter { reqId ->
                packs.firstOrNull { it.id == reqId }?.downloaded != true
            }
        }

        fun approxPackSizeMb(packId: String): Int = when (packId) {
            "streaming_asr" -> 24
            "speaker" -> 27
            "asr" -> 228
            "slm" -> 400
            else -> 0
        }

        fun isPackBypassedByCapability(
            packId: String,
            cap: AsrCapabilityProfile,
            asrBinding: RouteBinding,
        ): Boolean {
            if (asrBinding !is RouteBinding.Provider) return false
            return when (packId) {
                "streaming_asr" -> !cap.needsLocalStreamingPreview
                "speaker" -> !cap.needsLocalSpeakerDiarization
                else -> false
            }
        }

        fun detectActiveVoiceSolution(
            asrBinding: RouteBinding,
            streamingReady: Boolean,
            senseVoiceReady: Boolean,
            workerEnabled: Boolean,
            activeCapability: AsrCapabilityProfile? = null,
        ): VoiceSolutionPreset = when (asrBinding) {
            is RouteBinding.OfflineOnly -> VoiceSolutionPreset.LOCAL_ALL_IN_ONE
            is RouteBinding.SystemNativeAsr -> VoiceSolutionPreset.SYSTEM_BUILTIN
            is RouteBinding.Provider -> if (activeCapability?.supportsNativeStreaming == true ||
                (streamingReady && workerEnabled)
            ) {
                VoiceSolutionPreset.HYBRID_FLAGSHIP
            } else {
                VoiceSolutionPreset.CLOUD_LIGHTWEIGHT
            }
            RouteBinding.Unconfigured -> if (senseVoiceReady && workerEnabled) {
                VoiceSolutionPreset.LOCAL_ALL_IN_ONE
            } else {
                VoiceSolutionPreset.SYSTEM_BUILTIN
            }
        }
    }

    private fun updatePrefs(message: String? = null, transform: (TypeNeoPrefs) -> TypeNeoPrefs) = synchronized(stateLock) {
        prefStore.update(transform)
        _state.value = buildState(_state.value.offlinePacks, message)
    }

    fun setLayout(layout: LayoutPref) = updatePrefs { it.copy(layout = layout) }
    fun setSuffixSuggestOn(enabled: Boolean) = updatePrefs { it.copy(suffixSuggestOn = enabled) }
    fun setAutoCapsOn(enabled: Boolean) = updatePrefs { it.copy(autoCapsOn = enabled) }
    fun setTouchCalibOn(enabled: Boolean) = updatePrefs { it.copy(touchCalibOn = enabled) }
    fun setEnWhitelistOn(enabled: Boolean) = updatePrefs { it.copy(enWhitelistOn = enabled) }
    fun setNeuralRerankOn(enabled: Boolean) = updatePrefs { it.copy(neuralRerankOn = enabled) }
    fun setSylRailPolicy(policy: SylRailPolicy) = updatePrefs { it.copy(sylRailPolicy = policy) }
    fun setOptionalEmailRedactionOn(enabled: Boolean) = updatePrefs { it.copy(optionalEmailRedactionOn = enabled) }
    fun setWorkerEnabled(enabled: Boolean) {
        val affected = if (!enabled) matchingOfflineOnlySceneNames(null) else emptyList()
        val msg = when {
            enabled -> "已启用 :ai_worker 独立进程"
            affected.isNotEmpty() ->
                "已关闭 :ai_worker；注意：${affected.joinToString("、")} 当前绑定为“仅离线”，现已不可用，请重新开启或前往「AI 与语音网关」切回在线模型。"
            else -> "已关闭 :ai_worker（打字主路径不受影响）"
        }
        updatePrefs(msg) { it.copy(workerEnabled = enabled) }
    }

    fun reclaimWorkerNow() = synchronized(stateLock) {
        onWorkerReclaim()
        val affected = matchingOfflineOnlySceneNames(null)
        val msg = if (affected.isNotEmpty()) {
            ":ai_worker 已释放回收（打字零中断）；注意：${affected.joinToString("、")} 当前绑定为“仅离线”，现已不可用，请重新开启或前往「AI 与语音网关」切回在线模型。"
        } else {
            ":ai_worker 已释放回收（打字零中断）"
        }
        prefStore.update { it.copy(workerEnabled = false) }
        _state.value = buildState(_state.value.offlinePacks, msg)
    }

    fun setDarkMode(enabled: Boolean) = updatePrefs { it.copy(darkMode = enabled) }
    fun setFloatCapsuleOn(enabled: Boolean) = updatePrefs { it.copy(floatCapsuleOn = enabled) }
    fun setHeightTier(tier: KeyboardHeightTier) = updatePrefs { it.copy(heightTier = tier) }
    fun setOpacity(opacity: Float) = updatePrefs { it.copy(opacity = opacity.coerceIn(0.6f, 1.0f)) }
    fun setKeyFontScale(scale: Float) = updatePrefs { it.copy(keyFontScale = scale.coerceIn(0.8f, 1.3f)) }
    fun setHandMode(mode: HandModePref) = updatePrefs { it.copy(handMode = mode) }
    fun setSoundOn(enabled: Boolean) = updatePrefs { it.copy(soundOn = enabled) }
    fun setVibrateOn(enabled: Boolean) = updatePrefs { it.copy(vibrateOn = enabled) }

    /**
     * Enforces zero-silent-download policy: downloads cannot start unless explicitly triggered
     * by a user gesture (`userInitiated = true`).
     *
     * When backed by a real [ModelPackRegistry], refuses to fake a stuck `10%` progress bar if
     * no remote mirror [ModelPackSpec] is configured.
     */
    fun requestOfflinePackDownload(packId: String, userInitiated: Boolean): Boolean = synchronized(stateLock) {
        if (!userInitiated) {
            _state.value = buildState(
                _state.value.offlinePacks,
                "已拦截静默下载：仅允许用户主动点击下载",
            )
            return false
        }
        if (modelPackRegistry != null) {
            val spec = resolveSpec(packId)
            if (spec == null || modelDownloader == null) {
                _state.value = buildState(
                    syncPacksFromRegistry(_state.value.offlinePacks),
                    "离线包远端镜像暂未配置，可先使用 BYOK 在线或系统语音；配置镜像后支持主动下载",
                )
                return false
            }
            if (activeDownloads.containsKey(packId) || modelDownloader.isDownloading(spec.packId)) {
                _state.value = buildState(
                    _state.value.offlinePacks,
                    "正在处理上一次下载请求，请稍后再试",
                )
                return false
            }
            val packs = _state.value.offlinePacks.map { pack ->
                if (pack.id == packId && !pack.downloaded) {
                    pack.copy(downloading = true, progressPercent = 0)
                } else {
                    pack
                }
            }
            _state.value = buildState(packs, "已由用户发起下载：$packId")
            return true
        }
        val packs = _state.value.offlinePacks.map { pack ->
            if (pack.id == packId && !pack.downloaded) {
                pack.copy(downloading = true, progressPercent = 10)
            } else {
                pack
            }
        }
        _state.value = buildState(packs, "已由用户发起下载：$packId")
        return true
    }

    /**
     * Cancels an active offline pack download and resets its progress UI state.
     */
    fun cancelOfflinePackDownload(packId: String) {
        val session = activeDownloads[packId]
        session?.cancelled?.set(true)
        val targetPackId = session?.specPackId ?: resolveSpec(packId)?.packId ?: packId
        val cancelled = modelDownloader?.cancel(targetPackId) ?: false
        if (!cancelled && targetPackId != packId) {
            modelDownloader?.cancel(packId)
        }
        synchronized(stateLock) {
            val packs = syncPacksFromRegistry(_state.value.offlinePacks).map { pack ->
                if (pack.id == packId) {
                    pack.copy(downloading = false, progressPercent = 0)
                } else {
                    pack
                }
            }
            _state.value = buildState(packs, "已取消下载：$packId")
        }
    }

    /**
     * Executes a real streaming download via [ModelDownloader] when a [ModelPackSpec] is configured.
     */
    fun downloadOfflinePack(packId: String, userInitiated: Boolean): DownloadResult {
        if (!userInitiated) {
            return DownloadResult.Failed(packId, "已拦截静默下载")
        }
        val spec = resolveSpec(packId)
        val downloader = modelDownloader
        val registry = modelPackRegistry
        if (spec == null || downloader == null || registry == null) {
            val msg = "离线包远端镜像暂未配置，可先使用 BYOK 在线或系统语音；配置镜像后支持主动下载"
            synchronized(stateLock) {
                _state.value = buildState(syncPacksFromRegistry(_state.value.offlinePacks), msg)
            }
            return DownloadResult.Failed(packId, msg)
        }
        val session = DownloadSession(specPackId = spec.packId)
        if (activeDownloads.putIfAbsent(packId, session) != null) {
            return DownloadResult.Failed(packId, "DOWNLOAD_ALREADY_IN_PROGRESS")
        }
        var lastReportedPct = -1
        val result = try {
            downloader.downloadPack(spec, userInitiated = true) { _, done, total ->
                if (session.cancelled.get()) return@downloadPack
                val pct = if (total > 0L) ((done * 100L) / total).toInt().coerceIn(0, 99) else 0
                if (pct != lastReportedPct && (lastReportedPct < 0 || pct - lastReportedPct >= 1)) {
                    lastReportedPct = pct
                    synchronized(stateLock) {
                        if (session.cancelled.get() || activeDownloads[packId] !== session) {
                            return@synchronized
                        }
                        val updated = _state.value.offlinePacks.map { pack ->
                            if (pack.id == packId) pack.copy(downloading = true, progressPercent = pct) else pack
                        }
                        _state.value = buildState(updated, _state.value.statusMessage)
                    }
                }
            }
        } finally {
            activeDownloads.remove(packId, session)
        }
        val autoEnabledWorker = if (
            result is DownloadResult.Success &&
            (packId == "asr" || packId == "slm") &&
            !prefStore.prefs.value.workerEnabled
        ) {
            prefStore.update { it.copy(workerEnabled = true) }
            true
        } else {
            false
        }
        val msg = when (result) {
            is DownloadResult.Success -> if (autoEnabledWorker) {
                "离线包已就绪：$packId（已自动开启独立离线进程）"
            } else {
                "离线包已就绪：$packId"
            }
            is DownloadResult.Cancelled -> "已取消下载：$packId"
            is DownloadResult.Failed -> "下载失败：${result.reason}"
        }
        synchronized(stateLock) {
            if (!activeDownloads.containsKey(packId)) {
                val finalPacks = syncPacksFromRegistry(_state.value.offlinePacks).map { pack ->
                    if (pack.id == packId) {
                        pack.copy(
                            downloading = false,
                            progressPercent = if (result is DownloadResult.Success) 100 else 0,
                        )
                    } else {
                        pack
                    }
                }
                _state.value = buildState(finalPacks, msg)
            }
        }
        return result
    }

    fun removeOfflinePack(packId: String) = synchronized(stateLock) {
        val reg = modelPackRegistry
        val kind = packKindForId(packId)
        if (reg != null && kind != null) {
            reg.deletePacksByKind(kind)
        }
        if (packId == "speaker") {
            onSpeakerPackRemoved()
        }
        if (packId == "streaming_asr") {
            onStreamingAsrPackRemoved()
        }
        val packs = syncPacksFromRegistry(_state.value.offlinePacks).map { pack ->
            if (pack.id == packId) {
                pack.copy(downloaded = false, downloading = false, progressPercent = 0)
            } else {
                pack
            }
        }
        val affected = matchingOfflineOnlySceneNames(packId)
        val msg = if (affected.isNotEmpty()) {
            "已移除离线包：$packId；注意：${affected.joinToString("、")} 当前绑定为“仅离线”，现已不可用，请重新下载或前往「AI 与语音网关」切回在线模型。"
        } else {
            "已移除离线包：$packId"
        }
        _state.value = buildState(packs, msg)
    }

    fun clearStatusMessage() = synchronized(stateLock) {
        _state.value = _state.value.copy(statusMessage = null)
    }
}

// ==================== View 2: BYOK & Online ASR Gateway ====================

data class SceneRouteDisplay(
    val scene: AiScene,
    val title: String,
    val selectedBinding: RouteBinding,
    val selectedLabel: String,
    val actualLabel: String,
    val actualScope: AsrScopeTag?,
    val reason: String,
    val isAvailable: Boolean,
    val isFallbackActive: Boolean,
    val offlineUnavailableNotice: String?,
    val primaryModelId: String = "",
    val fallbackProviderId: String? = null,
    val fallbackLabel: String = "无",
    val fallbackModelId: String = "",
)

data class ProviderSummaryItem(
    val config: ProviderConfig,
    val hasCredential: Boolean,
    val boundScenes: List<AiScene>,
    val latestProbe: ProbeReport?,
)

data class ByokGatewayUiState(
    val sceneRoutes: List<SceneRouteDisplay> = emptyList(),
    val autoFallbackOn: Boolean = false,
    val providers: List<ProviderSummaryItem> = emptyList(),
    val isBatchProbing: Boolean = false,
    val statusMessage: String? = null,
    val askAiEffort: String = "low",
    val cachedModelCounts: Map<String, Int> = emptyMap(),
    val offlineAsrDownloaded: Boolean = false,
    val offlineSlmDownloaded: Boolean = false,
    val workerEnabled: Boolean = false,
)

class ByokGatewayController(
    private val prefStore: PrefStorePort,
    private val byokGateway: ByokGatewayPort,
    private val routingStore: AiGatewayRoutingStore = AiGatewayRoutingStore(),
    private val modelPackRegistry: ModelPackRegistry? = null,
) {
    private val latestProbes = mutableMapOf<String, ProbeReport>()
    private val _state = MutableStateFlow(buildState(isBatchProbing = false, message = null))
    val state: StateFlow<ByokGatewayUiState> = _state.asStateFlow()

    fun refresh() {
        _state.value = buildState(isBatchProbing = false, message = _state.value.statusMessage)
    }

    fun bindScene(scene: AiScene, binding: RouteBinding) {
        val previous = byokGateway.getBinding(scene)
        if (previous != binding) {
            routingStore.setPrimaryModelOverride(scene, null)
        }
        byokGateway.bindScene(scene, binding)
        if (binding == RouteBinding.OfflineOnly) {
            val requiredKind = if (scene == AiScene.ONLINE_ASR) {
                ModelPackKind.OFFLINE_ASR
            } else {
                ModelPackKind.OFFLINE_SLM
            }
            if (modelPackRegistry?.isKindReady(requiredKind) == true && !prefStore.prefs.value.workerEnabled) {
                prefStore.update { it.copy(workerEnabled = true) }
            }
        }
        val info = byokGateway.resolveEffectiveRoute(scene)
        val msg = if (binding == RouteBinding.OfflineOnly && !info.isAvailable) {
            "纯离线模式不可用：${info.reason}"
        } else {
            "${sceneTitle(scene)} 已绑定为 ${bindingLabel(binding)}"
        }
        _state.value = buildState(isBatchProbing = false, message = msg)
    }

    fun unbindScene(scene: AiScene) {
        routingStore.setPrimaryModelOverride(scene, null)
        byokGateway.unbindScene(scene)
        _state.value = buildState(isBatchProbing = false, message = "${sceneTitle(scene)} 已解绑为「未配置」（绝不静默回落）")
    }

    fun setPrimaryModel(scene: AiScene, modelId: String) {
        val cleaned = modelId.trim()
        routingStore.setPrimaryModelOverride(scene, cleaned.ifEmpty { null })
        _state.value = buildState(
            isBatchProbing = false,
            message = "${sceneTitle(scene)} 主模型已切换为 $cleaned",
        )
    }

    fun setFallback(scene: AiScene, providerId: String?, modelId: String?) {
        if (providerId.isNullOrBlank()) {
            routingStore.setFallback(scene, null)
            _state.value = buildState(
                isBatchProbing = false,
                message = "${sceneTitle(scene)} 已关闭兜底引擎",
            )
            return
        }
        if (providerId == AiGatewayRoutingStore.OFFLINE_ASR_FALLBACK_PROVIDER_ID) {
            if (scene != AiScene.ONLINE_ASR) {
                _state.value = buildState(
                    isBatchProbing = false,
                    message = "${sceneTitle(scene)} 不支持使用离线 SenseVoice 作为兜底引擎",
                )
                return
            }
            routingStore.setFallback(
                scene,
                SceneModelTarget(
                    AiGatewayRoutingStore.OFFLINE_ASR_FALLBACK_PROVIDER_ID,
                    AiGatewayRoutingStore.OFFLINE_ASR_MODEL_LABEL,
                ),
            )
            if (modelPackRegistry?.isKindReady(ModelPackKind.OFFLINE_ASR) == true &&
                !prefStore.prefs.value.workerEnabled
            ) {
                prefStore.update { it.copy(workerEnabled = true) }
            }
            _state.value = buildState(
                isBatchProbing = false,
                message = "语音识别兜底引擎已设为 离线 SenseVoice（${AiGatewayRoutingStore.OFFLINE_ASR_MODEL_LABEL}）",
            )
            return
        }
        val provider = byokGateway.listProviders().firstOrNull { it.id == providerId }
        val resolvedModel = modelId?.trim()?.takeIf { it.isNotEmpty() }
            ?: if (scene == AiScene.ONLINE_ASR) {
                provider?.asrModelId.orEmpty()
            } else {
                provider?.chatModelId.orEmpty()
            }
        routingStore.setFallback(scene, SceneModelTarget(providerId, resolvedModel))
        val pName = provider?.name ?: providerId
        _state.value = buildState(
            isBatchProbing = false,
            message = "${sceneTitle(scene)} 兜底引擎已设为 $pName${if (resolvedModel.isNotBlank()) " ($resolvedModel)" else ""}",
        )
    }

    fun setAskAiEffort(effort: String) {
        routingStore.setAskAiEffort(effort)
        _state.value = buildState(
            isBatchProbing = false,
            message = "Ask AI 思考深度已设为 ${routingStore.askAiEffort()}",
        )
    }

    fun applyRecommendedRouting() {
        routingStore.applyRecommendedRouting(byokGateway)
        _state.value = buildState(
            isBatchProbing = false,
            message = "已应用推荐路由（未改动现有 API Key）",
        )
    }

    fun availableModelsFor(providerId: String, scene: AiScene): List<ModelOption> {
        val cap = if (scene == AiScene.ONLINE_ASR) ModelCapability.ASR else ModelCapability.CHAT
        val list = routingStore.getAvailableModels(providerId, cap).toMutableList()
        val cfg = byokGateway.listProviders().firstOrNull { it.id == providerId }
        val defaultId = if (cap == ModelCapability.ASR) cfg?.asrModelId.orEmpty() else cfg?.chatModelId.orEmpty()
        if (defaultId.isNotBlank() && list.none { it.id == defaultId }) {
            list.add(
                0,
                ModelOption(
                    id = defaultId,
                    displayName = defaultId,
                    providerId = providerId,
                    capability = cap,
                    thinkingPolicy = AiGatewayCatalog.inferThinkingPolicy(providerId, defaultId),
                ),
            )
        }
        return list
    }

    fun setAutoFallbackOn(enabled: Boolean) {
        prefStore.update { it.copy(autoFallbackOn = enabled) }
        _state.value = buildState(
            isBatchProbing = false,
            message = if (enabled) "已开启自动回退（OfflineOnly 仍严禁越界）" else "已关闭自动回退",
        )
    }

    fun recordProbeResult(providerId: String, report: ProbeReport) {
        latestProbes[providerId] = report
        refresh()
    }

    suspend fun probeAllConfigured(): Map<String, ProbeReport> {
        _state.value = buildState(isBatchProbing = true, message = "正在分项探测已配置供应商…")
        val providers = byokGateway.listProviders().filter { !it.credRef.isNullOrBlank() }
        val results = linkedMapOf<String, ProbeReport>()
        for (provider in providers) {
            val report = if (provider.requiresEndpointReauth) {
                ProbeReport(
                    chatOk = false,
                    streamTtftMs = null,
                    tokPerSec = null,
                    asrCapable = !provider.asrModelId.isNullOrBlank(),
                    errorKind = ProbeErrorKind.ENDPOINT_REAUTH_REQUIRED,
                    detail = "Base URL 已变更，请进入供应商编辑页完成重新授权后再测速",
                )
            } else {
                byokGateway.probeProvider(provider.id)
            }
            latestProbes[provider.id] = report
            results[provider.id] = report
        }
        val msg = if (results.isEmpty()) {
            "暂无已配置凭据的供应商"
        } else {
            val okCount = results.values.count { it.chatOk }
            "批量探测完成：$okCount/${results.size} 连通"
        }
        _state.value = buildState(isBatchProbing = false, message = msg)
        return results
    }

    fun clearStatusMessage() {
        _state.value = _state.value.copy(statusMessage = null)
    }

    private fun buildState(isBatchProbing: Boolean, message: String?): ByokGatewayUiState {
        val providerList = byokGateway.listProviders()
            .sortedWith(compareBy({ AiGatewayCatalog.priorityOrderFor(it.id) }, { it.name }))
        val providerMap = providerList.associateBy { it.id }
        val providerNames = providerList.associate { it.id to it.name }
        val autoFallback = prefStore.prefs.value.autoFallbackOn
        val offlineAsrDownloaded = modelPackRegistry?.isKindReady(ModelPackKind.OFFLINE_ASR) == true
        val offlineSlmDownloaded = modelPackRegistry?.isKindReady(ModelPackKind.OFFLINE_SLM) == true
        val workerEnabled = prefStore.prefs.value.workerEnabled

        val routes = AiScene.entries.map { scene ->
            val effective: EffectiveRouteInfo = byokGateway.resolveEffectiveRoute(scene)
            val selectedLabel = bindingLabel(effective.selected, providerNames)
            val offlineUnavailable = if (effective.selected == RouteBinding.OfflineOnly && !effective.isAvailable) {
                "纯离线不可用：${effective.reason}"
            } else {
                null
            }
            val fallbackActive = effective.selected is RouteBinding.Provider &&
                effective.isAvailable &&
                effective.actualLabel != selectedLabel &&
                !effective.actualLabel.equals(selectedLabel, ignoreCase = true)

            val primaryModelId = when {
                scene == AiScene.ONLINE_ASR && effective.selected == RouteBinding.OfflineOnly && offlineAsrDownloaded ->
                    AiGatewayRoutingStore.OFFLINE_ASR_MODEL_LABEL
                effective.selected is RouteBinding.Provider -> {
                    val sel = effective.selected as RouteBinding.Provider
                    val cfg = providerMap[sel.providerId]
                    if (cfg != null) routingStore.resolvePrimaryModel(scene, cfg) else ""
                }
                else -> ""
            }
            val fb = routingStore.getFallback(scene)
            val isOfflineAsrFb = scene == AiScene.ONLINE_ASR && AiGatewayRoutingStore.isOfflineAsrFallback(fb)
            val fbLabel = when {
                isOfflineAsrFb -> if (offlineAsrDownloaded) "离线 SenseVoice（端侧已下载）" else "离线 SenseVoice（未下载）"
                fb != null -> providerNames[fb.providerId] ?: fb.providerId
                else -> "无"
            }
            val fbModel = if (isOfflineAsrFb) {
                AiGatewayRoutingStore.OFFLINE_ASR_MODEL_LABEL
            } else {
                fb?.modelId.orEmpty()
            }

            SceneRouteDisplay(
                scene = scene,
                title = sceneTitle(scene),
                selectedBinding = effective.selected,
                selectedLabel = selectedLabel,
                actualLabel = effective.actualLabel,
                actualScope = effective.actualScope,
                reason = effective.reason,
                isAvailable = effective.isAvailable,
                isFallbackActive = fallbackActive,
                offlineUnavailableNotice = offlineUnavailable,
                primaryModelId = primaryModelId,
                fallbackProviderId = fb?.providerId,
                fallbackLabel = fbLabel,
                fallbackModelId = fbModel,
            )
        }

        val summaries = providerList.map { cfg ->
            val bound = AiScene.entries.filter { scene ->
                byokGateway.getBinding(scene) == RouteBinding.Provider(cfg.id)
            }
            ProviderSummaryItem(
                config = cfg,
                hasCredential = !cfg.credRef.isNullOrBlank(),
                boundScenes = bound,
                latestProbe = latestProbes[cfg.id],
            )
        }

        val cachedCounts = providerList.associate { cfg ->
            cfg.id to routingStore.cachedModelCount(cfg.id)
        }

        return ByokGatewayUiState(
            sceneRoutes = routes,
            autoFallbackOn = autoFallback,
            providers = summaries,
            isBatchProbing = isBatchProbing,
            statusMessage = message,
            askAiEffort = routingStore.askAiEffort(),
            cachedModelCounts = cachedCounts,
            offlineAsrDownloaded = offlineAsrDownloaded,
            offlineSlmDownloaded = offlineSlmDownloaded,
            workerEnabled = workerEnabled,
        )
    }

    companion object {
        fun sceneTitle(scene: AiScene): String = when (scene) {
            AiScene.THINK_REWRITE_ASK -> "帮写 / 改写 / 问 AI"
            AiScene.VOICE_POST_PROCESS -> "语音顺句 / 5气泡直译"
            AiScene.ONLINE_ASR -> "在线 / 离线语音识别 (ASR)"
        }

        fun bindingLabel(binding: RouteBinding, providerNames: Map<String, String> = emptyMap()): String =
            when (binding) {
                RouteBinding.Unconfigured -> "未配置"
                RouteBinding.OfflineOnly -> "仅离线 (OfflineOnly)"
                RouteBinding.SystemNativeAsr -> "系统原生 ASR"
                is RouteBinding.Provider -> providerNames[binding.providerId] ?: binding.providerId
            }
    }
}

// ==================== View 3: Provider Editor & Probe Card ====================

enum class PendingReauthAction {
    PROBE,
    SAVE,
}

data class EndpointReauthDialogState(
    val providerId: String,
    val oldBaseUrl: String,
    val newBaseUrl: String,
    val pendingAction: PendingReauthAction,
    val message: String,
)

data class ProbeReportCardState(
    val chatOk: Boolean,
    val streamTtftMs: Long?,
    val tokPerSec: Double?,
    val asrCapable: Boolean,
    val errorKind: ProbeErrorKind,
    val detail: String,
) {
    companion object {
        fun fromReport(report: ProbeReport): ProbeReportCardState = ProbeReportCardState(
            chatOk = report.chatOk,
            streamTtftMs = report.streamTtftMs,
            tokPerSec = report.tokPerSec,
            asrCapable = report.asrCapable,
            errorKind = report.errorKind,
            detail = report.detail,
        )
    }
}

sealed interface ProbeActionOutcome {
    data class Completed(val report: ProbeReportCardState) : ProbeActionOutcome
    data class ReauthRequired(val dialog: EndpointReauthDialogState) : ProbeActionOutcome
    data class ValidationError(val message: String) : ProbeActionOutcome
}

sealed interface SaveActionOutcome {
    data class Saved(val providerId: String) : SaveActionOutcome
    data class ReauthRequired(val dialog: EndpointReauthDialogState) : SaveActionOutcome
    data class ValidationError(val message: String) : SaveActionOutcome
}

data class ProviderEditorUiState(
    val providerId: String = "",
    val isNew: Boolean = true,
    val isBuiltinPreset: Boolean = false,
    val name: String = "",
    val defaultBaseUrl: String = "",
    val originalBaseUrl: String = "",
    val authorizedBaseUrl: String? = null,
    val baseUrl: String = "",
    val existingCredRef: String? = null,
    val apiKeyDraft: String = "",
    val clearStoredKeyRequested: Boolean = false,
    val chatModelId: String = "",
    val asrModelId: String = "",
    val presetModels: List<String> = emptyList(),
    val bindThink: Boolean = false,
    val bindVoice: Boolean = false,
    val bindAsr: Boolean = false,
    val isProbing: Boolean = false,
    val isFetchingModels: Boolean = false,
    val availableModels: List<ModelOption> = emptyList(),
    val supportsModelFetch: Boolean = false,
    val reauthDialog: EndpointReauthDialogState? = null,
    val probeReport: ProbeReportCardState? = null,
    val statusMessage: String? = null,
) {
    val hasCredentialOrDraft: Boolean
        get() = apiKeyDraft.isNotBlank() || (!existingCredRef.isNullOrBlank() && !clearStoredKeyRequested)

    val isPureAsrProvider: Boolean
        get() = providerId == "doubao_asr" ||
            providerId == "xfyun_asr" || (
                isBuiltinPreset &&
                    AiGatewayCatalog.chatPresetIdsFor(providerId).isEmpty() &&
                    AiGatewayCatalog.asrPresetIdsFor(providerId).isNotEmpty()
                )

    /**
     * Security invariant: modifying `baseUrl` on an existing credentialed provider ALWAYS
     * requires explicit user re-authorization before both probe AND save.
     */
    val requiresEndpointReauth: Boolean
        get() {
            if (isNew || !hasCredentialOrDraft) return false
            val currentNorm = normalizeBaseUrl(baseUrl)
            val authNorm = authorizedBaseUrl?.let(::normalizeBaseUrl) ?: normalizeBaseUrl(originalBaseUrl)
            return currentNorm != authNorm
        }

    companion object {
        fun normalizeBaseUrl(url: String): String = url.trim().trimEnd('/')
    }
}

class ProviderEditorController(
    private val byokGateway: ByokGatewayPort,
    private val onProbeRecorded: (providerId: String, report: ProbeReport) -> Unit = { _, _ -> },
    private val idGenerator: () -> String = { "custom_${UUID.randomUUID().toString().take(8)}" },
    private val routingStore: AiGatewayRoutingStore = AiGatewayRoutingStore(),
) {
    private val _state = MutableStateFlow(ProviderEditorUiState())
    val state: StateFlow<ProviderEditorUiState> = _state.asStateFlow()

    fun openNewCustomProvider() {
        _state.value = ProviderEditorUiState(
            providerId = idGenerator(),
            isNew = true,
            isBuiltinPreset = false,
            name = "",
            defaultBaseUrl = "",
            originalBaseUrl = "",
            authorizedBaseUrl = null,
            baseUrl = "",
            existingCredRef = null,
            apiKeyDraft = "",
            clearStoredKeyRequested = false,
            chatModelId = "",
            asrModelId = "",
            presetModels = emptyList(),
            bindThink = false,
            bindVoice = false,
            bindAsr = false,
            availableModels = emptyList(),
            supportsModelFetch = true,
            reauthDialog = null,
            probeReport = null,
            statusMessage = null,
        )
    }

    fun openProvider(providerId: String) {
        val existing = byokGateway.listProviders().firstOrNull { it.id == providerId }
        if (existing == null) {
            openNewCustomProvider()
            return
        }
        val target = RouteBinding.Provider(existing.id)
        val availModels = routingStore.getAvailableModels(existing.id)
        _state.value = ProviderEditorUiState(
            providerId = existing.id,
            isNew = false,
            isBuiltinPreset = existing.isBuiltinPreset,
            name = existing.name,
            defaultBaseUrl = if (existing.isBuiltinPreset) existing.baseUrl else "",
            originalBaseUrl = existing.baseUrl,
            authorizedBaseUrl = existing.authorizedBaseUrl,
            baseUrl = existing.baseUrl,
            existingCredRef = existing.credRef,
            apiKeyDraft = "",
            clearStoredKeyRequested = false,
            chatModelId = existing.chatModelId,
            asrModelId = existing.asrModelId.orEmpty(),
            presetModels = existing.presetModels,
            bindThink = byokGateway.getBinding(AiScene.THINK_REWRITE_ASK) == target,
            bindVoice = byokGateway.getBinding(AiScene.VOICE_POST_PROCESS) == target,
            bindAsr = byokGateway.getBinding(AiScene.ONLINE_ASR) == target,
            availableModels = availModels,
            supportsModelFetch = AiGatewayCatalog.modelsPathFor(existing.id) != null,
            reauthDialog = null,
            probeReport = null,
            statusMessage = null,
        )
    }

    fun updateName(value: String) {
        _state.value = _state.value.copy(name = value)
    }

    fun updateApiKeyDraft(value: String) {
        _state.value = _state.value.copy(apiKeyDraft = value, clearStoredKeyRequested = false)
    }

    fun requestClearStoredKey() {
        _state.value = _state.value.copy(apiKeyDraft = "", clearStoredKeyRequested = true)
    }

    fun updateChatModelId(value: String) {
        _state.value = _state.value.copy(chatModelId = value)
    }

    fun updateAsrModelId(value: String) {
        _state.value = _state.value.copy(asrModelId = value)
    }

    fun updateBaseUrl(value: String) {
        _state.value = _state.value.copy(baseUrl = value)
    }

    fun resetDefaultBaseUrl() {
        val def = _state.value.defaultBaseUrl
        if (def.isNotBlank()) {
            _state.value = _state.value.copy(baseUrl = def)
        }
    }

    fun setBindThink(bound: Boolean) {
        _state.value = _state.value.copy(bindThink = bound)
    }

    fun setBindVoice(bound: Boolean) {
        _state.value = _state.value.copy(bindVoice = bound)
    }

    fun setBindAsr(bound: Boolean) {
        _state.value = _state.value.copy(bindAsr = bound)
    }

    fun dismissEndpointReauth() {
        _state.value = _state.value.copy(
            reauthDialog = null,
            statusMessage = "已取消地址变更授权：测速与保存仍处于锁定状态",
        )
    }

    private fun validateCredentialDraft(cur: ProviderEditorUiState): String? {
        if (cur.providerId == "xfyun_asr" && !cur.clearStoredKeyRequested && cur.apiKeyDraft.isNotBlank()) {
            if (XfyunRtasrWebSocketClient.parseCredentials(cur.apiKeyDraft) == null) {
                return "讯飞实时转写需完整填写 APPID、APIKey (accessKeyId)、APISecret (accessKeySecret) 三项（或全部留空以保留已保存凭据）"
            }
        }
        return null
    }

    suspend fun requestProbe(): ProbeActionOutcome {
        val cur = _state.value
        val normUrl = ProviderEditorUiState.normalizeBaseUrl(cur.baseUrl)
        if (normUrl.isBlank()) {
            val msg = "请先填写有效的 Base URL"
            _state.value = cur.copy(
                probeReport = ProbeReportCardState(
                    chatOk = false,
                    streamTtftMs = null,
                    tokPerSec = null,
                    asrCapable = false,
                    errorKind = ProbeErrorKind.UNKNOWN,
                    detail = msg,
                ),
            )
            return ProbeActionOutcome.ValidationError(msg)
        }
        validateCredentialDraft(cur)?.let { msg ->
            _state.value = cur.copy(
                probeReport = ProbeReportCardState(
                    chatOk = false,
                    streamTtftMs = null,
                    tokPerSec = null,
                    asrCapable = cur.asrModelId.isNotBlank(),
                    errorKind = ProbeErrorKind.AUTH_FAILED,
                    detail = msg,
                ),
                statusMessage = msg,
            )
            return ProbeActionOutcome.ValidationError(msg)
        }
        if (cur.requiresEndpointReauth) {
            val dialog = buildReauthDialog(cur, normUrl, PendingReauthAction.PROBE)
            _state.value = cur.copy(reauthDialog = dialog)
            return ProbeActionOutcome.ReauthRequired(dialog)
        }
        if (!cur.hasCredentialOrDraft) {
            val report = ProbeReportCardState(
                chatOk = false,
                streamTtftMs = null,
                tokPerSec = null,
                asrCapable = cur.asrModelId.isNotBlank(),
                errorKind = ProbeErrorKind.MISSING_CREDENTIAL,
                detail = "请先填写 API Key 后再执行分项探测",
            )
            _state.value = cur.copy(probeReport = report)
            return ProbeActionOutcome.Completed(report)
        }
        return executeProbeInternal(normUrl)
    }

    fun requestSave(): SaveActionOutcome {
        val cur = _state.value
        val normUrl = ProviderEditorUiState.normalizeBaseUrl(cur.baseUrl)
        if (normUrl.isBlank()) {
            val msg = "请填写有效的 Base URL"
            _state.value = cur.copy(statusMessage = msg)
            return SaveActionOutcome.ValidationError(msg)
        }
        if (cur.chatModelId.isBlank() && cur.asrModelId.isBlank()) {
            val msg = if (cur.isPureAsrProvider) "请填写 ASR 语音识别模型 ID" else "请填写对话模型 ID 或 ASR 模型 ID"
            _state.value = cur.copy(statusMessage = msg)
            return SaveActionOutcome.ValidationError(msg)
        }
        validateCredentialDraft(cur)?.let { msg ->
            _state.value = cur.copy(statusMessage = msg)
            return SaveActionOutcome.ValidationError(msg)
        }
        if (cur.requiresEndpointReauth) {
            val dialog = buildReauthDialog(cur, normUrl, PendingReauthAction.SAVE)
            _state.value = cur.copy(reauthDialog = dialog)
            return SaveActionOutcome.ReauthRequired(dialog)
        }
        return commitSaveInternal(normUrl, authorizedUrl = normUrl)
    }

    /**
     * Confirms endpoint change re-authorization, calls [ByokGatewayPort.authorizeEndpointChange],
     * and executes whichever action (`PROBE` or `SAVE`) was gated by the confirmation dialog.
     */
    suspend fun confirmEndpointReauth(): Any? {
        val cur = _state.value
        val dialog = cur.reauthDialog ?: return null
        val normNewUrl = ProviderEditorUiState.normalizeBaseUrl(dialog.newBaseUrl)

        val keyUpdate: String? = when {
            cur.clearStoredKeyRequested -> ""
            cur.apiKeyDraft.isNotBlank() -> cur.apiKeyDraft
            else -> null
        }

        // Persist endpoint change first (gateway clears authorizedBaseUrl), then explicitly authorize.
        val updatedConfig = ProviderConfig(
            id = cur.providerId,
            name = cur.name.trim().ifEmpty { cur.providerId },
            isBuiltinPreset = cur.isBuiltinPreset,
            baseUrl = normNewUrl,
            authorizedBaseUrl = null,
            credRef = cur.existingCredRef,
            chatModelId = if (cur.isPureAsrProvider) "" else cur.chatModelId.trim(),
            asrModelId = cur.asrModelId.trim().ifEmpty { null },
            presetModels = cur.presetModels,
        )
        byokGateway.saveProvider(updatedConfig, rawApiKeyUpdate = keyUpdate)
        byokGateway.authorizeEndpointChange(cur.providerId, normNewUrl)

        val refreshed = byokGateway.listProviders().firstOrNull { it.id == cur.providerId }
        _state.value = cur.copy(
            originalBaseUrl = normNewUrl,
            authorizedBaseUrl = normNewUrl,
            baseUrl = normNewUrl,
            existingCredRef = refreshed?.credRef,
            apiKeyDraft = "",
            clearStoredKeyRequested = false,
            reauthDialog = null,
            statusMessage = "已重新授权端点：$normNewUrl",
        )

        return when (dialog.pendingAction) {
            PendingReauthAction.PROBE -> executeProbeInternal(normNewUrl)
            PendingReauthAction.SAVE -> commitSaveInternal(normNewUrl, authorizedUrl = normNewUrl)
        }
    }

    suspend fun fetchRemoteModels(): Result<List<ModelOption>> {
        val cur = _state.value
        val normUrl = ProviderEditorUiState.normalizeBaseUrl(cur.baseUrl)
        if (normUrl.isBlank()) {
            val msg = "请先填写有效的 Base URL"
            _state.value = cur.copy(statusMessage = msg)
            return Result.failure(IllegalArgumentException(msg))
        }
        if (cur.requiresEndpointReauth) {
            val dialog = buildReauthDialog(cur, normUrl, PendingReauthAction.PROBE)
            _state.value = cur.copy(reauthDialog = dialog)
            return Result.failure(IllegalStateException("ENDPOINT_REAUTH_REQUIRED"))
        }
        if (!cur.hasCredentialOrDraft) {
            val msg = "请先填写 API Key 后再拉取在线模型"
            _state.value = cur.copy(statusMessage = msg)
            return Result.failure(IllegalStateException(msg))
        }
        val realGateway = byokGateway as? ByokGateway
        if (realGateway == null) {
            val presets = routingStore.getAvailableModels(cur.providerId)
            _state.value = cur.copy(availableModels = presets, statusMessage = "当前环境仅支持内置预设（${presets.size} 个）")
            return Result.success(presets)
        }

        _state.value = cur.copy(isFetchingModels = true, statusMessage = "正在拉取在线 /models 列表…")
        val keyUpdate: String? = when {
            cur.clearStoredKeyRequested -> ""
            cur.apiKeyDraft.isNotBlank() -> cur.apiKeyDraft
            else -> null
        }
        val effectiveAuthUrl = if (cur.isNew) normUrl else (cur.authorizedBaseUrl ?: normUrl)
        val config = ProviderConfig(
            id = cur.providerId,
            name = cur.name.trim().ifEmpty { "自定义供应商" },
            isBuiltinPreset = cur.isBuiltinPreset,
            baseUrl = normUrl,
            authorizedBaseUrl = effectiveAuthUrl,
            credRef = cur.existingCredRef,
            chatModelId = if (cur.isPureAsrProvider) "" else cur.chatModelId.trim().ifEmpty { "default" },
            asrModelId = cur.asrModelId.trim().ifEmpty { null },
            presetModels = cur.presetModels,
        )
        realGateway.saveProvider(config, rawApiKeyUpdate = keyUpdate)

        val result = realGateway.fetchAvailableModels(cur.providerId)
        val refreshed = realGateway.listProviders().firstOrNull { it.id == cur.providerId }
        result.onSuccess { models ->
            routingStore.cacheFetchedModels(cur.providerId, models)
            _state.value = _state.value.copy(
                isNew = false,
                originalBaseUrl = refreshed?.baseUrl ?: normUrl,
                authorizedBaseUrl = refreshed?.authorizedBaseUrl,
                existingCredRef = refreshed?.credRef,
                apiKeyDraft = "",
                clearStoredKeyRequested = false,
                isFetchingModels = false,
                availableModels = routingStore.getAvailableModels(cur.providerId),
                statusMessage = "已拉取 ${models.size} 个可用模型",
            )
        }.onFailure { err ->
            _state.value = _state.value.copy(
                isNew = false,
                originalBaseUrl = refreshed?.baseUrl ?: normUrl,
                authorizedBaseUrl = refreshed?.authorizedBaseUrl,
                existingCredRef = refreshed?.credRef,
                apiKeyDraft = "",
                clearStoredKeyRequested = false,
                isFetchingModels = false,
                statusMessage = "拉取模型失败：${err.message ?: err::class.java.simpleName}",
            )
        }
        return result
    }

    fun deleteCurrentProvider(): Boolean {
        val cur = _state.value
        if (cur.isNew || cur.isBuiltinPreset) return false
        byokGateway.deleteProvider(cur.providerId)
        routingStore.onProviderDeleted(cur.providerId)
        _state.value = ProviderEditorUiState(statusMessage = "已删除供应商并销毁凭据，原绑定场景已置为「未配置」")
        return true
    }

    private suspend fun executeProbeInternal(normUrl: String): ProbeActionOutcome.Completed {
        val cur = _state.value
        _state.value = cur.copy(isProbing = true, statusMessage = "正在执行真实分项探测…")

        val keyUpdate: String? = when {
            cur.clearStoredKeyRequested -> ""
            cur.apiKeyDraft.isNotBlank() -> cur.apiKeyDraft
            else -> null
        }
        val effectiveAuthUrl = if (cur.isNew) normUrl else (cur.authorizedBaseUrl ?: normUrl)
        val config = ProviderConfig(
            id = cur.providerId,
            name = cur.name.trim().ifEmpty { "自定义供应商" },
            isBuiltinPreset = cur.isBuiltinPreset,
            baseUrl = normUrl,
            authorizedBaseUrl = effectiveAuthUrl,
            credRef = cur.existingCredRef,
            chatModelId = if (cur.isPureAsrProvider) "" else cur.chatModelId.trim().ifEmpty { "default" },
            asrModelId = cur.asrModelId.trim().ifEmpty { null },
            presetModels = cur.presetModels,
        )
        byokGateway.saveProvider(config, rawApiKeyUpdate = keyUpdate)

        val report = byokGateway.probeProvider(cur.providerId)
        onProbeRecorded(cur.providerId, report)
        val card = ProbeReportCardState.fromReport(report)
        val refreshed = byokGateway.listProviders().firstOrNull { it.id == cur.providerId }

        _state.value = _state.value.copy(
            isNew = false,
            originalBaseUrl = refreshed?.baseUrl ?: normUrl,
            authorizedBaseUrl = refreshed?.authorizedBaseUrl,
            existingCredRef = refreshed?.credRef,
            apiKeyDraft = "",
            clearStoredKeyRequested = false,
            isProbing = false,
            probeReport = card,
            statusMessage = if (report.chatOk) "分项探测完成" else "探测失败：${report.errorKind}",
        )
        return ProbeActionOutcome.Completed(card)
    }

    private fun commitSaveInternal(normUrl: String, authorizedUrl: String): SaveActionOutcome.Saved {
        val cur = _state.value
        val displayName = cur.name.trim().ifEmpty { "自定义供应商" }
        val keyUpdate: String? = when {
            cur.clearStoredKeyRequested -> ""
            cur.apiKeyDraft.isNotBlank() -> cur.apiKeyDraft
            else -> null
        }

        val config = ProviderConfig(
            id = cur.providerId,
            name = displayName,
            isBuiltinPreset = cur.isBuiltinPreset,
            baseUrl = normUrl,
            authorizedBaseUrl = authorizedUrl,
            credRef = cur.existingCredRef,
            chatModelId = if (cur.isPureAsrProvider) "" else cur.chatModelId.trim(),
            asrModelId = cur.asrModelId.trim().ifEmpty { null },
            presetModels = cur.presetModels,
        )
        byokGateway.saveProvider(config, rawApiKeyUpdate = keyUpdate)

        val bindingTarget = RouteBinding.Provider(cur.providerId)
        syncSceneBinding(AiScene.THINK_REWRITE_ASK, cur.bindThink, bindingTarget)
        syncSceneBinding(AiScene.VOICE_POST_PROCESS, cur.bindVoice, bindingTarget)
        syncSceneBinding(AiScene.ONLINE_ASR, cur.bindAsr, bindingTarget)

        val refreshed = byokGateway.listProviders().firstOrNull { it.id == cur.providerId }
        _state.value = cur.copy(
            isNew = false,
            name = displayName,
            originalBaseUrl = refreshed?.baseUrl ?: normUrl,
            authorizedBaseUrl = refreshed?.authorizedBaseUrl,
            baseUrl = normUrl,
            existingCredRef = refreshed?.credRef,
            apiKeyDraft = "",
            clearStoredKeyRequested = false,
            reauthDialog = null,
            statusMessage = "已保存「$displayName」配置",
        )
        return SaveActionOutcome.Saved(cur.providerId)
    }

    private fun syncSceneBinding(scene: AiScene, wantBound: Boolean, target: RouteBinding.Provider) {
        if (wantBound) {
            byokGateway.bindScene(scene, target)
        } else if (byokGateway.getBinding(scene) == target) {
            byokGateway.unbindScene(scene)
        }
    }

    private fun buildReauthDialog(
        cur: ProviderEditorUiState,
        newNormUrl: String,
        action: PendingReauthAction,
    ): EndpointReauthDialogState {
        val oldUrl = cur.authorizedBaseUrl?.takeIf { it.isNotBlank() } ?: cur.originalBaseUrl
        val label = if (action == PendingReauthAction.PROBE) "测速探测" else "保存并生效"
        return EndpointReauthDialogState(
            providerId = cur.providerId,
            oldBaseUrl = oldUrl,
            newBaseUrl = newNormUrl,
            pendingAction = action,
            message = "检测到接口地址已从「$oldUrl」变更为「$newNormUrl」。为防止凭据发送到未授权端点，请确认重新授权后再执行$label。",
        )
    }
}

// ==================== View 4: Dict Manager, Self-Evolution & .tnbak Backup ====================

enum class DictEntryTab {
    UNIGRAMS,
    BIGRAMS,
    STAGING,
}

enum class DictShardKind {
    CORE,
    CONTACTS,
    APPS,
    IMPORTED_EXT,
    HOTWORD_PACK,
}

data class UnigramRecord(
    val word: String,
    val code: String = "",
    val freq: Int = 1,
)

data class BigramRecord(
    val prevWord: String,
    val word: String,
    val freq: Int = 1,
)

data class StagingRecord(
    val word: String,
    val code: String = "",
    val confirmCount: Int = 1,
)

data class DictShardItem(
    val id: String,
    val name: String,
    val kind: DictShardKind,
    val wordCount: Int,
    val sizeLabel: String,
    val enabled: Boolean,
    val installed: Boolean,
    val flowBadge: String,
    val experimental: Boolean = false,
)

data class PageState<T>(
    val items: List<T> = emptyList(),
    val pageIndex: Int = 0,
    val pageSize: Int = DEFAULT_PAGE_SIZE,
    val totalCount: Int = 0,
) {
    val totalPages: Int
        get() = if (totalCount == 0) 1 else ceil(totalCount.toDouble() / pageSize.coerceAtLeast(1)).toInt()
    val hasPrev: Boolean get() = pageIndex > 0
    val hasNext: Boolean get() = (pageIndex + 1) < totalPages

    companion object {
        const val DEFAULT_PAGE_SIZE = 20
    }
}

sealed interface DictImportCheck {
    data class Supported(
        val extension: String,
        val formatLabel: String,
        val isExperimental: Boolean,
    ) : DictImportCheck

    data class Unsupported(val extension: String, val reason: String) : DictImportCheck
}

object DictImportFilter {
    val CORE_EXTENSIONS = listOf(".scel", ".dict.yaml", ".txt", ".csv")
    val EXPERIMENTAL_EXTENSIONS = listOf(".bdict")
    val ALL_ACCEPTED_EXTENSIONS = CORE_EXTENSIONS + EXPERIMENTAL_EXTENSIONS + listOf(".yaml", ".yml")

    val SAF_MIME_TYPES: Array<String> = arrayOf("*/*")

    fun checkFileName(fileName: String): DictImportCheck {
        val lower = fileName.trim().lowercase()
        return when {
            lower.endsWith(".dict.yaml") -> DictImportCheck.Supported(
                extension = ".dict.yaml",
                formatLabel = "Rime 词库 (.dict.yaml)",
                isExperimental = false,
            )
            lower.endsWith(".yaml") || lower.endsWith(".yml") -> DictImportCheck.Supported(
                extension = if (lower.endsWith(".yml")) ".yml" else ".yaml",
                formatLabel = "Rime 词库 (.dict.yaml)",
                isExperimental = false,
            )
            lower.endsWith(".scel") -> DictImportCheck.Supported(
                extension = ".scel",
                formatLabel = "搜狗细胞词库 (.scel)",
                isExperimental = false,
            )
            lower.endsWith(".txt") -> DictImportCheck.Supported(
                extension = ".txt",
                formatLabel = "纯文本词库 (.txt)",
                isExperimental = false,
            )
            lower.endsWith(".csv") -> DictImportCheck.Supported(
                extension = ".csv",
                formatLabel = "CSV 词表 (.csv)",
                isExperimental = false,
            )
            lower.endsWith(".bdict") -> DictImportCheck.Supported(
                extension = ".bdict",
                formatLabel = "百度词库 (.bdict · 实验性)",
                isExperimental = true,
            )
            else -> {
                val dotIdx = lower.lastIndexOf('.')
                val ext = if (dotIdx >= 0) lower.substring(dotIdx) else "(无扩展名)"
                DictImportCheck.Unsupported(
                    extension = ext,
                    reason = "不支持的格式 $ext。核心支持 .scel / .dict.yaml / .txt / .csv，实验性支持 .bdict",
                )
            }
        }
    }
}

data class BackupRestoreDialogState(
    val mode: BackupRestoreMode = BackupRestoreMode.MERGE,
    val importTouchCalib: Boolean = false, // Strict security & UX default: OFF
    val selectedPath: String? = null,
)

/** Pure Kotlin repository for View 4 CRUD, shards, and pagination. */
interface PersonalDictRepository {
    fun totalActiveWords(): Int
    fun unigramCount(): Int
    fun bigramCount(): Int
    fun stagingCount(): Int
    fun listUnigrams(pageIndex: Int, pageSize: Int): PageState<UnigramRecord>
    fun listBigrams(pageIndex: Int, pageSize: Int): PageState<BigramRecord>
    fun listStaging(pageIndex: Int, pageSize: Int): PageState<StagingRecord>
    fun addUnigram(word: String, code: String = "")
    fun deleteUnigram(word: String)
    fun addBigram(prevWord: String, word: String)
    fun deleteBigram(prevWord: String, word: String)
    fun deleteStaging(word: String)
    fun clearStaging()
    fun resetAllLearning()
    fun listShards(): List<DictShardItem>
    fun setShardEnabled(shardId: String, enabled: Boolean)
    fun uninstallLocalShard(kind: DictShardKind)
    fun addImportedShard(fileName: String, wordCount: Int, sizeLabel: String, formatLabel: String, experimental: Boolean): DictShardItem
    fun removeImportedShard(shardId: String)
}

class InMemoryPersonalDictRepository(
    private val coreWordCount: Int = 260_000,
    initialUnigrams: List<UnigramRecord> = emptyList(),
    initialBigrams: List<BigramRecord> = emptyList(),
    initialStaging: List<StagingRecord> = emptyList(),
    initialShards: List<DictShardItem> = defaultShards(coreWordCount),
) : PersonalDictRepository {

    private val unigrams = initialUnigrams.toMutableList()
    private val bigrams = initialBigrams.toMutableList()
    private val staging = initialStaging.toMutableList()
    private val shards = initialShards.toMutableList()

    override fun totalActiveWords(): Int =
        shards.filter { it.installed && it.enabled }.sumOf { it.wordCount } + unigrams.size

    override fun unigramCount(): Int = unigrams.size
    override fun bigramCount(): Int = bigrams.size
    override fun stagingCount(): Int = staging.size

    override fun listUnigrams(pageIndex: Int, pageSize: Int): PageState<UnigramRecord> =
        paginate(unigrams, pageIndex, pageSize)

    override fun listBigrams(pageIndex: Int, pageSize: Int): PageState<BigramRecord> =
        paginate(bigrams, pageIndex, pageSize)

    override fun listStaging(pageIndex: Int, pageSize: Int): PageState<StagingRecord> =
        paginate(staging, pageIndex, pageSize)

    override fun addUnigram(word: String, code: String) {
        val cleaned = word.trim()
        if (cleaned.isEmpty()) return
        val idx = unigrams.indexOfFirst { it.word == cleaned }
        if (idx >= 0) {
            val cur = unigrams[idx]
            unigrams[idx] = cur.copy(freq = cur.freq + 1, code = code.ifBlank { cur.code })
        } else {
            unigrams.add(0, UnigramRecord(word = cleaned, code = code.trim(), freq = 1))
        }
    }

    override fun deleteUnigram(word: String) {
        unigrams.removeAll { it.word == word }
    }

    override fun addBigram(prevWord: String, word: String) {
        val p = prevWord.trim()
        val w = word.trim()
        if (p.isEmpty() || w.isEmpty()) return
        val idx = bigrams.indexOfFirst { it.prevWord == p && it.word == w }
        if (idx >= 0) {
            val cur = bigrams[idx]
            bigrams[idx] = cur.copy(freq = cur.freq + 1)
        } else {
            bigrams.add(0, BigramRecord(prevWord = p, word = w, freq = 1))
        }
    }

    override fun deleteBigram(prevWord: String, word: String) {
        bigrams.removeAll { it.prevWord == prevWord && it.word == word }
    }

    override fun deleteStaging(word: String) {
        staging.removeAll { it.word == word }
    }

    override fun clearStaging() {
        staging.clear()
    }

    override fun resetAllLearning() {
        unigrams.clear()
        bigrams.clear()
        staging.clear()
    }

    override fun listShards(): List<DictShardItem> = shards.toList()

    override fun setShardEnabled(shardId: String, enabled: Boolean) {
        val idx = shards.indexOfFirst { it.id == shardId }
        if (idx >= 0 && shards[idx].kind != DictShardKind.CORE) {
            shards[idx] = shards[idx].copy(enabled = enabled)
        }
    }

    override fun uninstallLocalShard(kind: DictShardKind) {
        if (kind != DictShardKind.CONTACTS && kind != DictShardKind.APPS) return
        val idx = shards.indexOfFirst { it.kind == kind }
        if (idx >= 0) {
            shards[idx] = shards[idx].copy(installed = false, enabled = false, wordCount = 0, sizeLabel = "未导入")
        }
    }

    override fun addImportedShard(
        fileName: String,
        wordCount: Int,
        sizeLabel: String,
        formatLabel: String,
        experimental: Boolean,
    ): DictShardItem {
        val item = DictShardItem(
            id = "imp_${UUID.randomUUID().toString().take(8)}",
            name = fileName,
            kind = DictShardKind.IMPORTED_EXT,
            wordCount = wordCount,
            sizeLabel = "$formatLabel · $sizeLabel",
            enabled = true,
            installed = true,
            flowBadge = if (experimental) "实验性" else "扩展分片",
            experimental = experimental,
        )
        shards.add(item)
        return item
    }

    override fun removeImportedShard(shardId: String) {
        shards.removeAll { it.id == shardId && it.kind == DictShardKind.IMPORTED_EXT }
    }

    private fun <T> paginate(list: List<T>, pageIndex: Int, pageSize: Int): PageState<T> {
        val safeSize = pageSize.coerceAtLeast(1)
        val total = list.size
        val maxPage = if (total == 0) 0 else ((total - 1) / safeSize)
        val safePage = pageIndex.coerceIn(0, maxPage)
        val start = safePage * safeSize
        val end = (start + safeSize).coerceAtMost(total)
        return PageState(
            items = if (start < end) list.subList(start, end).toList() else emptyList(),
            pageIndex = safePage,
            pageSize = safeSize,
            totalCount = total,
        )
    }

    companion object {
        fun defaultShards(coreWordCount: Int = 260_000): List<DictShardItem> = listOf(
            DictShardItem(
                id = "core",
                name = "核心双拼词库 (TNDAT1)",
                kind = DictShardKind.CORE,
                wordCount = coreWordCount,
                sizeLabel = "内置分片",
                enabled = true,
                installed = true,
                flowBadge = "CORE",
            ),
            DictShardItem(
                id = "contacts",
                name = "通讯录姓名（仅本地）",
                kind = DictShardKind.CONTACTS,
                wordCount = 0,
                sizeLabel = "未导入",
                enabled = false,
                installed = false,
                flowBadge = "LOCAL_ONLY",
            ),
            DictShardItem(
                id = "apps",
                name = "本机应用名称",
                kind = DictShardKind.APPS,
                wordCount = 0,
                sizeLabel = "未导入",
                enabled = false,
                installed = false,
                flowBadge = "LOCAL_ONLY",
            ),
        )
    }
}

data class DictManagerUiState(
    val totalActiveWords: Int = 0,
    val enabledShardCount: Int = 0,
    val learningWriteOn: Boolean = true,
    val personalRankingOn: Boolean = true,
    val hotwordToOfflineAsrOn: Boolean = true,
    val hotwordToCloudAsrOn: Boolean = false,
    val unigramCount: Int = 0,
    val bigramCount: Int = 0,
    val stagingCount: Int = 0,
    val activeTab: DictEntryTab = DictEntryTab.UNIGRAMS,
    val unigramPage: PageState<UnigramRecord> = PageState(),
    val bigramPage: PageState<BigramRecord> = PageState(),
    val stagingPage: PageState<StagingRecord> = PageState(),
    val shards: List<DictShardItem> = emptyList(),
    val backupRestoreDialog: BackupRestoreDialogState = BackupRestoreDialogState(),
    val isBackupBusy: Boolean = false,
    val lastBackupSummary: String? = null,
    val statusMessage: String? = null,
)

class DictManagerController(
    private val prefStore: PrefStorePort,
    private val repository: PersonalDictRepository,
    private val backupCoordinator: BackupCoordinatorPort,
    private val pageSize: Int = PageState.DEFAULT_PAGE_SIZE,
) {
    private var activeTab: DictEntryTab = DictEntryTab.UNIGRAMS
    private var unigramPageIndex = 0
    private var bigramPageIndex = 0
    private var stagingPageIndex = 0
    private var restoreDialogState = BackupRestoreDialogState()
    private var lastBackupSummary: String? = null

    private val _state = MutableStateFlow(buildState(isBackupBusy = false, message = null))
    val state: StateFlow<DictManagerUiState> = _state.asStateFlow()

    fun refresh() {
        _state.value = buildState(isBackupBusy = false, message = _state.value.statusMessage)
    }

    /** Independent write switch — NEVER mutates [personalRankingOn]. */
    fun setLearningWriteOn(enabled: Boolean) {
        prefStore.update { it.copy(learningWriteOn = enabled) }
        _state.value = buildState(
            isBackupBusy = false,
            message = if (enabled) "已开启本地学习写入" else "已暂停本地学习写入（保留已有个人词库与排序）",
        )
    }

    /** Independent ranking read switch — NEVER mutates [learningWriteOn]. */
    fun setPersonalRankingOn(enabled: Boolean) {
        prefStore.update { it.copy(personalRankingOn = enabled) }
        _state.value = buildState(
            isBackupBusy = false,
            message = if (enabled) "已启用个性化重排" else "已停用个性化重排（不影响学习写入与已有词库）",
        )
    }

    fun setHotwordToOfflineAsrOn(enabled: Boolean) {
        prefStore.update { it.copy(hotwordToOfflineAsrOn = enabled) }
        refresh()
    }

    fun setHotwordToCloudAsrOn(enabled: Boolean) {
        prefStore.update { it.copy(hotwordToCloudAsrOn = enabled) }
        refresh()
    }

    fun selectTab(tab: DictEntryTab) {
        activeTab = tab
        _state.value = buildState(isBackupBusy = false, message = null)
    }

    fun nextPage() {
        when (activeTab) {
            DictEntryTab.UNIGRAMS -> if (_state.value.unigramPage.hasNext) unigramPageIndex++
            DictEntryTab.BIGRAMS -> if (_state.value.bigramPage.hasNext) bigramPageIndex++
            DictEntryTab.STAGING -> if (_state.value.stagingPage.hasNext) stagingPageIndex++
        }
        _state.value = buildState(isBackupBusy = false, message = null)
    }

    fun prevPage() {
        when (activeTab) {
            DictEntryTab.UNIGRAMS -> if (unigramPageIndex > 0) unigramPageIndex--
            DictEntryTab.BIGRAMS -> if (bigramPageIndex > 0) bigramPageIndex--
            DictEntryTab.STAGING -> if (stagingPageIndex > 0) stagingPageIndex--
        }
        _state.value = buildState(isBackupBusy = false, message = null)
    }

    fun addUnigram(word: String, code: String = ""): Boolean {
        val cleaned = word.trim()
        if (cleaned.isEmpty() || cleaned.length > MAX_MANUAL_WORD_LEN) {
            _state.value = buildState(isBackupBusy = false, message = "词条长度需在 1..$MAX_MANUAL_WORD_LEN 字之间")
            return false
        }
        if (isSensitiveCandidate(cleaned)) {
            _state.value = buildState(isBackupBusy = false, message = "检测到疑似验证码/纯数字敏感字段，已拦截添加")
            return false
        }
        repository.addUnigram(cleaned, code)
        unigramPageIndex = 0
        _state.value = buildState(isBackupBusy = false, message = "已添加个人词条：$cleaned")
        return true
    }

    fun deleteUnigram(word: String) {
        repository.deleteUnigram(word)
        _state.value = buildState(isBackupBusy = false, message = "已删除词条：$word")
    }

    fun addBigram(prevWord: String, word: String): Boolean {
        val p = prevWord.trim()
        val w = word.trim()
        if (p.isEmpty() || w.isEmpty() || isSensitiveCandidate(p) || isSensitiveCandidate(w)) {
            _state.value = buildState(isBackupBusy = false, message = "请输入有效的二元搭配")
            return false
        }
        repository.addBigram(p, w)
        bigramPageIndex = 0
        _state.value = buildState(isBackupBusy = false, message = "已添加搭配：$p → $w")
        return true
    }

    fun deleteBigram(prevWord: String, word: String) {
        repository.deleteBigram(prevWord, word)
        _state.value = buildState(isBackupBusy = false, message = "已删除搭配：$prevWord → $word")
    }

    fun deleteStaging(word: String) {
        repository.deleteStaging(word)
        _state.value = buildState(isBackupBusy = false, message = "已从观察池移除：$word")
    }

    fun clearStaging() {
        repository.clearStaging()
        stagingPageIndex = 0
        _state.value = buildState(isBackupBusy = false, message = "观察池已清空")
    }

    fun resetAllLearning() {
        repository.resetAllLearning()
        unigramPageIndex = 0
        bigramPageIndex = 0
        stagingPageIndex = 0
        _state.value = buildState(isBackupBusy = false, message = "个人学习数据已全部重置")
    }

    fun toggleShardEnabled(shardId: String, enabled: Boolean) {
        repository.setShardEnabled(shardId, enabled)
        refresh()
    }

    fun uninstallLocalShard(kind: DictShardKind) {
        if (kind != DictShardKind.CONTACTS && kind != DictShardKind.APPS) return
        repository.uninstallLocalShard(kind)
        val label = if (kind == DictShardKind.CONTACTS) "通讯录姓名" else "本机应用名称"
        _state.value = buildState(isBackupBusy = false, message = "已彻底卸载并清除「$label」分片")
    }

    fun importExternalDict(fileName: String, wordCount: Int, sizeLabel: String): DictImportCheck {
        val check = DictImportFilter.checkFileName(fileName)
        when (check) {
            is DictImportCheck.Supported -> {
                repository.addImportedShard(
                    fileName = fileName,
                    wordCount = wordCount.coerceAtLeast(0),
                    sizeLabel = sizeLabel,
                    formatLabel = check.formatLabel,
                    experimental = check.isExperimental,
                )
                val note = if (check.isExperimental) "（实验性格式）" else ""
                _state.value = buildState(isBackupBusy = false, message = "已导入词库分片：$fileName$note")
            }
            is DictImportCheck.Unsupported -> {
                _state.value = buildState(isBackupBusy = false, message = check.reason)
            }
        }
        return check
    }

    fun importExternalDictFile(
        srcFile: File,
        displayName: String,
        onProgress: (percent: Int) -> Unit = {},
    ): DictImportExecutionResult {
        val rustRepo = repository as? RustPersonalDictRepository
        if (rustRepo != null) {
            val result = rustRepo.importExternalDictFile(srcFile, displayName, onProgress)
            val msg = when (result) {
                is DictImportExecutionResult.Success ->
                    "已导入词库分片：${result.fileName}（${result.wordCount} 词）"
                is DictImportExecutionResult.Failed -> result.reason
            }
            _state.value = buildState(isBackupBusy = false, message = msg)
            return result
        }
        val check = importExternalDict(displayName, wordCount = 0, sizeLabel = "${(srcFile.length() / 1024L).coerceAtLeast(1L)} KB")
        return when (check) {
            is DictImportCheck.Supported -> DictImportExecutionResult.Success(displayName, 0, "in_memory")
            is DictImportCheck.Unsupported -> DictImportExecutionResult.Failed(displayName, check.reason)
        }
    }

    fun cancelActiveImport() {
        (repository as? RustPersonalDictRepository)?.cancelActiveImport()
        _state.value = buildState(isBackupBusy = false, message = "已取消词库导入")
    }

    fun removeImportedShard(shardId: String) {
        repository.removeImportedShard(shardId)
        _state.value = buildState(isBackupBusy = false, message = "已移除外部词库分片")
    }

    // ---------- .tnbak Backup & Restore ----------

    fun openRestoreDialog(selectedPath: String? = null) {
        // Strict invariant: ALWAYS reset importTouchCalib = false on every restore session.
        restoreDialogState = BackupRestoreDialogState(
            mode = BackupRestoreMode.MERGE,
            importTouchCalib = false,
            selectedPath = selectedPath,
        )
        _state.value = buildState(isBackupBusy = false, message = null)
    }

    fun setRestoreMode(mode: BackupRestoreMode) {
        restoreDialogState = restoreDialogState.copy(mode = mode)
        _state.value = buildState(isBackupBusy = false, message = null)
    }

    fun setImportTouchCalib(enabled: Boolean) {
        restoreDialogState = restoreDialogState.copy(importTouchCalib = enabled)
        _state.value = buildState(isBackupBusy = false, message = null)
    }

    suspend fun exportBackup(passphrase: String, dstPath: String): BackupResult {
        _state.value = buildState(isBackupBusy = true, message = "正在导出 .tnbak 加密备份…")
        val result = backupCoordinator.exportTnbak(passphrase = passphrase, dstPath = dstPath)
        val msg = when (result) {
            is BackupResult.Success -> {
                lastBackupSummary = result.summary
                "导出成功：${result.summary}"
            }
            is BackupResult.Failed -> "导出失败：${result.reason}"
        }
        _state.value = buildState(isBackupBusy = false, message = msg)
        return result
    }

    suspend fun restoreBackup(
        srcPath: String,
        passphrase: String,
        mode: BackupRestoreMode = restoreDialogState.mode,
        importTouchCalib: Boolean = restoreDialogState.importTouchCalib,
    ): BackupResult {
        _state.value = buildState(isBackupBusy = true, message = "正在校验并执行跨库原子恢复…")
        val result = backupCoordinator.restoreTnbak(
            srcPath = srcPath,
            passphrase = passphrase,
            mode = mode,
            importTouchCalib = importTouchCalib,
        )
        val msg = when (result) {
            is BackupResult.Success -> {
                lastBackupSummary = result.summary
                val calibLabel = if (importTouchCalib) "含触控校准" else "保留本机触控校准"
                "恢复成功（$mode · $calibLabel）：${result.summary}"
            }
            is BackupResult.Failed -> "恢复失败：${result.reason}"
        }
        _state.value = buildState(isBackupBusy = false, message = msg)
        return result
    }

    fun clearStatusMessage() {
        _state.value = _state.value.copy(statusMessage = null)
    }

    private fun buildState(isBackupBusy: Boolean, message: String?): DictManagerUiState {
        val prefs = prefStore.prefs.value
        val shards = repository.listShards()
        val uPage = repository.listUnigrams(unigramPageIndex, pageSize)
        val bPage = repository.listBigrams(bigramPageIndex, pageSize)
        val sPage = repository.listStaging(stagingPageIndex, pageSize)
        unigramPageIndex = uPage.pageIndex
        bigramPageIndex = bPage.pageIndex
        stagingPageIndex = sPage.pageIndex

        return DictManagerUiState(
            totalActiveWords = repository.totalActiveWords(),
            enabledShardCount = shards.count { it.installed && it.enabled },
            learningWriteOn = prefs.learningWriteOn,
            personalRankingOn = prefs.personalRankingOn,
            hotwordToOfflineAsrOn = prefs.hotwordToOfflineAsrOn,
            hotwordToCloudAsrOn = prefs.hotwordToCloudAsrOn,
            unigramCount = repository.unigramCount(),
            bigramCount = repository.bigramCount(),
            stagingCount = repository.stagingCount(),
            activeTab = activeTab,
            unigramPage = uPage,
            bigramPage = bPage,
            stagingPage = sPage,
            shards = shards,
            backupRestoreDialog = restoreDialogState,
            isBackupBusy = isBackupBusy,
            lastBackupSummary = lastBackupSummary,
            statusMessage = message,
        )
    }

    companion object {
        const val MAX_MANUAL_WORD_LEN = 24
        private val PURE_DIGITS_OTP_REGEX = Regex("^\\d{4,8}$")

        fun isSensitiveCandidate(text: String): Boolean = PURE_DIGITS_OTP_REGEX.matches(text)
    }
}
