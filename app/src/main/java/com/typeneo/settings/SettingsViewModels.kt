package com.typeneo.settings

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
    BYOK_GATEWAY,
    PROVIDER_EDITOR,
    DICT_MANAGER,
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
) {
    companion object {
        fun defaultOfflinePacks(): List<OfflinePackItem> = listOf(
            OfflinePackItem(
                id = "asr",
                name = "离线 SenseVoice 语音包",
                sizeLabel = "外置可选包",
                downloaded = false,
            ),
            OfflinePackItem(
                id = "slm",
                name = "端侧小模型离线包",
                sizeLabel = "外置可选包",
                downloaded = false,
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
) {
    private val _state = MutableStateFlow(buildState(syncPacksFromRegistry(OverviewUiState.defaultOfflinePacks()), null))
    val state: StateFlow<OverviewUiState> = _state.asStateFlow()

    fun refresh() {
        val current = _state.value
        _state.value = buildState(syncPacksFromRegistry(current.offlinePacks), current.statusMessage)
    }

    private fun packKindForId(packId: String): ModelPackKind? = when (packId) {
        "asr" -> ModelPackKind.OFFLINE_ASR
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

    private fun buildState(packs: List<OfflinePackItem>, message: String?): OverviewUiState {
        val prefs = prefStore.prefs.value
        val thinkRoute = byokGateway.resolveEffectiveRoute(AiScene.THINK_REWRITE_ASK)
        val asrRoute = byokGateway.resolveEffectiveRoute(AiScene.ONLINE_ASR)
        val mem = memoryReader().copy(workerRunning = prefs.workerEnabled)
        return OverviewUiState(
            referenceConfig = ReferenceConfigCard(),
            memorySummary = mem,
            zeroSilentDownloadPolicy = true,
            prefs = prefs,
            offlinePacks = packs,
            thinkRouteLabel = thinkRoute.actualLabel,
            asrActualLabel = asrRoute.actualLabel,
            totalDictWords = dictRepository.totalActiveWords(),
            userUnigramCount = dictRepository.unigramCount(),
            userBigramCount = dictRepository.bigramCount(),
            statusMessage = message,
        )
    }

    private fun updatePrefs(message: String? = null, transform: (TypeNeoPrefs) -> TypeNeoPrefs) {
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
    fun setWorkerEnabled(enabled: Boolean) = updatePrefs(
        if (enabled) "已启用 :ai_worker 独立进程" else "已关闭 :ai_worker（打字主路径不受影响）",
    ) { it.copy(workerEnabled = enabled) }

    fun reclaimWorkerNow() {
        onWorkerReclaim()
        prefStore.update { it.copy(workerEnabled = false) }
        _state.value = buildState(_state.value.offlinePacks, ":ai_worker 已释放回收（打字零中断）")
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
    fun requestOfflinePackDownload(packId: String, userInitiated: Boolean): Boolean {
        if (!userInitiated) {
            _state.value = buildState(
                _state.value.offlinePacks,
                "已拦截静默下载：仅允许用户主动点击下载",
            )
            return false
        }
        if (modelPackRegistry != null) {
            val spec = packSpecsById[packId]
            if (spec == null || modelDownloader == null) {
                _state.value = buildState(
                    syncPacksFromRegistry(_state.value.offlinePacks),
                    "离线包远端镜像暂未配置，可先使用 BYOK 在线或系统语音；配置镜像后支持主动下载",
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
     * Executes a real streaming download via [ModelDownloader] when a [ModelPackSpec] is configured.
     */
    fun downloadOfflinePack(packId: String, userInitiated: Boolean): DownloadResult {
        if (!userInitiated) {
            return DownloadResult.Failed(packId, "已拦截静默下载")
        }
        val spec = packSpecsById[packId]
        val downloader = modelDownloader
        val registry = modelPackRegistry
        if (spec == null || downloader == null || registry == null) {
            val msg = "离线包远端镜像暂未配置，可先使用 BYOK 在线或系统语音；配置镜像后支持主动下载"
            _state.value = buildState(syncPacksFromRegistry(_state.value.offlinePacks), msg)
            return DownloadResult.Failed(packId, msg)
        }
        val result = downloader.downloadPack(spec, userInitiated = true) { _, done, total ->
            val pct = if (total > 0L) ((done * 100L) / total).toInt().coerceIn(0, 99) else 0
            val updated = _state.value.offlinePacks.map { pack ->
                if (pack.id == packId) pack.copy(downloading = true, progressPercent = pct) else pack
            }
            _state.value = buildState(updated, _state.value.statusMessage)
        }
        val msg = when (result) {
            is DownloadResult.Success -> "离线包已就绪：$packId"
            is DownloadResult.Cancelled -> "已取消下载：$packId"
            is DownloadResult.Failed -> "下载失败：${result.reason}"
        }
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
        return result
    }

    fun removeOfflinePack(packId: String) {
        val reg = modelPackRegistry
        val kind = packKindForId(packId)
        if (reg != null && kind != null) {
            reg.deletePacksByKind(kind)
        }
        val packs = syncPacksFromRegistry(_state.value.offlinePacks).map { pack ->
            if (pack.id == packId) {
                pack.copy(downloaded = false, downloading = false, progressPercent = 0)
            } else {
                pack
            }
        }
        _state.value = buildState(packs, "已移除离线包：$packId")
    }

    fun clearStatusMessage() {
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
)

class ByokGatewayController(
    private val prefStore: PrefStorePort,
    private val byokGateway: ByokGatewayPort,
) {
    private val latestProbes = mutableMapOf<String, ProbeReport>()
    private val _state = MutableStateFlow(buildState(isBatchProbing = false, message = null))
    val state: StateFlow<ByokGatewayUiState> = _state.asStateFlow()

    fun refresh() {
        _state.value = buildState(isBatchProbing = false, message = _state.value.statusMessage)
    }

    fun bindScene(scene: AiScene, binding: RouteBinding) {
        byokGateway.bindScene(scene, binding)
        val info = byokGateway.resolveEffectiveRoute(scene)
        val msg = if (binding == RouteBinding.OfflineOnly && !info.isAvailable) {
            "纯离线模式不可用：${info.reason}"
        } else {
            "${sceneTitle(scene)} 已绑定为 ${bindingLabel(binding)}"
        }
        _state.value = buildState(isBatchProbing = false, message = msg)
    }

    fun unbindScene(scene: AiScene) {
        byokGateway.unbindScene(scene)
        _state.value = buildState(isBatchProbing = false, message = "${sceneTitle(scene)} 已解绑为「未配置」（绝不静默回落）")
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
        val providerNames = providerList.associate { it.id to it.name }
        val autoFallback = prefStore.prefs.value.autoFallbackOn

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

        return ByokGatewayUiState(
            sceneRoutes = routes,
            autoFallbackOn = autoFallback,
            providers = summaries,
            isBatchProbing = isBatchProbing,
            statusMessage = message,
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
    val reauthDialog: EndpointReauthDialogState? = null,
    val probeReport: ProbeReportCardState? = null,
    val statusMessage: String? = null,
) {
    val hasCredentialOrDraft: Boolean
        get() = apiKeyDraft.isNotBlank() || (!existingCredRef.isNullOrBlank() && !clearStoredKeyRequested)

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
        if (cur.chatModelId.isBlank()) {
            val msg = "请填写对话模型 ID"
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
            chatModelId = cur.chatModelId.trim(),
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

    fun deleteCurrentProvider(): Boolean {
        val cur = _state.value
        if (cur.isNew || cur.isBuiltinPreset) return false
        byokGateway.deleteProvider(cur.providerId)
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
            chatModelId = cur.chatModelId.trim().ifEmpty { "default" },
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
            chatModelId = cur.chatModelId.trim(),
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
