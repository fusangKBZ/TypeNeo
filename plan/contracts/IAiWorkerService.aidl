// contracts/IAiWorkerService.aidl
// Contract C-4 (Wave 0 Frozen — Aligned with typeneo_wave_0_p0.md)
// 进程边界：:ime 主进程 <--> :ai_worker 独立进程
// 音频规范：PCM 16kHz / 16-bit / mono，单向 Pipe + 显式 close() EOF
//
// 强制跨进程不变量（Mandatory Contract Invariants）：
// 1. 本地 readPipeFd 必关铁律：openAsrSession(...) 返回后，:ime 必须立即 close() 自己持有的本地 readPipeFd 副本；
//    否则 :ai_worker 进程崩溃或关闭读端时，:ime 后台 IO 写线程将在 64 KB 管道缓冲写满后永久死锁而非收到 EPIPE。
// 2. 非阻塞 Binder 铁律：:ime 严禁在主线程（Main Thread）调用任何同步 Binder 方法
//    （openAsrSession / runOfflinePolish / pushWorkerConfig / getWorkerState）；
//    :ai_worker 严禁在 openAsrSession 的 Binder 线程内阻塞等待模型加载，必须立即异步入队/移交工作线程返回。
// 3. oneway 取消墓碑铁律：由于 cancelAsrSession 为 oneway（不保证与同步调用到达顺序），:ai_worker 必须维护
//    有界容量（如 LRU/环形）的已取消 (voiceTxnId, captureId) 墓碑集合（tombstone set）；若迟到的 openAsrSession
//    完成前已收到对应取消信号，必须立即中止该会话、关闭 FD 且不增加 active_count，严防 FD 泄漏或计数错乱。
// 4. Android 编译落盘拆分提示：本文件在 Wave 0 契约评审阶段汇总了 3 个顶层接口便于审阅；
//    迁入 Android `src/main/aidl/com/typeneo/contracts/worker/` 时必须按 aidl 编译器规范拆分为独立文件：
//    `IAsrWorkerCallback.aidl`、`IOfflinePolishCallback.aidl`、`IAiWorkerService.aidl`。

package com.typeneo.contracts.worker;

import android.os.Bundle;
import android.os.ParcelFileDescriptor;
import java.util.List;

interface IAsrWorkerCallback {
    oneway void onPartialResult(long voiceTxnId, long captureId, String partialText);
    oneway void onFinalResult(long voiceTxnId, long captureId, String finalText, long droppedFramesAck);
    oneway void onAsrError(long voiceTxnId, long captureId, int errorCode, String message, String lastPartial);
}

interface IOfflinePolishCallback {
    oneway void onPolishResult(long reqId, String polishedText);
    oneway void onPolishError(long reqId, int errorCode, String message);
}

/**
 * 强杀或 OOM 崩溃时，:ime 通过 IBinder.DeathRecipient 感知并立即按终态②收敛，
 * 打字主路径永不等待或阻塞于 :ai_worker。
 */
interface IAiWorkerService {
    /**
     * 开启单轮离线 ASR 会话（严禁在 :ime 主线程调用，严禁在 :ai_worker Binder 线程阻塞加载模型）：
     * - readPipeFd 为 ParcelFileDescriptor.createPipe()[0] 读端；调用返回后 :ime 必须立即 close() 本地 readPipeFd 副本；
     * - :ime 独立后台 IO 线程向写端推流，收音结束写完尾帧后显式 close() 写端产生 EOF；
     * - :ai_worker 必须读至 EOF 确认尾帧消费完毕再产出 onFinalResult；
     * - 若 (voiceTxnId, captureId) 已命中 oneway cancel 墓碑集合，立即关闭读端并丢弃会话，不得泄漏 FD 或递增 active_count；
     * - localOnlyHotwords 已经过 C-1 按 OFFLINE_SENSEVOICE 过滤。
     */
    void openAsrSession(
        long voiceTxnId,
        long captureId,
        in ParcelFileDescriptor readPipeFd,
        int sampleRateHz,
        int channelCount,
        int pcmBitDepth,
        in List<String> localOnlyHotwords,
        IAsrWorkerCallback callback
    );

    /** :ime 满队丢最旧帧时上报累计缺口，用于诊断与终态记录 */
    oneway void reportDroppedFrames(long voiceTxnId, long captureId, long droppedFramesTotal);

    /** 控制面截止兜底（主信号仍是管道写端 close() 产生的 EOF） */
    oneway void finishAudioDeadline(long voiceTxnId, long captureId, long deadlineMs);

    /**
     * 立即取消并丢弃读端剩余字节，减少活动请求引用计数。
     * 因本方法为 oneway，:ai_worker 必须将 (voiceTxnId, captureId) 记入有界墓碑集合，
     * 以防乱序先于 openAsrSession 到达时造成会话残留或 FD 泄漏。
     */
    oneway void cancelAsrSession(long voiceTxnId, long captureId);

    /** 可选外置离线净写模型（Qwen 0.8B INT4），独立引用计数（严禁在 :ime 主线程同步调用） */
    void runOfflinePolish(long reqId, String sanitizedText, IOfflinePolishCallback callback);
    oneway void cancelOfflinePolish(long reqId);

    /** 下发外置模型路径、线程数、空闲回收时长等配置（严禁在 :ime 主线程同步调用） */
    void pushWorkerConfig(in Bundle configBundle);

    /**
     * 返回 Bundle 固定键（严禁在 :ime 主线程同步调用）：
     * - "state": "READY" | "LOADING" | "UNAVAILABLE"
     * - "active_count": int
     * - "anon_pss_mb": float
     * - "mmap_mb": float
     * - "asr_pack_ready": boolean
     * - "slm_pack_ready": boolean
     */
    Bundle getWorkerState();

    /** 立即销毁释放内存（仅当 active_count == 0 或用户手动触发） */
    oneway void shutdownNow();
}
