package com.typeneo.contracts.worker;

import android.os.Bundle;
import android.os.ParcelFileDescriptor;
import com.typeneo.contracts.worker.IAsrWorkerCallback;
import com.typeneo.contracts.worker.IOfflinePolishCallback;

interface IAiWorkerService {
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

    oneway void reportDroppedFrames(long voiceTxnId, long captureId, long droppedFramesTotal);

    oneway void finishAudioDeadline(long voiceTxnId, long captureId, long deadlineMs);

    oneway void cancelAsrSession(long voiceTxnId, long captureId);

    void runOfflinePolish(long reqId, String sanitizedText, IOfflinePolishCallback callback);

    oneway void cancelOfflinePolish(long reqId);

    void pushWorkerConfig(in Bundle configBundle);

    Bundle getWorkerState();

    oneway void shutdownNow();
}
