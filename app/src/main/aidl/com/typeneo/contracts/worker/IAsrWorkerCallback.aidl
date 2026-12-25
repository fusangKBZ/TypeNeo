package com.typeneo.contracts.worker;

interface IAsrWorkerCallback {
    oneway void onPartialResult(long voiceTxnId, long captureId, String partialText);
    oneway void onFinalResult(long voiceTxnId, long captureId, String finalText, long droppedFramesAck);
    oneway void onAsrError(long voiceTxnId, long captureId, int errorCode, String message, String lastPartial);
}
