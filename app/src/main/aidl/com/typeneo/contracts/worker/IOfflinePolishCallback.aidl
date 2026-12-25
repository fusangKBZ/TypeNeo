package com.typeneo.contracts.worker;

interface IOfflinePolishCallback {
    oneway void onPolishResult(long reqId, String polishedText);
    oneway void onPolishError(long reqId, int errorCode, String message);
}
