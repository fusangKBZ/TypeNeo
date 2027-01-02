package com.typeneo.ime.voice

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.ParcelFileDescriptor
import com.typeneo.contracts.AsrRouterPort
import com.typeneo.contracts.AsrSessionHandle
import com.typeneo.contracts.AudioCaptureMode
import java.io.Closeable
import java.io.IOException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

/**
 * JVM-testable PCM audio source abstraction (16kHz / 16-bit / mono).
 */
interface PcmAudioSource : Closeable {
    fun startRecording()
    fun read(buffer: ByteArray, offset: Int, length: Int): Int
    fun stopRecording()
}

/**
 * JVM-testable sink pipe abstraction wrapping the write end of a Unix/Android pipe.
 */
interface PcmSinkPipe : Closeable {
    @Throws(IOException::class)
    fun write(buffer: ByteArray, offset: Int, length: Int)

    @Throws(IOException::class)
    fun flush()
}

/**
 * Production [PcmSinkPipe] backed by a [ParcelFileDescriptor] write end.
 * Calling [close] emits `EOF` to `:ai_worker` / cloud reader.
 */
class ParcelFileDescriptorSinkPipe(
    private val writeFd: ParcelFileDescriptor,
) : PcmSinkPipe {
    private val out = ParcelFileDescriptor.AutoCloseOutputStream(writeFd)
    private val closed = AtomicBoolean(false)

    override fun write(buffer: ByteArray, offset: Int, length: Int) {
        out.write(buffer, offset, length)
    }

    override fun flush() {
        out.flush()
    }

    override fun close() {
        if (closed.compareAndSet(false, true)) {
            try {
                out.close()
            } catch (_: IOException) {
            }
            try {
                writeFd.close()
            } catch (_: IOException) {
            }
        }
    }
}

/**
 * Production [PcmAudioSource] backed by Android [AudioRecord] (16kHz / 16-bit / mono).
 */
class AndroidAudioRecordPcmSource(
    private val sampleRateHz: Int = ImePcmRecorder.SAMPLE_RATE_HZ,
) : PcmAudioSource {
    private var audioRecord: AudioRecord? = null

    @SuppressLint("MissingPermission")
    override fun startRecording() {
        val minBuf = AudioRecord.getMinBufferSize(
            sampleRateHz,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(ImePcmRecorder.DEFAULT_CHUNK_BYTES)
        val bufSize = minBuf * 2
        var rec = tryCreateAudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, bufSize)
        if (rec == null || rec.state != AudioRecord.STATE_INITIALIZED) {
            val badState = rec?.state ?: -1
            runCatching {
                android.util.Log.w(
                    "TypeNeo",
                    "AudioRecord VOICE_RECOGNITION not initialized (state=$badState), falling back to MIC",
                )
            }
            runCatching { rec?.release() }
            rec = tryCreateAudioRecord(MediaRecorder.AudioSource.MIC, bufSize)
        }
        if (rec == null || rec.state != AudioRecord.STATE_INITIALIZED) {
            val badState = rec?.state ?: -1
            runCatching {
                android.util.Log.e(
                    "TypeNeo",
                    "AudioRecord MIC fallback also failed to initialize (state=$badState)",
                )
            }
            runCatching { rec?.release() }
            return
        }
        runCatching {
            android.util.Log.i(
                "TypeNeo",
                "AudioRecord startRecording source=${rec.audioSource} state=${rec.state} sampleRate=$sampleRateHz bufSize=$bufSize",
            )
        }
        audioRecord = rec
        rec.startRecording()
    }

    @SuppressLint("MissingPermission")
    private fun tryCreateAudioRecord(source: Int, bufSize: Int): AudioRecord? = runCatching {
        AudioRecord(
            source,
            sampleRateHz,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            bufSize,
        )
    }.onFailure { err ->
        runCatching {
            android.util.Log.w("TypeNeo", "AudioRecord($source) ctor failed: ${err.message}")
        }
    }.getOrNull()

    override fun read(buffer: ByteArray, offset: Int, length: Int): Int {
        val rec = audioRecord ?: return -1
        return rec.read(buffer, offset, length)
    }

    override fun stopRecording() {
        try {
            audioRecord?.stop()
        } catch (_: IllegalStateException) {
        }
    }

    override fun close() {
        try {
            audioRecord?.release()
        } catch (_: Throwable) {
        } finally {
            audioRecord = null
        }
    }
}

/**
 * Thread-safe bounded PCM ring buffer (default 64,000 bytes = 2s @ 16kHz 16-bit mono).
 * Never blocks producer on overflow: drops oldest whole PCM frames (2 bytes/sample) and
 * tracks cumulative dropped frame count.
 */
class PcmRingBuffer(
    val capacityBytes: Int = ImePcmRecorder.RING_BUFFER_CAPACITY_BYTES,
    private val bytesPerFrame: Int = ImePcmRecorder.BYTES_PER_FRAME,
) {
    init {
        require(capacityBytes > 0 && capacityBytes % bytesPerFrame == 0) {
            "capacityBytes ($capacityBytes) must be positive and aligned to bytesPerFrame ($bytesPerFrame)"
        }
    }

    private val data = ByteArray(capacityBytes)
    private var readPos = 0
    private var writePos = 0
    private var size = 0
    private var closed = false
    private var totalDroppedFrames = 0L

    private val lock = ReentrantLock()
    private val notEmpty = lock.newCondition()

    val bufferedBytes: Int
        get() = lock.withLock { size }

    val droppedFramesTotal: Long
        get() = lock.withLock { totalDroppedFrames }

    /**
     * Writes [length] bytes from [src] starting at [offset].
     * Returns the number of whole PCM frames dropped during this write.
     */
    fun write(src: ByteArray, offset: Int = 0, length: Int = src.size - offset): Long {
        if (length <= 0) return 0L
        val alignedLen = length - (length % bytesPerFrame)
        if (alignedLen <= 0) return 0L

        lock.withLock {
            if (closed) return 0L

            var droppedBytes = 0L
            var effectiveOffset = offset
            var effectiveLen = alignedLen

            if (effectiveLen > capacityBytes) {
                // Incoming chunk exceeds entire ring buffer; drop all existing bytes plus oldest part of chunk.
                droppedBytes += size.toLong() + (effectiveLen - capacityBytes).toLong()
                effectiveOffset += (effectiveLen - capacityBytes)
                effectiveLen = capacityBytes
                readPos = 0
                writePos = 0
                size = 0
            } else if (size + effectiveLen > capacityBytes) {
                val overflow = (size + effectiveLen) - capacityBytes
                val alignedOverflow = if (overflow % bytesPerFrame == 0) {
                    overflow
                } else {
                    overflow + (bytesPerFrame - (overflow % bytesPerFrame))
                }
                val toDrop = alignedOverflow.coerceAtMost(size)
                readPos = (readPos + toDrop) % capacityBytes
                size -= toDrop
                droppedBytes += toDrop.toLong()
            }

            val firstCopy = minOf(effectiveLen, capacityBytes - writePos)
            System.arraycopy(src, effectiveOffset, data, writePos, firstCopy)
            val secondCopy = effectiveLen - firstCopy
            if (secondCopy > 0) {
                System.arraycopy(src, effectiveOffset + firstCopy, data, 0, secondCopy)
            }
            writePos = (writePos + effectiveLen) % capacityBytes
            size += effectiveLen

            val droppedFrames = droppedBytes / bytesPerFrame
            totalDroppedFrames += droppedFrames
            notEmpty.signalAll()
            return droppedFrames
        }
    }

    /**
     * Reads up to [maxLength] bytes into [dst] starting at [offset], waiting up to [timeoutMs]
     * if empty and still open. Returns `-1` only when drained and closed.
     */
    fun readBlocking(dst: ByteArray, offset: Int = 0, maxLength: Int = dst.size - offset, timeoutMs: Long = 100L): Int {
        if (maxLength <= 0) return 0
        lock.withLock {
            if (size == 0 && !closed) {
                try {
                    notEmpty.await(timeoutMs, java.util.concurrent.TimeUnit.MILLISECONDS)
                } catch (_: InterruptedException) {
                    if (size == 0 && closed) return -1
                }
            }
            if (size == 0) {
                return if (closed) -1 else 0
            }
            val toRead = minOf(maxLength, size)
            val firstCopy = minOf(toRead, capacityBytes - readPos)
            System.arraycopy(data, readPos, dst, offset, firstCopy)
            val secondCopy = toRead - firstCopy
            if (secondCopy > 0) {
                System.arraycopy(data, 0, dst, offset + firstCopy, secondCopy)
            }
            readPos = (readPos + toRead) % capacityBytes
            size -= toRead
            return toRead
        }
    }

    fun close() {
        lock.withLock {
            closed = true
            notEmpty.signalAll()
        }
    }
}

/**
 * Single-responsibility PCM capture & pipe writer for `:ime` (Table 3.1 / Contract C-3).
 *
 * Strictly enforces:
 * - [AudioCaptureMode.SYSTEM_OWNED_MIC]: NEVER opens [PcmAudioSource] / `AudioRecord`
 *   (prevents mic contention on Android `< 13` / OEM SpeechRecognizer).
 * - [AudioCaptureMode.IME_PIPE_PCM]: opens [PcmAudioSource], writes into a 2s bounded
 *   [PcmRingBuffer] (64,000 bytes @ 16kHz / 16-bit / mono), drains on a dedicated background
 *   IO writer thread into `pcmSinkPipe`, drops oldest frames on overflow & reports
 *   `droppedFrames` via [AsrRouterPort.reportDroppedFrames], closes any local `readPipeFd`
 *   copy immediately, explicitly `close()`s the write pipe on stop to emit `EOF`, and
 *   catches `IOException` / `EPIPE` cleanly without blocking UI or capture threads.
 */
class ImePcmRecorder(
    private val asrRouter: AsrRouterPort,
    private val audioSourceFactory: () -> PcmAudioSource = { AndroidAudioRecordPcmSource() },
    private val ringBufferCapacityBytes: Int = RING_BUFFER_CAPACITY_BYTES,
    private val readChunkBytes: Int = DEFAULT_CHUNK_BYTES,
    private val onPipeError: ((voiceTxnId: Long, captureId: Long, reason: String) -> Unit)? = null,
    private val skipStartupMs: Long = 0L,
    private val whisperModeProvider: () -> Boolean = { false },
    private val monotonicClockMs: () -> Long = { System.nanoTime() / 1_000_000L },
    private val onAudioLevel: ((Float) -> Unit)? = null,
) {
    private val active = AtomicBoolean(false)
    private val stopping = AtomicBoolean(false)
    private val pipeBroken = AtomicBoolean(false)
    private val droppedFramesCounter = AtomicLong(0L)

    @Volatile
    private var currentVoiceTxnId: Long = 0L

    @Volatile
    private var currentCaptureId: Long = 0L

    @Volatile
    private var currentCaptureMode: AudioCaptureMode? = null

    @Volatile
    private var ringBuffer: PcmRingBuffer? = null

    @Volatile
    private var audioSource: PcmAudioSource? = null

    @Volatile
    private var sinkPipe: PcmSinkPipe? = null

    @Volatile
    private var captureThread: Thread? = null

    @Volatile
    private var writerThread: Thread? = null

    val isRecording: Boolean
        get() = active.get()

    val activeCaptureMode: AudioCaptureMode?
        get() = currentCaptureMode

    val totalDroppedFrames: Long
        get() = droppedFramesCounter.get()

    /**
     * Starts capture according to [handle.captureMode].
     *
     * @param sinkPipeOverride optional JVM-testable sink pipe; when null and
     *   `handle.pcmSinkPipe != null`, wraps `handle.pcmSinkPipe` in [ParcelFileDescriptorSinkPipe].
     * @param localReadPipeFd optional local read-end copy to close immediately (Rule ① anti-deadlock).
     * @return `true` if `IME_PIPE_PCM` capture was started, `false` for `SYSTEM_OWNED_MIC`.
     */
    fun start(
        voiceTxnId: Long,
        captureId: Long,
        handle: AsrSessionHandle,
        sinkPipeOverride: PcmSinkPipe? = null,
        localReadPipeFd: Closeable? = null,
    ): Boolean {
        // Rule ①: immediately close any local readPipeFd copy to prevent 64 KB buffer deadlock.
        if (localReadPipeFd != null) {
            try {
                localReadPipeFd.close()
            } catch (_: Throwable) {
            }
        }

        stopAndDrain(joinTimeoutMs = DEFAULT_JOIN_TIMEOUT_MS)

        currentVoiceTxnId = voiceTxnId
        currentCaptureId = captureId
        currentCaptureMode = handle.captureMode
        droppedFramesCounter.set(0L)
        pipeBroken.set(false)
        stopping.set(false)

        if (handle.captureMode == AudioCaptureMode.SYSTEM_OWNED_MIC) {
            // HARD INVARIANT: NEVER open AudioRecord / PcmAudioSource under SYSTEM_OWNED_MIC.
            try {
                sinkPipeOverride?.close()
            } catch (_: Throwable) {
            }
            try {
                handle.pcmSinkPipe?.close()
            } catch (_: Throwable) {
            }
            active.set(false)
            return false
        }

        val pipe: PcmSinkPipe = sinkPipeOverride
            ?: handle.pcmSinkPipe?.let { ParcelFileDescriptorSinkPipe(it) }
            ?: run {
                onPipeError?.invoke(voiceTxnId, captureId, "MISSING_PCM_SINK_PIPE")
                return false
            }

        val buffer = PcmRingBuffer(capacityBytes = ringBufferCapacityBytes, bytesPerFrame = BYTES_PER_FRAME)
        val source = audioSourceFactory()

        ringBuffer = buffer
        sinkPipe = pipe
        audioSource = source
        active.set(true)

        val writer = Thread(
            { runWriterLoop(voiceTxnId, captureId, buffer, pipe) },
            "typeneo-pcm-writer-$captureId",
        ).apply { isDaemon = true }

        val capturer = Thread(
            { runCaptureLoop(voiceTxnId, captureId, source, buffer) },
            "typeneo-pcm-capture-$captureId",
        ).apply { isDaemon = true }

        writerThread = writer
        captureThread = capturer
        writer.start()
        capturer.start()
        return true
    }

    /**
     * Stops capture, drains queued PCM frames to the pipe, and explicitly closes the write pipe
     * to emit `EOF` to the ASR consumer.
     */
    fun stop(joinTimeoutMs: Long = DEFAULT_JOIN_TIMEOUT_MS) {
        stopAndDrain(joinTimeoutMs)
    }

    /**
     * Cancels capture immediately and closes the sink pipe without blocking the caller.
     */
    fun cancel() {
        stopping.set(true)
        active.set(false)
        val buf = ringBuffer
        val src = audioSource
        val pipe = sinkPipe

        try {
            src?.stopRecording()
        } catch (_: Throwable) {
        }
        buf?.close()
        captureThread?.interrupt()
        writerThread?.interrupt()
        try {
            src?.close()
        } catch (_: Throwable) {
        }
        try {
            pipe?.close()
        } catch (_: Throwable) {
        }
        ringBuffer = null
        audioSource = null
        sinkPipe = null
        captureThread = null
        writerThread = null
    }

    private fun stopAndDrain(joinTimeoutMs: Long) {
        val wasActive = active.getAndSet(false)
        if (!wasActive && captureThread == null && writerThread == null && sinkPipe == null) {
            return
        }

        stopping.set(true)
        val src = audioSource
        val buf = ringBuffer
        val cap = captureThread
        val wrt = writerThread
        val pipe = sinkPipe

        try {
            src?.stopRecording()
        } catch (_: Throwable) {
        }
        if (cap != null && cap !== Thread.currentThread()) {
            try {
                cap.join(joinTimeoutMs)
            } catch (_: InterruptedException) {
            }
        }
        buf?.close()
        if (wrt != null && wrt !== Thread.currentThread()) {
            try {
                wrt.join(joinTimeoutMs)
            } catch (_: InterruptedException) {
            }
        }

        // Guarantee cleanup and explicit EOF close on write pipe.
        try {
            src?.close()
        } catch (_: Throwable) {
        }
        try {
            pipe?.close()
        } catch (_: Throwable) {
        }

        ringBuffer = null
        audioSource = null
        sinkPipe = null
        captureThread = null
        writerThread = null
    }

    private fun runCaptureLoop(
        voiceTxnId: Long,
        captureId: Long,
        source: PcmAudioSource,
        buffer: PcmRingBuffer,
    ) {
        val temp = ByteArray(readChunkBytes)
        try {
            source.startRecording()
            val captureStartMs = monotonicClockMs()
            var lastLevelEmitMs = captureStartMs - LEVEL_METERING_INTERVAL_MS
            while (active.get() && !stopping.get() && !pipeBroken.get()) {
                val read = source.read(temp, 0, temp.size)
                if (read > 0) {
                    val levelCallback = onAudioLevel
                    val needsClock = skipStartupMs > 0L || levelCallback != null
                    val nowMs = if (needsClock) monotonicClockMs() else 0L
                    if (skipStartupMs > 0L && (nowMs - captureStartMs) < skipStartupMs) {
                        continue
                    }
                    if (levelCallback != null && (nowMs - lastLevelEmitMs) >= LEVEL_METERING_INTERVAL_MS) {
                        lastLevelEmitMs = nowMs
                        val rms = PcmAudioPreProcessor.computeNormalizedRms(temp, read)
                        runCatching { levelCallback(rms) }
                    }
                    val droppedNow = if (whisperModeProvider()) {
                        val boosted = PcmAudioPreProcessor.boostLivePcm16Le(temp, 0, read)
                        buffer.write(boosted, 0, boosted.size)
                    } else {
                        buffer.write(temp, 0, read)
                    }
                    if (droppedNow > 0L) {
                        val total = droppedFramesCounter.addAndGet(droppedNow)
                        asrRouter.reportDroppedFrames(voiceTxnId, captureId, total)
                    }
                } else if (read < 0) {
                    break
                }
            }
        } catch (_: Throwable) {
            // Capture loop must never crash the IME process.
        } finally {
            try {
                source.stopRecording()
            } catch (_: Throwable) {
            }
            try {
                source.close()
            } catch (_: Throwable) {
            }
            buffer.close()
        }
    }

    private fun runWriterLoop(
        voiceTxnId: Long,
        captureId: Long,
        buffer: PcmRingBuffer,
        pipe: PcmSinkPipe,
    ) {
        val temp = ByteArray(readChunkBytes)
        try {
            while (true) {
                val read = buffer.readBlocking(temp, 0, temp.size, timeoutMs = 100L)
                if (read > 0) {
                    pipe.write(temp, 0, read)
                    pipe.flush()
                } else if (read < 0) {
                    break
                }
            }
        } catch (ex: IOException) {
            handlePipeFailure(voiceTxnId, captureId, ex, pipe)
        } catch (ex: Throwable) {
            handlePipeFailure(voiceTxnId, captureId, ex, pipe)
        } finally {
            // Explicitly close write pipe to emit EOF to consumer.
            try {
                pipe.close()
            } catch (_: Throwable) {
            }
        }
    }

    private fun handlePipeFailure(
        voiceTxnId: Long,
        captureId: Long,
        error: Throwable,
        pipe: PcmSinkPipe,
    ) {
        if (!pipeBroken.compareAndSet(false, true)) return
        active.set(false)
        stopping.set(true)
        try {
            pipe.close()
        } catch (_: Throwable) {
        }
        ringBuffer?.close()
        val msg = error.message.orEmpty()
        val reason = if (msg.contains("EPIPE", ignoreCase = true) || msg.contains("Broken pipe", ignoreCase = true)) {
            "PIPE_EPIPE"
        } else {
            "PIPE_IO_ERROR: ${msg.ifBlank { error.javaClass.simpleName }}"
        }
        onPipeError?.invoke(voiceTxnId, captureId, reason)
    }

    companion object {
        const val SAMPLE_RATE_HZ: Int = 16_000
        const val CHANNEL_COUNT: Int = 1
        const val BYTES_PER_SAMPLE: Int = 2
        const val BYTES_PER_FRAME: Int = CHANNEL_COUNT * BYTES_PER_SAMPLE
        const val RING_BUFFER_SECONDS: Int = 2
        const val RING_BUFFER_CAPACITY_BYTES: Int = SAMPLE_RATE_HZ * BYTES_PER_FRAME * RING_BUFFER_SECONDS // 64,000 bytes
        const val DEFAULT_CHUNK_BYTES: Int = 1_280 // 40ms @ 16kHz 16-bit mono
        const val DEFAULT_JOIN_TIMEOUT_MS: Long = 500L
        internal const val LEVEL_METERING_INTERVAL_MS: Long = 45L
    }
}
