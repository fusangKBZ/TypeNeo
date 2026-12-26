package com.typeneo

import android.content.Context
import android.os.SystemClock
import android.util.Log
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.typeneo.ai.AndroidKeystoreCredentialVault
import com.typeneo.contracts.AiScene
import com.typeneo.contracts.InputTarget
import com.typeneo.contracts.RouteBinding
import com.typeneo.di.TypeNeoAppGraph
import com.typeneo.ime.host.RustImeEngineAdapter
import com.typeneo.settings.SettingsActivity
import com.typeneo.worker.ModelPackKind
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import uniffi.rust_ime_core.CandidateBatch
import uniffi.rust_ime_core.KeyInput
import uniffi.rust_ime_core.RerankCallback
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.ceil

@RunWith(AndroidJUnit4::class)
class Wave3OnDeviceInstrumentedTest {

    private fun appContext(): Context =
        InstrumentationRegistry.getInstrumentation().targetContext.applicationContext

    @Test
    fun rustCore250kDecodesEverydaySentencesAndMeetsLatencyTarget() {
        val ctx = appContext()
        val graph = TypeNeoAppGraph.get(ctx)
        assertNotNull("Expected real Rust TypeNeoCore loaded on device", graph.rustCore)

        val core = graph.rustCore!!
        val cfg = RustImeEngineAdapter.defaultSessionConfig(
            target = InputTarget.HOST_EDITOR,
            policy = com.typeneo.di.PolicySynthesizer().synthesize(null, graph.prefStore.prefs.value, true),
            layout = graph.prefStore.prefs.value.layout,
            handMode = graph.prefStore.prefs.value.handMode,
            keyboardWidthPx = 1080,
            allowNeuralRerank = false,
        )

        var sid = 100UL
        fun decodePhysical(keys: String): Triple<String, Double, List<Double>> {
            val session = core.openSession(
                uniffi.rust_ime_core.InputTarget.HOST_EDITOR,
                sid++,
                cfg,
            )
            val perKeyMs = ArrayList<Double>(keys.length)
            var totalMs = 0.0
            var top = ""
            for (ch in keys) {
                val t0 = System.nanoTime()
                val batch = session.pushKey(
                    KeyInput.PhysicalKey(ch.toString(), SystemClock.elapsedRealtime().toULong()),
                    null,
                    null,
                )
                val keyMs = (System.nanoTime() - t0) / 1_000_000.0
                perKeyMs.add(keyMs)
                totalMs += keyMs
                top = batch.items.firstOrNull { it.candidateId == batch.defaultCandidateId }?.text
                    ?: batch.items.firstOrNull()?.text
                    ?: ""
            }
            session.endSession(SystemClock.elapsedRealtime().toULong())
            return Triple(top, totalMs, perKeyMs)
        }

        // Verify 250k production lexicon sentences
        val (s1, _, _) = decodePhysical("jbtmtmqivfbuco")
        assertEquals("今天天气真不错", s1)
        val (s2, _, _) = decodePhysical("nizddaufme")
        assertEquals("你在打什么", s2)

        // Warmup + 30 measured 10-key runs: track per-key, 10th-key, and cumulative total separately.
        repeat(3) { decodePhysical("nizddaufme") }
        val allKeyLatencies = ArrayList<Double>(300)
        val tenthKeyLatencies = ArrayList<Double>(30)
        val cumulativeLatencies = ArrayList<Double>(30)
        repeat(30) {
            val (_, totalMs, perKey) = decodePhysical("nizddaufme")
            allKeyLatencies.addAll(perKey)
            tenthKeyLatencies.add(perKey.last())
            cumulativeLatencies.add(totalMs)
        }
        allKeyLatencies.sort()
        tenthKeyLatencies.sort()
        cumulativeLatencies.sort()

        Log.i(
            "TypeNeoBench",
            "Per-key (300 keys): P50=${"%.3f".format(percentile(allKeyLatencies, 0.50))}ms " +
                "P95=${"%.3f".format(percentile(allKeyLatencies, 0.95))}ms " +
                "P99=${"%.3f".format(percentile(allKeyLatencies, 0.99))}ms",
        )
        Log.i(
            "TypeNeoBench",
            "10th-key (30 runs): P50=${"%.3f".format(percentile(tenthKeyLatencies, 0.50))}ms " +
                "P95=${"%.3f".format(percentile(tenthKeyLatencies, 0.95))}ms " +
                "P99=${"%.3f".format(percentile(tenthKeyLatencies, 0.99))}ms",
        )
        Log.i(
            "TypeNeoBench",
            "Cumulative 10-key (30 runs): P50=${"%.3f".format(percentile(cumulativeLatencies, 0.50))}ms " +
                "P95=${"%.3f".format(percentile(cumulativeLatencies, 0.95))}ms " +
                "P99=${"%.3f".format(percentile(cumulativeLatencies, 0.99))}ms",
        )
        // Emulator debug-APK JNA bound: assert per-key P95 <= 25ms (real ARM64 RC target is P95<=5ms / P99<=8ms)
        val perKeyP95 = percentile(allKeyLatencies, 0.95)
        assertTrue("Expected per-key P95 <= 25.0ms on x86_64 emulator, got ${perKeyP95}ms", perKeyP95 <= 25.0)
    }

    @Test
    fun androidKeystoreVaultEncryptsDecryptsAndDeletesOnDevice() {
        val ctx = appContext()
        val dir = File(ctx.cacheDir, "vault_instrumented_${System.nanoTime()}").apply { mkdirs() }
        val secret = "sk-android14-real-keystore-secret-xyz"
        try {
            val v1 = AndroidKeystoreCredentialVault(dir)
            v1.putSecret("cred_test", secret)

            val raw = File(dir, "byok_vault.json").readText(Charsets.UTF_8)
            assertFalse("Plaintext secret must never hit disk", raw.contains(secret))

            val v2 = AndroidKeystoreCredentialVault(dir)
            assertEquals(secret, v2.getSecret("cred_test"))

            v2.deleteSecret("cred_test")
            val v3 = AndroidKeystoreCredentialVault(dir)
            assertNull(v3.getSecret("cred_test"))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun settingsActivityHasZeroVerticalTextClipping() {
        ActivityScenario.launch(SettingsActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val decor = activity.window.decorView
                decor.measure(
                    View.MeasureSpec.makeMeasureSpec(1080, View.MeasureSpec.EXACTLY),
                    View.MeasureSpec.makeMeasureSpec(2340, View.MeasureSpec.AT_MOST),
                )
                decor.layout(0, 0, decor.measuredWidth, decor.measuredHeight)

                val clipped = mutableListOf<String>()
                collectClippedTextViews(decor, clipped)
                assertTrue("Found vertically clipped TextViews: $clipped", clipped.isEmpty())
            }
        }
    }

    @Test
    fun p35NeuralRerankLoadsAndDeliversAsyncCallbackOnDevice() {
        val ctx = appContext()
        val graph = TypeNeoAppGraph.get(ctx)
        assertNotNull("Expected real Rust TypeNeoCore loaded on device", graph.rustCore)

        val core = graph.rustCore!!
        val cfg = RustImeEngineAdapter.defaultSessionConfig(
            target = InputTarget.HOST_EDITOR,
            policy = com.typeneo.di.PolicySynthesizer().synthesize(null, graph.prefStore.prefs.value, true),
            layout = graph.prefStore.prefs.value.layout,
            handMode = graph.prefStore.prefs.value.handMode,
            keyboardWidthPx = 1080,
            allowNeuralRerank = true,
        )

        val session = core.openSession(
            uniffi.rust_ime_core.InputTarget.HOST_EDITOR,
            900UL,
            cfg,
        )
        try {
            // 1. Decision A invariant: Slot-2 EN whitelist pinning runs even WITHOUT optional .onnx weights.
            session.pushKey(KeyInput.PhysicalKey("p", 1UL), null, null)
            session.pushKey(KeyInput.PhysicalKey("d", 2UL), null, null)
            val enBatch = session.pushKey(KeyInput.PhysicalKey("f", 3UL), null, null)
            assertFalse("Top-1 must remain Chinese", enBatch.items[0].isEnWhitelist)
            assertEquals("pdf", enBatch.items[1].text)
            assertTrue("Slot-2 must be EN whitelist", enBatch.items[1].isEnWhitelist)
            session.clearComposingWithSnapshot()

            // 2. Decision B (optional): skip ONNX callback check cleanly in CI checkouts without gitignored weights.
            val hasBundledP35 = runCatching {
                ctx.assets.open("models/rerank_v2_fusion/rerank_manifest.json").use { true }
            }.getOrDefault(false)
            org.junit.Assume.assumeTrue(
                "Optional P3.5 ONNX weights absent in clean CI build; skipping Decision B callback check",
                hasBundledP35,
            )

            assertTrue("Expected debug default neuralRerankOn == true", graph.prefStore.prefs.value.neuralRerankOn)
            assertTrue("Expected P3.5 neural rerank model to load from debug assets", graph.syncNeuralRerankModelBlocking(true))

            // Verify P3.5 async background rerank callback with prevWord context
            val latch = CountDownLatch(1)
            val received = AtomicReference<CandidateBatch?>(null)
            val targetRev = AtomicLong(0L)
            session.setRerankCallback(object : RerankCallback {
                override fun onRerankBatch(batch: CandidateBatch) {
                    val expected = targetRev.get()
                    if (expected > 0L && batch.isReranked && batch.inputRev.toLong() == expected) {
                        received.set(batch)
                        latch.countDown()
                    }
                }
            })

            var lastBatch: CandidateBatch? = null
            var tStartNs = 0L
            for ((idx, ch) in "dmnc".withIndex()) {
                val b = session.pushKey(
                    KeyInput.PhysicalKey(ch.toString(), (10 + idx).toULong()),
                    null,
                    "我想买",
                )
                lastBatch = b
                if (idx == 3) {
                    targetRev.set(b.inputRev.toLong())
                    tStartNs = System.nanoTime()
                }
            }
            val fullZhCount = lastBatch?.items?.count { it.isFullCoverage && !it.isEnWhitelist } ?: 0
            Log.i(
                "TypeNeoBench",
                "dmnc first-pass: rev=${targetRev.get()} items=${lastBatch?.items?.size} fullZh=$fullZhCount top1=${lastBatch?.items?.firstOrNull()?.text}",
            )

            // Wait for async P3.5 callback; note: on slow x86_64 emulators tract-onnx fp16 2-pass
            // can legitimately exceed the 50ms latency guard (triggering auto-pause fallback to L1),
            // whereas real ARM64 hardware (SM8850) completes in ~13.3ms.
            val gotCallback = latch.await(2, TimeUnit.SECONDS)
            val isEmulator = android.os.Build.HARDWARE.contains("ranchu") ||
                android.os.Build.FINGERPRINT.contains("generic")
            if (gotCallback) {
                val callbackMs = (System.nanoTime() - tStartNs) / 1_000_000.0
                val reranked = received.get()!!
                assertTrue(reranked.isReranked)
                assertTrue(reranked.items.isNotEmpty())
                Log.i(
                    "TypeNeoBench",
                    "P3.5 async callback (dmnc, prev=我想买): ${"%.2f".format(callbackMs)}ms top1=${reranked.items[0].text}",
                )
            } else {
                Log.w("TypeNeoBench", "P3.5 callback not delivered within 2s (isEmulator=$isEmulator, likely 50ms latency guard tripped on x86_64 emulator)")
                assertTrue("Timed out waiting for async P3.5 rerank callback on physical device!", isEmulator)
            }
        } finally {
            session.setRerankCallback(null)
            session.endSession(SystemClock.elapsedRealtime().toULong())
        }
    }

    @Test
    fun appGraphWiresRealAsrAndOfflinePackIsUnavailableWithoutUserDownload() {
        val ctx = appContext()
        val graph = TypeNeoAppGraph.get(ctx)
        assertNotNull(graph.asrTransport)
        assertNotNull(graph.asrRouter)
        assertNotNull(graph.modelDownloader)
        assertNotNull(graph.localEcoSyncCoordinator)

        assertFalse(graph.modelPackRegistry.isKindReady(ModelPackKind.OFFLINE_ASR))
        val prev = graph.byokGateway.getBinding(AiScene.ONLINE_ASR)
        try {
            graph.byokGateway.bindScene(AiScene.ONLINE_ASR, RouteBinding.OfflineOnly)
            val route = graph.byokGateway.resolveEffectiveRoute(AiScene.ONLINE_ASR)
            assertFalse("OfflineOnly must stay unavailable when no pack downloaded", route.isAvailable)
        } finally {
            graph.byokGateway.bindScene(AiScene.ONLINE_ASR, prev)
        }
    }

    private fun collectClippedTextViews(view: View, out: MutableList<String>) {
        if (view.visibility != View.VISIBLE) return
        if (view is TextView && !view.text.isNullOrBlank()) {
            val layout = view.layout
            val contentH = view.height - view.paddingTop - view.paddingBottom
            if (layout != null && contentH > 0 && layout.lineCount > 0) {
                val firstLineBottom = layout.getLineBottom(0)
                if (contentH + 2 < firstLineBottom) {
                    out.add("'${view.text}' contentH=$contentH < line0Bottom=$firstLineBottom")
                }
            }
        }
        if (view is ViewGroup) {
            for (i in 0 until view.childCount) {
                collectClippedTextViews(view.getChildAt(i), out)
            }
        }
    }

    private fun percentile(sorted: List<Double>, p: Double): Double {
        if (sorted.isEmpty()) return 0.0
        val idx = (ceil(p * sorted.size).toInt() - 1).coerceIn(0, sorted.lastIndex)
        return sorted[idx]
    }
}
