package com.typeneo.dict

import android.content.Context
import com.typeneo.settings.ExtraImePrefsStore
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

data class HotwordSource(
    val name: String,
    val url: String,
)

sealed interface DailyHotwordsSyncResult {
    data class Updated(
        val wordCount: Int,
        val sourcesSucceeded: List<String>,
        val timestampMs: Long,
    ) : DailyHotwordsSyncResult

    data class Skipped(val reason: String) : DailyHotwordsSyncResult
    data class Failed(val reason: String) : DailyHotwordsSyncResult
}

/**
 * Fetches daily trending hot words & memes from public boards (Baidu HotBoard, Toutiao HotBoard,
 * Bilibili Hotword, plus an optional custom mirror URL), extracts clean 2..=6 pure Hanzi terms,
 * encodes them locally with [HanziXiaoheEncoder], and replaces the dedicated `daily_hotwords.tnshd1`
 * shard.
 *
 * Strictly opt-in (`dailyHotwordsEnabled` defaults to `false`). Never throws uncaught exceptions.
 */
class DailyHotwordsUpdater(
    private val prefsStore: ExtraImePrefsStore,
    private val encoder: HanziXiaoheEncoder,
    private val dictRepositoryProvider: () -> RustPersonalDictRepository?,
    private val client: OkHttpClient = defaultHttpClient(),
    private val sources: List<HotwordSource> = DEFAULT_SOURCES,
    private val clockMs: () -> Long = { System.currentTimeMillis() },
) {
    private val inFlight = AtomicBoolean(false)

    /**
     * Automatically refreshes if enabled, not incognito, and >= 24 hours have passed since last sync.
     */
    fun refreshIfDue(
        context: Context,
        incognito: Boolean = false,
    ): DailyHotwordsSyncResult {
        if (!prefsStore.dailyHotwordsEnabled.value) {
            return DailyHotwordsSyncResult.Skipped("未开启每日热词更新")
        }
        if (incognito) {
            return DailyHotwordsSyncResult.Skipped("隐私/无痕模式跳过更新")
        }
        val now = clockMs()
        val last = prefsStore.dailyHotwordsLastUpdatedMs.value
        if (last > 0L && now - last < REFRESH_INTERVAL_MS) {
            return DailyHotwordsSyncResult.Skipped("距离上次更新未满 24 小时")
        }
        return refreshInternal(context)
    }

    /**
     * Manually fetches and compiles `daily_hotwords.tnshd1`, coalescing concurrent triggers.
     */
    fun refreshNow(context: Context): DailyHotwordsSyncResult =
        refreshInternal(context)

    private fun refreshInternal(context: Context): DailyHotwordsSyncResult {
        if (!inFlight.compareAndSet(false, true)) {
            return DailyHotwordsSyncResult.Skipped("正在更新中，请稍候")
        }
        return try {
            val repo = dictRepositoryProvider()
                ?: return DailyHotwordsSyncResult.Failed("词库引擎尚未就绪")
            val (lines, succeeded, lastError) = fetchMergedLines()
            if (succeeded.isEmpty() && lines.isEmpty()) {
                val msg = if (lastError.isNotBlank()) "未能获取热词：$lastError" else "未从热搜源提取到有效中文词条"
                return DailyHotwordsSyncResult.Failed(msg)
            }
            if (lines.isEmpty()) {
                return DailyHotwordsSyncResult.Failed("提取到的热词无法完成双拼编码")
            }
            val res = repo.replaceDailyHotwordsShard(
                context = context,
                lines = lines,
                enabled = prefsStore.dailyHotwordsEnabled.value,
            )
            when (res) {
                is DictImportExecutionResult.Success -> {
                    // Close the race window where the user disables the switch while importDict runs.
                    if (!prefsStore.dailyHotwordsEnabled.value) {
                        repo.setDailyHotwordsShardEnabled(false)
                    }
                    val now = clockMs()
                    prefsStore.recordDailyHotwordsSync(now, res.wordCount)
                    DailyHotwordsSyncResult.Updated(
                        wordCount = res.wordCount,
                        sourcesSucceeded = succeeded,
                        timestampMs = now,
                    )
                }
                is DictImportExecutionResult.Failed -> DailyHotwordsSyncResult.Failed(res.reason)
            }
        } catch (t: Throwable) {
            DailyHotwordsSyncResult.Failed("热词更新异常：${t.message ?: t::class.java.simpleName}")
        } finally {
            inFlight.set(false)
        }
    }

    internal data class FetchOutcome(
        val lines: List<String>,
        val succeededSources: List<String>,
        val lastError: String,
    )

    internal fun fetchMergedLines(): FetchOutcome {
        val activeSources = buildList {
            val customUrl = prefsStore.dailyHotwordsCustomUrl.value.trim()
            if (customUrl.startsWith("http://") || customUrl.startsWith("https://")) {
                add(HotwordSource("自定义源", customUrl))
            }
            addAll(sources)
        }
        val mergedRaw = LinkedHashSet<String>()
        val succeeded = mutableListOf<String>()
        var lastError = ""
        for (src in activeSources) {
            val body = runCatching { fetchBody(src.url) }
                .onFailure { t -> lastError = t.message ?: t::class.java.simpleName }
                .getOrNull() ?: continue
            val extracted = extractHotTermsFromJson(body)
            if (extracted.isNotEmpty()) {
                succeeded.add(src.name)
                mergedRaw.addAll(extracted)
            }
        }
        val lines = if (mergedRaw.isEmpty()) {
            emptyList()
        } else {
            rankAndFormatHotwordLines(mergedRaw.toList(), encoder, MAX_TERMS)
        }
        return FetchOutcome(lines, succeeded, lastError)
    }

    private fun fetchBody(url: String): String {
        val req = Request.Builder()
            .url(url)
            .header("User-Agent", "Mozilla/5.0 (Linux; Android 14) TypeNeoIME/1.0")
            .header("Accept", "application/json, text/plain, */*")
            .get()
            .build()
        client.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) {
                error("HTTP ${resp.code}")
            }
            val body = resp.body ?: return ""
            val contentLen = body.contentLength()
            if (contentLen > MAX_RESPONSE_BYTES) {
                error("响应体过大 ($contentLen bytes)")
            }
            val src = body.source()
            src.request(MAX_RESPONSE_BYTES + 1L)
            if (src.buffer.size > MAX_RESPONSE_BYTES) {
                error("响应体超过限制 ($MAX_RESPONSE_BYTES bytes)")
            }
            return src.readUtf8()
        }
    }

    companion object {
        const val SHARD_FILE_NAME: String = "daily_hotwords.tnshd1"
        const val REFRESH_INTERVAL_MS: Long = 24L * 3600L * 1000L
        const val MAX_TERMS: Int = 400
        const val FREQ_MAX: Int = 1100
        const val FREQ_MIN: Int = 500
        private const val MAX_RESPONSE_BYTES: Long = 2L * 1024L * 1024L

        val DEFAULT_SOURCES: List<HotwordSource> = listOf(
            HotwordSource("百度热搜", "https://top.baidu.com/api/board?platform=wise&tab=realtime"),
            HotwordSource("头条热榜", "https://www.toutiao.com/hot-event/hot-board/?origin=toutiao_pc"),
            HotwordSource("B站热搜", "https://s.search.bilibili.com/main/hotword"),
        )

        private val PURE_HANZI_2_6 = Regex("^[\\u4e00-\\u9fff]{2,6}$")
        private val SPLIT_DELIMS = Regex("[《》「」『』“”\"'‘’：:，,！!？?·•、；;。()（）\\[\\]【】<>\\s/\\\\|—–\\-~]+")
        private val NON_HANZI_CHUNK = Regex("[^\\u4e00-\\u9fff]+")

        private val STOPWORDS: Set<String> = setOf(
            "视频", "图片", "新闻", "头条", "最新", "刚刚", "突发", "快讯",
            "回应", "回复", "官方", "通报", "公告", "通知", "报道", "消息",
            "今日", "今天", "昨天", "明天", "今年", "去年", "目前", "此前",
            "网友", "热议", "曝光", "辟谣", "真相", "现场", "直播", "完整版",
            "点击", "查看", "详情", "更多", "我们", "他们", "她们", "自己",
            "什么", "怎么", "为何", "为什么", "如何", "哪些", "这个", "那个",
            "正在", "已经", "开始", "结束", "发生", "出现", "表示", "认为",
            "发现", "引发", "关注", "话题", "热搜", "榜单", "排行", "置顶",
        )

        private val REJECT_PREFIXES: List<String> = listOf(
            "独家", "最新", "刚刚", "突发", "官方", "央视", "人民日报", "新华社", "快讯",
        )

        fun isDailyHotwordsShard(shardIdOrPath: String): Boolean {
            val normalized = shardIdOrPath.replace('\\', '/').lowercase()
            val name = normalized.substringAfterLast('/')
            return name == SHARD_FILE_NAME.lowercase() || normalized.contains(SHARD_FILE_NAME.lowercase())
        }

        fun defaultHttpClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(6, TimeUnit.SECONDS)
            .readTimeout(6, TimeUnit.SECONDS)
            .writeTimeout(6, TimeUnit.SECONDS)
            .callTimeout(10, TimeUnit.SECONDS)
            .build()

        /**
         * Cleans a raw hot-search title or phrase into 2..=6 char pure Hanzi candidate terms.
         */
        fun cleanAndSegmentHotTerm(raw: String): List<String> {
            val trimmed = raw.trim()
            if (trimmed.isEmpty()) return emptyList()
            if (PURE_HANZI_2_6.matches(trimmed)) {
                return if (isAllowedTerm(trimmed)) listOf(trimmed) else emptyList()
            }
            val out = LinkedHashSet<String>()
            val segments = trimmed.split(SPLIT_DELIMS)
            for (seg in segments) {
                val s = seg.trim()
                if (s.isEmpty()) continue
                if (PURE_HANZI_2_6.matches(s)) {
                    if (isAllowedTerm(s)) out.add(s)
                    continue
                }
                // Extract embedded pure-Hanzi sub-chunks of length 2..6 when mixed with ASCII/digits.
                for (sub in s.split(NON_HANZI_CHUNK)) {
                    val t = sub.trim()
                    if (PURE_HANZI_2_6.matches(t) && isAllowedTerm(t)) {
                        out.add(t)
                    }
                }
            }
            return out.toList()
        }

        private fun isAllowedTerm(term: String): Boolean {
            if (!PURE_HANZI_2_6.matches(term)) return false
            if (term in STOPWORDS) return false
            if (REJECT_PREFIXES.any { term.startsWith(it) }) return false
            return true
        }

        /**
         * Parses Baidu HotBoard, Toutiao HotBoard, Bilibili Hotword, generic JSON arrays,
         * or plain newline-delimited text into cleaned 2..=6 char pure Hanzi terms.
         */
        fun extractHotTermsFromJson(payload: String): List<String> {
            val trimmed = payload.trim()
            if (trimmed.isEmpty()) return emptyList()

            val rawCandidates = LinkedHashSet<String>()
            val parsedAsJson = when {
                trimmed.startsWith("{") -> runCatching {
                    val root = JSONObject(trimmed)
                    extractFromRootObject(root, rawCandidates)
                }.isSuccess
                trimmed.startsWith("[") -> runCatching {
                    val arr = JSONArray(trimmed)
                    extractFromArray(arr, rawCandidates)
                }.isSuccess
                else -> false
            }

            if (!parsedAsJson) {
                // Plain newline text fallback (for custom mirror URLs)
                for (line in trimmed.lineSequence()) {
                    val t = line.trim().substringBefore('\t').trim()
                    if (t.isNotEmpty() && !t.startsWith("#")) {
                        rawCandidates.add(t)
                    }
                }
            }

            val cleaned = LinkedHashSet<String>()
            for (raw in rawCandidates) {
                cleaned.addAll(cleanAndSegmentHotTerm(raw))
            }
            return cleaned.toList()
        }

        private fun extractFromRootObject(root: JSONObject, out: MutableSet<String>) {
            // 1. Baidu HotBoard: data.cards[*].content[*].word / desc (supports nested content[*] used by wise board)
            val dataObj = root.optJSONObject("data")
            if (dataObj != null) {
                val cards = dataObj.optJSONArray("cards")
                if (cards != null) {
                    for (i in 0 until cards.length()) {
                        val card = cards.optJSONObject(i) ?: continue
                        val content = card.optJSONArray("content") ?: continue
                        extractFromBaiduContentArray(content, out)
                    }
                }
                // Optional nested list/items inside data object
                dataObj.optJSONArray("list")?.let { extractFromArray(it, out) }
            }

            // 2. Toutiao HotBoard: data[*].Title (or generic data[*])
            val dataArr = root.optJSONArray("data")
            if (dataArr != null) {
                extractFromArray(dataArr, out)
            }

            // 3. Bilibili Hotword: list[*].keyword / show_name
            val listArr = root.optJSONArray("list")
            if (listArr != null) {
                extractFromArray(listArr, out)
            }

            // 4. Generic top-level words / items arrays
            root.optJSONArray("words")?.let { extractFromArray(it, out) }
            root.optJSONArray("items")?.let { extractFromArray(it, out) }
        }

        private fun extractFromBaiduContentArray(arr: JSONArray, out: MutableSet<String>) {
            for (j in 0 until arr.length()) {
                val item = arr.optJSONObject(j) ?: continue
                addIfNonBlank(out, optNonNullString(item, "word"))
                addIfNonBlank(out, optNonNullString(item, "query"))
                addIfNonBlank(out, optNonNullString(item, "desc"))
                val nested = item.optJSONArray("content")
                if (nested != null) {
                    extractFromBaiduContentArray(nested, out)
                }
            }
        }

        private fun extractFromArray(arr: JSONArray, out: MutableSet<String>) {
            for (i in 0 until arr.length()) {
                val elem = arr.opt(i) ?: continue
                when (elem) {
                    is String -> addIfNonBlank(out, elem)
                    is JSONObject -> {
                        addIfNonBlank(out, optNonNullString(elem, "Title"))
                        addIfNonBlank(out, optNonNullString(elem, "title"))
                        addIfNonBlank(out, optNonNullString(elem, "word"))
                        addIfNonBlank(out, optNonNullString(elem, "keyword"))
                        addIfNonBlank(out, optNonNullString(elem, "show_name"))
                        addIfNonBlank(out, optNonNullString(elem, "name"))
                        addIfNonBlank(out, optNonNullString(elem, "query"))
                    }
                }
            }
        }

        private fun optNonNullString(obj: JSONObject, key: String): String? =
            if (obj.has(key) && !obj.isNull(key)) obj.opt(key) as? String else null

        private fun addIfNonBlank(out: MutableSet<String>, value: String?) {
            val v = value?.trim().orEmpty()
            if (v.isNotEmpty() && !v.startsWith("http://") && !v.startsWith("https://")) {
                out.add(v)
            }
        }

        /**
         * Deduplicates, encodes via [HanziXiaoheEncoder], caps to [maxTerms], and assigns
         * descending frequencies from [FREQ_MAX] down to [FREQ_MIN].
         */
        fun rankAndFormatHotwordLines(
            rawTerms: List<String>,
            encoder: HanziXiaoheEncoder,
            maxTerms: Int = MAX_TERMS,
        ): List<String> {
            val encoded = LinkedHashMap<String, String>()
            for (raw in rawTerms) {
                if (encoded.size >= maxTerms) break
                for (term in cleanAndSegmentHotTerm(raw)) {
                    if (encoded.size >= maxTerms) break
                    if (encoded.containsKey(term)) continue
                    val code = encoder.encodeWord(term) ?: continue
                    if (code.length == term.length * 2) {
                        encoded[term] = code
                    }
                }
            }
            if (encoded.isEmpty()) return emptyList()
            val total = encoded.size
            val denom = (total - 1).coerceAtLeast(1)
            return encoded.entries.mapIndexed { idx, (word, code) ->
                val freq = FREQ_MAX - ((idx * (FREQ_MAX - FREQ_MIN)) / denom)
                "$word\t$code\t${freq.coerceIn(FREQ_MIN, FREQ_MAX)}"
            }
        }
    }
}
