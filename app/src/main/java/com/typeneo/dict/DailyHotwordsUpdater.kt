package com.typeneo.dict

import android.content.Context
import com.typeneo.settings.ExtraImePrefsStore
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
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
 * Fetches daily trending hot words & memes from public boards (Bilibili Hotword, Douyin HotSearch,
 * Baidu HotBoard, Toutiao HotBoard, plus an optional custom mirror URL), extracts clean 2..=6 pure
 * Hanzi terms, merges them into a 30-day rolling pool with noise filtering, encodes them locally
 * with [HanziXiaoheEncoder], and replaces the dedicated `daily_hotwords.tnshd1` shard.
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
            val poolFile = File(File(context.filesDir, "shards"), POOL_FILE_NAME)
            val existingPool = loadRollingPool(poolFile)
            val (freshTerms, succeeded, lastError) = fetchMergedTerms()
            if (succeeded.isEmpty() && freshTerms.isEmpty()) {
                val msg = if (lastError.isNotBlank()) "未能获取热词：$lastError" else "未从热搜源提取到有效中文词条"
                return DailyHotwordsSyncResult.Failed(msg)
            }
            val now = clockMs()
            val merged = mergeRollingPool(existingPool, freshTerms, now)
            val lines = rankAndFormatHotwordLines(merged.map { it.word }, encoder, MAX_TERMS)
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
                    saveRollingPoolAtomically(poolFile, merged)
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

    internal data class RawFetchOutcome(
        val terms: List<String>,
        val succeededSources: List<String>,
        val lastError: String,
    )

    internal data class FetchOutcome(
        val lines: List<String>,
        val succeededSources: List<String>,
        val lastError: String,
    )

    internal fun fetchMergedTerms(): RawFetchOutcome {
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
        return RawFetchOutcome(mergedRaw.toList(), succeeded, lastError)
    }

    internal fun fetchMergedLines(): FetchOutcome {
        val raw = fetchMergedTerms()
        val lines = if (raw.terms.isEmpty()) {
            emptyList()
        } else {
            rankAndFormatHotwordLines(raw.terms, encoder, MAX_TERMS)
        }
        return FetchOutcome(lines, raw.succeededSources, raw.lastError)
    }

    private fun loadRollingPool(poolFile: File): List<RollingHotwordEntry> =
        runCatching {
            if (!poolFile.isFile) emptyList() else parseRollingPool(poolFile.readText(Charsets.UTF_8))
        }.getOrDefault(emptyList())

    private fun saveRollingPoolAtomically(poolFile: File, entries: List<RollingHotwordEntry>) {
        runCatching {
            val parent = poolFile.parentFile ?: return
            if (!parent.exists()) parent.mkdirs()
            val tmp = File(parent, "${poolFile.name}.tmp")
            val json = serializeRollingPool(entries)
            tmp.writeText(json, Charsets.UTF_8)
            if (!tmp.renameTo(poolFile)) {
                poolFile.writeText(json, Charsets.UTF_8)
                tmp.delete()
            }
        }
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

    internal data class RollingHotwordEntry(
        val word: String,
        val lastSeenMs: Long,
        val hits: Int,
    )

    companion object {
        const val SHARD_FILE_NAME: String = "daily_hotwords.tnshd1"
        const val POOL_FILE_NAME: String = "daily_hotwords_pool.json"
        const val REFRESH_INTERVAL_MS: Long = 24L * 3600L * 1000L
        const val POOL_TTL_MS: Long = 30L * 24L * 3600L * 1000L
        const val MAX_TERMS: Int = 600
        const val MAX_POOL_TERMS: Int = 800
        const val FREQ_MAX: Int = 1100
        const val FREQ_MIN: Int = 500
        private const val DAY_MS: Long = 24L * 3600L * 1000L
        private const val MAX_RESPONSE_BYTES: Long = 2L * 1024L * 1024L

        val DEFAULT_SOURCES: List<HotwordSource> = listOf(
            HotwordSource("B站热搜", "https://s.search.bilibili.com/main/hotword"),
            HotwordSource("抖音热榜", "https://www.iesdouyin.com/web/api/v2/hotsearch/billboard/word/"),
            HotwordSource("百度热搜", "https://top.baidu.com/api/board?platform=wise&tab=realtime"),
            HotwordSource("头条热榜", "https://www.toutiao.com/hot-event/hot-board/?origin=toutiao_pc"),
        )

        private val PURE_HANZI_2_6 = Regex("^[\\u4e00-\\u9fff]{2,6}$")
        private val SPLIT_DELIMS = Regex("[《》「」『』“”\"'‘’：:，,！!？?·•、；;。()（）\\[\\]【】<>\\s/\\\\|—–\\-~]+")
        private val NON_HANZI_CHUNK = Regex("[^\\u4e00-\\u9fff]+")
        private val YAML_KV_LINE = Regex("^[A-Za-z_][A-Za-z0-9_.-]*\\s*:")

        private val STOPWORDS: Set<String> = setOf(
            "视频", "图片", "新闻", "头条", "最新", "刚刚", "突发", "快讯",
            "回应", "回复", "官方", "通报", "公告", "通知", "报道", "消息",
            "今日", "今天", "昨天", "明天", "今年", "去年", "目前", "此前",
            "网友", "热议", "曝光", "辟谣", "真相", "现场", "直播", "完整版",
            "点击", "查看", "详情", "更多", "我们", "他们", "她们", "自己",
            "什么", "怎么", "为何", "为什么", "如何", "哪些", "这个", "那个",
            "正在", "已经", "开始", "结束", "发生", "出现", "表示", "认为",
            "发现", "引发", "关注", "话题", "热搜", "榜单", "排行", "置顶",
            "版本", "代码", "媒体", "专家", "事件", "政策", "超市", "胜利",
            "来了", "澄清", "激发", "中方", "万元", "万行", "上新", "两新",
        )

        private val REJECT_PREFIXES: List<String> = listOf(
            "独家", "最新", "刚刚", "突发", "官方", "央视", "人民日报", "新华社", "快讯",
        )

        private val LEADING_NOISE_CHARS: Set<Char> = setOf(
            '的', '了', '着', '过', '吗', '呢', '吧', '呀', '啊', '这', '那',
            '被', '把', '将', '因', '为', '向', '从', '对', '与', '和', '及',
            '或', '但', '却', '仍', '已', '遭', '获', '称', '系', '拟', '曝',
            '疑', '致', '引', '促', '让', '使', '给', '在', '于', '至', '由',
            '按', '据', '年', '月', '日', '名', '个', '位', '条', '项', '次',
            '股', '元', '万', '亿', '负', '越',
        )

        private val TRAILING_NOISE_CHARS: Set<Char> = setOf(
            '的', '了', '吗', '呢', '呀', '啊', '这', '那', '要', '把', '被',
            '将', '因', '为', '与', '和', '及', '或', '而', '但', '却', '仍',
            '称', '系', '拟', '遭', '开',
        )

        private val NOISE_SUBSTRINGS: List<String> = listOf(
            "被判", "被传", "被查", "被抓", "遭开", "才知", "需一", "暗藏",
            "出现这", "系谣言", "确认", "通报", "发布", "宣布", "启动", "介入",
            "败诉", "成年了", "倒地", "盘点", "致歉", "失联", "身亡", "遇难",
            "获刑", "落马", "免职", "辞职", "刑拘", "宣判", "冲上", "登上",
            "回应称", "事关", "一场", "一个", "一名", "一位", "一项", "一次",
            "就叫", "是为了", "递晚", "权衡",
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

        internal fun isAllowedTerm(term: String): Boolean {
            if (!PURE_HANZI_2_6.matches(term)) return false
            if (term in STOPWORDS) return false
            if (term.first() in LEADING_NOISE_CHARS) return false
            if (term.last() in TRAILING_NOISE_CHARS) return false
            if (REJECT_PREFIXES.any { term.startsWith(it) }) return false
            if (NOISE_SUBSTRINGS.any { term.contains(it) }) return false
            return true
        }

        internal fun mergeRollingPool(
            existing: List<RollingHotwordEntry>,
            freshTerms: List<String>,
            nowMs: Long,
            ttlMs: Long = POOL_TTL_MS,
            maxPoolSize: Int = MAX_POOL_TERMS,
        ): List<RollingHotwordEntry> {
            val entriesByWord = LinkedHashMap<String, RollingHotwordEntry>()
            for (entry in existing) {
                val word = entry.word.trim()
                if (word.isEmpty()) continue
                if (nowMs - entry.lastSeenMs > ttlMs) continue
                if (!isAllowedTerm(word)) continue
                val prev = entriesByWord[word]
                val safeHits = entry.hits.coerceAtLeast(1)
                if (prev == null) {
                    entriesByWord[word] = RollingHotwordEntry(word, entry.lastSeenMs, safeHits)
                } else {
                    entriesByWord[word] = RollingHotwordEntry(
                        word = word,
                        lastSeenMs = maxOf(prev.lastSeenMs, entry.lastSeenMs),
                        hits = maxOf(prev.hits, safeHits),
                    )
                }
            }

            val freshOrder = LinkedHashMap<String, Int>()
            val uniqueFresh = LinkedHashSet<String>()
            for (raw in freshTerms) {
                for (term in cleanAndSegmentHotTerm(raw)) {
                    if (uniqueFresh.add(term)) {
                        freshOrder[term] = freshOrder.size
                    }
                }
            }
            for (term in uniqueFresh) {
                val prev = entriesByWord[term]
                if (prev == null) {
                    entriesByWord[term] = RollingHotwordEntry(word = term, lastSeenMs = nowMs, hits = 1)
                } else {
                    entriesByWord[term] = RollingHotwordEntry(
                        word = term,
                        lastSeenMs = nowMs,
                        hits = prev.hits + 1,
                    )
                }
            }

            return entriesByWord.values
                .sortedWith(
                    compareByDescending<RollingHotwordEntry> { it.lastSeenMs / DAY_MS }
                        .thenByDescending { it.hits }
                        .thenBy { freshOrder[it.word] ?: Int.MAX_VALUE },
                )
                .take(maxPoolSize)
        }

        internal fun serializeRollingPool(entries: List<RollingHotwordEntry>): String {
            val arr = JSONArray()
            for (entry in entries) {
                val obj = JSONObject()
                obj.put("w", entry.word)
                obj.put("t", entry.lastSeenMs)
                obj.put("h", entry.hits)
                arr.put(obj)
            }
            return arr.toString()
        }

        internal fun parseRollingPool(raw: String): List<RollingHotwordEntry> = runCatching {
            val trimmed = raw.trimStart('\uFEFF').trim()
            if (!trimmed.startsWith("[")) return emptyList()
            val arr = JSONArray(trimmed)
            val out = ArrayList<RollingHotwordEntry>(arr.length())
            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                val word = optNonNullString(obj, "w")?.trim().orEmpty()
                val lastSeenMs = obj.optLong("t", 0L)
                val hits = obj.optInt("h", 0)
                if (word.isNotEmpty() && lastSeenMs > 0L && hits >= 1) {
                    out.add(RollingHotwordEntry(word = word, lastSeenMs = lastSeenMs, hits = hits))
                }
            }
            out
        }.getOrDefault(emptyList())

        /**
         * Parses Bilibili Hotword, Douyin HotSearch, Baidu HotBoard, Toutiao HotBoard, generic
         * JSON arrays, Rime `.dict.yaml` dictionaries, or plain newline-delimited text into cleaned
         * 2..=6 char pure Hanzi terms.
         */
        fun extractHotTermsFromJson(payload: String): List<String> {
            val trimmed = payload.trimStart('\uFEFF').trim()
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
                // Support Rime `.dict.yaml` headers (`---` ... `...`) and plain newline text fallback
                val lines = trimmed.lines()
                val yamlStartIdx = lines.indexOfFirst { it.trim() == "---" }
                val yamlEndIdx = if (yamlStartIdx >= 0) {
                    lines.drop(yamlStartIdx + 1).indexOfFirst { it.trim() == "..." }
                        .takeIf { it >= 0 }
                        ?.let { yamlStartIdx + 1 + it }
                        ?: -1
                } else {
                    -1
                }
                val startLineIdx = if (yamlEndIdx >= 0) yamlEndIdx + 1 else 0
                for (i in startLineIdx until lines.size) {
                    val rawLine = lines[i].trim()
                    if (rawLine.isEmpty() || rawLine.startsWith("#")) continue
                    if (rawLine == "---" || rawLine == "...") continue
                    if (YAML_KV_LINE.containsMatchIn(rawLine)) continue
                    val term = rawLine.substringBefore('\t').trim()
                    if (term.isNotEmpty()) {
                        rawCandidates.add(term)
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
                // Optional nested list/word_list inside data object
                dataObj.optJSONArray("list")?.let { extractFromArray(it, out) }
                dataObj.optJSONArray("word_list")?.let { extractFromArray(it, out) }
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

            // 4. Douyin HotSearch: word_list[*].word
            val wordListArr = root.optJSONArray("word_list")
            if (wordListArr != null) {
                extractFromArray(wordListArr, out)
            }

            // 5. Generic top-level words / items arrays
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
