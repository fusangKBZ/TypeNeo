package com.typeneo.dict

import com.typeneo.settings.ExtraImePrefsStore
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class DailyHotwordsUpdaterTest {

    private fun loadRealEncoder(): HanziXiaoheEncoder {
        val mapFile = File("src/main/assets/core_assets/hanzi_xiaohe_map.tsv")
            .takeIf { it.isFile }
            ?: File("app/src/main/assets/core_assets/hanzi_xiaohe_map.tsv")
        assertTrue("Missing hanzi_xiaohe_map.tsv", mapFile.isFile)
        return mapFile.inputStream().use { HanziXiaoheEncoder.fromInputStream(it) }
    }

    @Test
    fun extractsAndDeduplicatesFromBaiduToutiaoBilibiliAndPlainText() {
        val baiduJson = """
            {
              "data": {
                "cards": [
                  {
                    "content": [
                      {"word": "春节档", "rawUrl": "https://www.baidu.com/s?wd=1", "desc": "热议"},
                      {"word": "《哪吒》票房破亿！", "desc": "官方"},
                      {"word": "独家爆料", "desc": "最新消息"},
                      {"content": [{"word": "嵌套热词"}]},
                      {"word": "Spring2026"}
                    ]
                  }
                ]
              }
            }
        """.trimIndent()
        val toutiaoJson = """
            {
              "data": [
                {"Title": "电子榨菜：下饭剧推荐"},
                {"Title": "春节档"}
              ]
            }
        """.trimIndent()
        val bilibiliJson = """
            {
              "list": [
                {"keyword": "追番", "show_name": "高能预警"},
                {"keyword": "新闻"}
              ]
            }
        """.trimIndent()
        val genericArrayJson = """["电影院线", {"word": "脱口秀"}, {"word": "a"}]"""
        val plainText = """
            # comment
            首映礼
            春节档
            烂尾
        """.trimIndent()

        val merged = LinkedHashSet<String>()
        merged.addAll(DailyHotwordsUpdater.extractHotTermsFromJson(baiduJson))
        merged.addAll(DailyHotwordsUpdater.extractHotTermsFromJson(toutiaoJson))
        merged.addAll(DailyHotwordsUpdater.extractHotTermsFromJson(bilibiliJson))
        merged.addAll(DailyHotwordsUpdater.extractHotTermsFromJson(genericArrayJson))
        merged.addAll(DailyHotwordsUpdater.extractHotTermsFromJson(plainText))

        assertTrue(merged.contains("春节档"))
        assertTrue(merged.contains("哪吒"))
        assertTrue(merged.contains("嵌套热词"))
        assertTrue(merged.contains("票房破亿"))
        assertTrue(merged.contains("电子榨菜"))
        assertTrue(merged.contains("下饭剧推荐"))
        assertTrue(merged.contains("追番"))
        assertTrue(merged.contains("高能预警"))
        assertTrue(merged.contains("电影院线"))
        assertTrue(merged.contains("脱口秀"))
        assertTrue(merged.contains("首映礼"))
        assertTrue(merged.contains("烂尾"))

        // Stopwords / generic news prefixes / URLs / pure ASCII / 1-char filtered out
        assertFalse(merged.contains("热议"))
        assertFalse(merged.contains("官方"))
        assertFalse(merged.contains("独家爆料"))
        assertFalse(merged.contains("最新消息"))
        assertFalse(merged.contains("新闻"))
        assertFalse(merged.any { it.contains("http") || it.contains("Spring") })
        assertFalse(merged.contains("a"))
    }

    @Test
    fun encodesUeVowelHotwordsWithoutDroppingOrMismapping() {
        val encoder = loadRealEncoder()
        val lines = DailyHotwordsUpdater.rankAndFormatHotwordLines(
            listOf("女排", "绿色", "旅游", "律师", "滤镜", "虐恋", "直播间"),
            encoder,
            maxTerms = 400,
        )
        val byWord = lines.associate {
            val cols = it.split('\t')
            cols[0] to cols[1]
        }
        assertEquals("nvpd", byWord["女排"])
        assertEquals("lvse", byWord["绿色"])
        assertEquals("lvyz", byWord["旅游"])
        assertEquals("lvui", byWord["律师"])
        assertEquals("lvjk", byWord["滤镜"])
        assertEquals("ntlm", byWord["虐恋"])
        assertEquals("vibojm", byWord["直播间"])
    }

    @Test
    fun cleanAndSegmentEnforces2To6PureHanzi() {
        assertEquals(listOf("春节档"), DailyHotwordsUpdater.cleanAndSegmentHotTerm("春节档"))
        assertEquals(emptyList<String>(), DailyHotwordsUpdater.cleanAndSegmentHotTerm("单"))
        assertEquals(
            listOf("科幻大片", "票房破亿"),
            DailyHotwordsUpdater.cleanAndSegmentHotTerm("《科幻大片》：票房破亿！"),
        )
        assertEquals(
            emptyList<String>(),
            DailyHotwordsUpdater.cleanAndSegmentHotTerm("这是一个超过六个汉字的长标题"),
        )
        assertEquals(
            listOf("中文词条"),
            DailyHotwordsUpdater.cleanAndSegmentHotTerm("AI2026中文词条Test"),
        )
    }

    @Test
    fun rankAndFormatAssignsDescendingFreqAndValidXiaoheCodes() {
        val encoder = loadRealEncoder()
        val raw = listOf("春节档", "首映礼", "春节档", "电影院", "脱口秀", "弹幕")
        val lines = DailyHotwordsUpdater.rankAndFormatHotwordLines(raw, encoder, maxTerms = 400)
        assertEquals(5, lines.size)

        var prevFreq = Int.MAX_VALUE
        val seenWords = mutableSetOf<String>()
        for (line in lines) {
            val cols = line.split('\t')
            assertEquals(3, cols.size)
            val (word, code, freqStr) = cols
            assertTrue(seenWords.add(word))
            assertEquals(word.length * 2, code.length)
            val freq = freqStr.toInt()
            assertTrue(freq in DailyHotwordsUpdater.FREQ_MIN..DailyHotwordsUpdater.FREQ_MAX)
            assertTrue(freq <= prevFreq)
            prevFreq = freq
        }
        assertEquals(DailyHotwordsUpdater.FREQ_MAX, lines.first().split('\t')[2].toInt())
        assertEquals(DailyHotwordsUpdater.FREQ_MIN, lines.last().split('\t')[2].toInt())
    }

    @Test
    fun shardNameMatcherWorksForFullAndRelativePaths() {
        assertTrue(DailyHotwordsUpdater.isDailyHotwordsShard("daily_hotwords.tnshd1"))
        assertTrue(DailyHotwordsUpdater.isDailyHotwordsShard("/data/user/0/com.typeneo.ime/files/shards/daily_hotwords.tnshd1"))
        assertFalse(DailyHotwordsUpdater.isDailyHotwordsShard("builtin_film_tv_variety.tnshd1"))
        assertFalse(DailyHotwordsUpdater.isDailyHotwordsShard("core_zh_v1"))
    }

    @Test
    fun defaultOptInOffAnd24HourTtlThrottlesAndMultiSourceResilience() {
        val server = MockWebServer()
        server.start()
        try {
            val encoder = loadRealEncoder()
            val prefs = ExtraImePrefsStore()
            assertFalse("dailyHotwordsEnabled must default to OFF", prefs.dailyHotwordsEnabled.value)

            var fakeNow = 1_700_000_000_000L
            val updater = DailyHotwordsUpdater(
                prefsStore = prefs,
                encoder = encoder,
                dictRepositoryProvider = { null },
                sources = listOf(
                    HotwordSource("broken", server.url("/fail").toString()),
                    HotwordSource("mock_ok", server.url("/ok").toString()),
                ),
                clockMs = { fakeNow },
            )
            val dummyCtx = android.content.ContextWrapper(null)

            // 1. Default OFF skips without hitting network
            val offRes = updater.refreshIfDue(dummyCtx)
            assertTrue(offRes is DailyHotwordsSyncResult.Skipped)
            assertEquals(0, server.requestCount)

            // 2. Enabled + incognito skips without hitting network
            prefs.setDailyHotwordsEnabled(true)
            val incogRes = updater.refreshIfDue(dummyCtx, incognito = true)
            assertTrue(incogRes is DailyHotwordsSyncResult.Skipped)
            assertEquals(0, server.requestCount)

            // 3. Enabled + synced 23h ago skips (within 24h TTL)
            prefs.recordDailyHotwordsSync(fakeNow - (23L * 3600L * 1000L), 50)
            val freshRes = updater.refreshIfDue(dummyCtx)
            assertTrue(freshRes is DailyHotwordsSyncResult.Skipped)
            assertEquals(0, server.requestCount)

            // 4. Enabled + synced 25h ago passes TTL gate (reaches repo check -> Failed since null repo)
            prefs.recordDailyHotwordsSync(fakeNow - (25L * 3600L * 1000L), 50)
            val dueRes = updater.refreshIfDue(dummyCtx)
            assertTrue("Expected Failed(repo null) after passing TTL gate, got $dueRes", dueRes is DailyHotwordsSyncResult.Failed)

            // 5. Resilient multi-source fetch: first source HTTP 500, second source succeeds + custom URL prioritized
            prefs.setDailyHotwordsCustomUrl(server.url("/custom").toString())
            server.enqueue(MockResponse().setResponseCode(200).setBody("首映礼\n春节档\n"))
            server.enqueue(MockResponse().setResponseCode(500).setBody("err"))
            server.enqueue(MockResponse().setResponseCode(200).setBody("""{"list":[{"keyword":"弹幕护体"},{"keyword":"春节档"}]}"""))
            val fetched = updater.fetchMergedLines()
            assertEquals(listOf("自定义源", "mock_ok"), fetched.succeededSources)
            val words = fetched.lines.map { it.substringBefore('\t') }
            assertEquals(listOf("首映礼", "春节档", "弹幕护体"), words)
            assertEquals(3, server.requestCount)
        } finally {
            server.shutdown()
        }
    }

    @Test
    fun extractsDouyinWordListAtRootAndNestedData() {
        val douyinRoot = """
            {
              "status_code": 0,
              "word_list": [
                {"word": "眩晕瘫坐", "hot_value": 999999},
                {"word": "小孩姐"}
              ]
            }
        """.trimIndent()
        val douyinNested = """
            {
              "data": {
                "word_list": [
                  {"word": "终末地"},
                  {"word": "新闻"}
                ]
              }
            }
        """.trimIndent()

        val rootTerms = DailyHotwordsUpdater.extractHotTermsFromJson(douyinRoot)
        val nestedTerms = DailyHotwordsUpdater.extractHotTermsFromJson(douyinNested)

        assertEquals(listOf("眩晕瘫坐", "小孩姐"), rootTerms)
        assertEquals(listOf("终末地"), nestedTerms)
    }

    @Test
    fun extractsTermsFromRimeDictYamlAndSkipsHeaderAndMetadata() {
        val rimeYaml = """
            # Rime dictionary
            ---
            name: hot_memes
            version: "2026.12"
            sort: by_weight
            use_preset_vocabulary: false
            头部标题词
            ...
            # section comment
            眩晕瘫坐	xr yy tj zo	1200
            何意味	he yi ww	1100
            哈基米
            name: should_ignore
        """.trimIndent()

        val terms = DailyHotwordsUpdater.extractHotTermsFromJson(rimeYaml)
        assertEquals(listOf("眩晕瘫坐", "何意味", "哈基米"), terms)
        assertFalse(terms.contains("头部标题词"))

        // UTF-8 BOM-prefixed Rime YAML and JSON payloads must still parse cleanly
        val bomYamlTerms = DailyHotwordsUpdater.extractHotTermsFromJson("\uFEFF" + rimeYaml)
        assertEquals(listOf("眩晕瘫坐", "何意味", "哈基米"), bomYamlTerms)
        val bomJsonTerms = DailyHotwordsUpdater.extractHotTermsFromJson("\uFEFF" + """{"word_list":[{"word":"终末地"}]}""")
        assertEquals(listOf("终末地"), bomJsonTerms)
    }

    @Test
    fun noiseFilterRejectsHeadlineFragmentsAndKeepsLegitimateHotwords() {
        val rejectedNoise = listOf(
            "大爷开",
            "的动能",
            "年才知是鸡毛",
            "双腿出现这",
            "特朗普需一场",
            "元旦要",
            "照片吗",
            "因毛巾递晚",
            "股退市盘点",
            "歌手赵照败诉",
            "鲁比奥被传唤",
        )
        for (noise in rejectedNoise) {
            assertFalse("Expected noise term rejected: $noise", DailyHotwordsUpdater.isAllowedTerm(noise))
            assertTrue("Expected segmented noise empty: $noise", DailyHotwordsUpdater.cleanAndSegmentHotTerm(noise).isEmpty())
        }

        val allowedHotwords = listOf(
            "春节档",
            "哪吒",
            "票房破亿",
            "小孩姐",
            "终末地",
            "眩晕瘫坐",
            "何意味",
            "哈基米",
        )
        for (word in allowedHotwords) {
            assertTrue("Expected legitimate hotword allowed: $word", DailyHotwordsUpdater.isAllowedTerm(word))
            assertEquals(listOf(word), DailyHotwordsUpdater.cleanAndSegmentHotTerm(word))
        }
    }

    @Test
    fun rollingPoolAccumulatesBoostsExpiresAndEvictsLegacyNoise() {
        val dayMs = 24L * 3600L * 1000L
        val now = 1_800_000_000_000L
        val existing = listOf(
            // Fresh survivor seen 2 days ago (will get hit boost when seen again)
            DailyHotwordsUpdater.RollingHotwordEntry("哈基米", now - 2L * dayMs, hits = 2),
            // Survivor seen 10 days ago (not in fresh batch, must remain)
            DailyHotwordsUpdater.RollingHotwordEntry("终末地", now - 10L * dayMs, hits = 1),
            // Boundary survivor (exactly 30 days old, must remain)
            DailyHotwordsUpdater.RollingHotwordEntry("奶龙", now - 30L * dayMs, hits = 1),
            // Expired entry (30 days + 1 ms old, must drop)
            DailyHotwordsUpdater.RollingHotwordEntry("春节档", now - 30L * dayMs - 1L, hits = 5),
            // Legacy noisy entries (recent, must still be evicted by noise filter)
            DailyHotwordsUpdater.RollingHotwordEntry("大爷开", now - dayMs, hits = 3),
            DailyHotwordsUpdater.RollingHotwordEntry("的动能", now - dayMs, hits = 3),
        )
        val fresh = listOf("眩晕瘫坐", "哈基米", "何意味", "照片吗")

        val merged = DailyHotwordsUpdater.mergeRollingPool(existing, fresh, nowMs = now)
        val byWord = merged.associateBy { it.word }

        // Hit-boosted & recency updated
        assertEquals(3, byWord["哈基米"]?.hits)
        assertEquals(now, byWord["哈基米"]?.lastSeenMs)
        // New valid terms added
        assertEquals(1, byWord["眩晕瘫坐"]?.hits)
        assertEquals(1, byWord["何意味"]?.hits)
        // Recent-bucket hit ordering puts 哈基米 (hits=3) ahead of hits=1 terms on same day
        assertEquals("哈基米", merged.first().word)
        // 10-day-old valid term and exact 30-day boundary term preserved
        assertTrue(byWord.containsKey("终末地"))
        assertTrue(byWord.containsKey("奶龙"))
        // Expired & noisy terms evicted
        assertFalse(byWord.containsKey("春节档"))
        assertFalse(byWord.containsKey("大爷开"))
        assertFalse(byWord.containsKey("的动能"))
        assertFalse(byWord.containsKey("照片吗"))

        // maxPoolSize cap respected
        val capped = DailyHotwordsUpdater.mergeRollingPool(existing, fresh, nowMs = now, maxPoolSize = 2)
        assertEquals(2, capped.size)
        assertEquals("哈基米", capped.first().word)

        // Round-trip serialization (including BOM-prefixed file) and malformed input safety
        val json = DailyHotwordsUpdater.serializeRollingPool(merged)
        val parsed = DailyHotwordsUpdater.parseRollingPool(json)
        assertEquals(merged, parsed)
        assertEquals(merged, DailyHotwordsUpdater.parseRollingPool("\uFEFF" + json))
        assertTrue(DailyHotwordsUpdater.parseRollingPool("not json").isEmpty())
    }

    @Test
    fun defaultSourcesMatchPrioritizedFourBoards() {
        val names = DailyHotwordsUpdater.DEFAULT_SOURCES.map { it.name }
        val urls = DailyHotwordsUpdater.DEFAULT_SOURCES.map { it.url }
        assertEquals(listOf("B站热搜", "抖音热榜", "百度热搜", "头条热榜"), names)
        assertEquals(
            listOf(
                "https://s.search.bilibili.com/main/hotword",
                "https://www.iesdouyin.com/web/api/v2/hotsearch/billboard/word/",
                "https://top.baidu.com/api/board?platform=wise&tab=realtime",
                "https://www.toutiao.com/hot-event/hot-board/?origin=toutiao_pc",
            ),
            urls,
        )
        assertEquals(600, DailyHotwordsUpdater.MAX_TERMS)
        assertEquals(800, DailyHotwordsUpdater.MAX_POOL_TERMS)
        assertEquals(30L * 24L * 3600L * 1000L, DailyHotwordsUpdater.POOL_TTL_MS)
    }

    @Test
    fun builtinHotMemesDictIntegrityAndRequiredEntries() {
        val syllableTableFile = File("../contracts/xiaohe_syllable_table.json")
            .takeIf { it.isFile }
            ?: File("contracts/xiaohe_syllable_table.json")
        assertTrue("Missing xiaohe_syllable_table.json", syllableTableFile.isFile)
        val tableJson = syllableTableFile.readText(Charsets.UTF_8)
        val byInitStart = tableJson.indexOf("\"canonical_syllables_by_initial\"")
        val blockStart = tableJson.indexOf('{', byInitStart)
        var depth = 0
        var blockEnd = -1
        for (i in blockStart until tableJson.length) {
            when (tableJson[i]) {
                '{' -> depth++
                '}' -> {
                    depth--
                    if (depth == 0) {
                        blockEnd = i
                        break
                    }
                }
            }
        }
        val byInitBlock = tableJson.substring(blockStart, blockEnd + 1)
        val validSyllables = Regex("\\[([^\\]]*)\\]")
            .findAll(byInitBlock)
            .flatMap { arr -> Regex("\"([a-z]{2})\"").findAll(arr.groupValues[1]).map { it.groupValues[1] } }
            .toSet()
        assertEquals("Expected 410 canonical Xiaohe syllables", 410, validSyllables.size)

        val dictFile = File("src/main/assets/builtin_dicts/builtin_hot_memes_ent.txt")
            .takeIf { it.isFile }
            ?: File("app/src/main/assets/builtin_dicts/builtin_hot_memes_ent.txt")
        assertTrue("Missing builtin_hot_memes_ent.txt", dictFile.isFile)

        val lines = dictFile.readLines(Charsets.UTF_8).filter { it.isNotBlank() }
        assertTrue("Expected >= 1050 entries, got ${lines.size}", lines.size >= 1050)

        val byWord = LinkedHashMap<String, String>()
        val asciiLower = Regex("^[a-z]+$")
        for ((idx, line) in lines.withIndex()) {
            val cols = line.split('\t')
            assertEquals("Line ${idx + 1} must have 3 tab-separated columns: $line", 3, cols.size)
            val (word, code, freqStr) = cols
            assertFalse("Duplicate word '${word}' at line ${idx + 1}", byWord.containsKey(word))
            assertTrue("Non-lowercase code '${code}' at line ${idx + 1}", asciiLower.matches(code))
            assertEquals("Code length mismatch for '${word}' -> '${code}'", word.length * 2, code.length)
            for (pos in 0 until code.length step 2) {
                val syl = code.substring(pos, pos + 2)
                assertTrue("Invalid Xiaohe syllable '${syl}' in '${word}' -> '${code}'", syl in validSyllables)
            }
            val freq = freqStr.toIntOrNull()
            assertTrue("Invalid freq '${freqStr}' at line ${idx + 1}", freq != null && freq > 0)
            byWord[word] = code
        }

        assertEquals("xryytjzo", byWord["眩晕瘫坐"])
        assertEquals("heyiww", byWord["何意味"])
        assertEquals("hajimi", byWord["哈基米"])
        assertEquals("mjbo", byWord["曼波"])
        assertTrue("Missing 爱你老己", byWord.containsKey("爱你老己"))
        assertTrue("Missing 豆包型人格", byWord.containsKey("豆包型人格"))
        assertTrue("Missing 不吃压力", byWord.containsKey("不吃压力"))
        assertTrue("Missing 我要验牌", byWord.containsKey("我要验牌"))
        assertEquals("vsmodi", byWord["终末地"])
        assertEquals("tnxq", byWord["调休"])
        assertEquals("vhccqi", byWord["长草期"])
        assertEquals("vehelima", byWord["这合理吗"])
        assertEquals("hjjbllhdzduhug", byWord["含金量还在上升"])
        assertEquals("bgbuvule", byWord["蚌埠住了"])
        assertEquals("nevanchd", byWord["哪吒闹海"])
        assertEquals("hoxini", byWord["和稀泥"])
        assertEquals("nmrfjk", byWord["粘人精"])
        assertEquals("bczhxnig", byWord["宝藏小城"])
    }
}
