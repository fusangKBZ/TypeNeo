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
}
