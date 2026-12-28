package com.typeneo.dict

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class BuiltinDictPacksTest {

    @Test
    fun catalogHasSevenExpectedPacksWithUniqueIdsAndShardNames() {
        val packs = BuiltinDictCatalog.packs
        assertEquals(7, packs.size)
        assertEquals(7, packs.map { it.id }.toSet().size)
        assertEquals(7, packs.map { it.shardFileName }.toSet().size)
        assertTrue(packs.all { it.assetPath.startsWith("builtin_dicts/") && it.assetPath.endsWith(".txt") })
        assertTrue(packs.all { it.shardFileName.startsWith("builtin_") && it.shardFileName.endsWith(".tnshd1") })
    }

    @Test
    fun matchesBuiltinShardPathsAndIgnoresRegularShards() {
        assertEquals("thuocl_it", BuiltinDictCatalog.packIdFromShard("/data/user/0/com.typeneo.ime.dev/files/shards/builtin_thuocl_it.tnshd1"))
        assertEquals("gov_admin", BuiltinDictCatalog.packIdFromShard("builtin_gov_admin.tnshd1"))
        assertEquals("life_maternal", BuiltinDictCatalog.packIdFromShard("/data/user/0/com.typeneo.ime.dev/files/shards/builtin_life_maternal.tnshd1"))
        assertEquals("film_tv_variety", BuiltinDictCatalog.packIdFromShard("/data/user/0/com.typeneo.ime.dev/files/shards/builtin_film_tv_variety.tnshd1"))
        assertTrue(BuiltinDictCatalog.isBuiltinShard("builtin_hot_memes_ent.tnshd1"))
        assertTrue(BuiltinDictCatalog.isBuiltinShard("builtin_life_maternal.tnshd1"))
        assertTrue(BuiltinDictCatalog.isBuiltinShard("builtin_film_tv_variety.tnshd1"))
        assertNull(BuiltinDictCatalog.packIdFromShard("core_zh_v1"))
        assertNull(BuiltinDictCatalog.packIdFromShard("ext_imp_123_custom.tnshd1"))
        assertNull(BuiltinDictCatalog.packIdFromShard("daily_hotwords.tnshd1"))
        assertFalse(BuiltinDictCatalog.isBuiltinShard("contacts.tnshd1"))
    }

    @Test
    fun lifeMaternalAssetHasValidEntriesAndPolyphoneSpotChecks() {
        val assetFile = File("src/main/assets/builtin_dicts/builtin_life_maternal.txt")
            .takeIf { it.isFile }
            ?: File("app/src/main/assets/builtin_dicts/builtin_life_maternal.txt")
        assertTrue("Missing asset: ${assetFile.path}", assetFile.isFile)

        val syllableTableFile = File("../contracts/xiaohe_syllable_table.json")
            .takeIf { it.isFile }
            ?: File("contracts/xiaohe_syllable_table.json")
        assertTrue("Missing syllable table: ${syllableTableFile.path}", syllableTableFile.isFile)
        val tableJson = syllableTableFile.readText(Charsets.UTF_8)
        val byInitStart = tableJson.indexOf("\"canonical_syllables_by_initial\"")
        assertTrue("Missing canonical_syllables_by_initial in syllable table", byInitStart >= 0)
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
        assertTrue("Unclosed canonical_syllables_by_initial block", blockEnd > blockStart)
        val byInitBlock = tableJson.substring(blockStart, blockEnd + 1)
        val validSyllables = Regex("\\[([^\\]]*)\\]")
            .findAll(byInitBlock)
            .flatMap { arr -> Regex("\"([a-z]{2})\"").findAll(arr.groupValues[1]).map { it.groupValues[1] } }
            .toSet()
        assertEquals("Expected 410 canonical Xiaohe syllables", 410, validSyllables.size)

        val hanziRegex = Regex("^[\\u4e00-\\u9fff]{2,6}$")
        val codeRegex = Regex("^([a-z]{2}){2,6}$")
        val entries = mutableMapOf<String, String>()
        var prevFreq = Int.MAX_VALUE

        assetFile.readLines(Charsets.UTF_8).filter { it.isNotEmpty() }.forEach { line ->
            val cols = line.split('\t')
            assertEquals("Expected 3 TSV columns: $line", 3, cols.size)
            val (word, code, freqText) = cols
            assertTrue("Expected 2..6 pure Hanzi word: $word", hanziRegex.matches(word))
            assertTrue("Expected lowercase Xiaohe code: $line", codeRegex.matches(code))
            assertEquals("Code length mismatch for $word", word.length * 2, code.length)
            for (i in code.indices step 2) {
                val syl = code.substring(i, i + 2)
                assertTrue("Invalid Xiaohe syllable '$syl' in $line", syl in validSyllables)
            }
            assertNull("Duplicate word in asset: $word", entries.put(word, code))
            val freq = freqText.toInt()
            assertTrue("Frequency out of range [200, 1200]: $line", freq in 200..1200)
            assertTrue("Frequency not descending: $line (prev=$prevFreq)", freq <= prevFreq)
            prevFreq = freq
        }

        assertTrue("Expected >= 1000 entries, got ${entries.size}", entries.size >= 1000)

        // Core domain spot-checks
        assertEquals("muruwwyh", entries["母乳喂养"])
        assertEquals("vinnku", entries["纸尿裤"])
        assertEquals("dapdji", entries["大排畸"])
        assertEquals("ksqivago", entries["空气炸锅"])

        // Polyphone & base-map override spot-checks
        assertEquals("hgwftnndqi", entries["恒温调奶器"])
        assertEquals("mgvhqi", entries["猛长期"])
        assertEquals("vcll", entries["着凉"])
        assertEquals("mgtouisj", entries["蒙脱石散"])
        assertEquals("voil", entries["着床"])
        assertEquals("voiliuxt", entries["着床出血"])
        assertEquals("tdpjzcbo", entries["胎盘早剥"])
        assertEquals("yyqiyujx", entries["孕期瑜伽"])
        assertEquals("hulobo", entries["胡萝卜"])
        assertEquals("huloboni", entries["胡萝卜泥"])
        assertEquals("budindde", entries["布地奈德"])
        assertEquals("dindde", entries["地奈德"])
        assertEquals("scdijiqirf", entries["扫地机器人"])
        assertEquals("xidiji", entries["洗地机"])
        assertEquals("xymavf", entries["荨麻疹"])
        assertEquals("yiwuqxhz", entries["异物卡喉"])
        assertEquals("icqknmtu", entries["超轻粘土"])
    }

    @Test
    fun filmTvVarietyAssetHasValidEntriesAndPolyphoneSpotChecks() {
        val assetFile = File("src/main/assets/builtin_dicts/builtin_film_tv_variety.txt")
            .takeIf { it.isFile }
            ?: File("app/src/main/assets/builtin_dicts/builtin_film_tv_variety.txt")
        assertTrue("Missing asset: ${assetFile.path}", assetFile.isFile)

        val syllableTableFile = File("../contracts/xiaohe_syllable_table.json")
            .takeIf { it.isFile }
            ?: File("contracts/xiaohe_syllable_table.json")
        assertTrue("Missing syllable table: ${syllableTableFile.path}", syllableTableFile.isFile)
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
        assertEquals(410, validSyllables.size)

        val hanziRegex = Regex("^[\\u4e00-\\u9fff]{2,6}$")
        val codeRegex = Regex("^([a-z]{2}){2,6}$")
        val entries = mutableMapOf<String, String>()
        var prevFreq = Int.MAX_VALUE

        assetFile.readLines(Charsets.UTF_8).filter { it.isNotEmpty() }.forEach { line ->
            val cols = line.split('\t')
            assertEquals("Expected 3 TSV columns: $line", 3, cols.size)
            val (word, code, freqText) = cols
            assertTrue("Expected 2..6 pure Hanzi word: $word", hanziRegex.matches(word))
            assertTrue("Expected lowercase Xiaohe code: $line", codeRegex.matches(code))
            assertEquals("Code length mismatch for $word", word.length * 2, code.length)
            for (i in code.indices step 2) {
                val syl = code.substring(i, i + 2)
                assertTrue("Invalid Xiaohe syllable '$syl' in $line", syl in validSyllables)
            }
            assertNull("Duplicate word in asset: $word", entries.put(word, code))
            val freq = freqText.toInt()
            assertTrue("Frequency out of range [200, 1200]: $line", freq in 200..1200)
            assertTrue("Frequency not descending: $line (prev=$prevFreq)", freq <= prevFreq)
            prevFreq = freq
        }

        assertTrue("Expected >= 1000 entries, got ${entries.size}", entries.size >= 1000)

        // Core domain & polyphone spot-checks
        assertEquals("iyjpdh", entries["春节档"])
        assertEquals("fwxkjxbb", entries["飞行嘉宾"])
        assertEquals("bolbdmykjp", entries["柏林电影节"])
        assertEquals("jxnadmykjp", entries["戛纳电影节"])
        assertEquals("pdpmlv", entries["排片率"])
        assertEquals("wjbolv", entries["完播率"])
        assertEquals("hljbpwjp", entries["黄金配角"])
        assertEquals("bczhjuji", entries["宝藏剧集"])
        assertEquals("djmuhuti", entries["弹幕护体"])
        assertEquals("dajpju", entries["大结局"])
        assertEquals("yjjivalp", entries["演技炸裂"])
    }
}
