package com.typeneo.dict

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.io.File

class HanziXiaoheEncoderTest {

    @Test
    fun encodesBundledAssetKnownWordsAndRejectsInvalidInputs() {
        val assetFile = File("src/main/assets/core_assets/hanzi_xiaohe_map.tsv")
            .takeIf { it.isFile }
            ?: File("app/src/main/assets/core_assets/hanzi_xiaohe_map.tsv")
        val encoder = assetFile.inputStream().use { HanziXiaoheEncoder.fromInputStream(it) }

        assertEquals("ifmkxr", encoder.encodeWord("陈明轩"))
        assertEquals("wwxb", encoder.encodeWord("微信"))
        assertEquals("dmnc", encoder.encodeWord("电脑"))
        assertEquals("nvpd", encoder.encodeWord("女排"))
        assertEquals("lvse", encoder.encodeWord("绿色"))
        assertEquals("lvui", encoder.encodeWord("律师"))
        assertEquals("lvyz", encoder.encodeWord("旅游"))
        assertEquals("lvjk", encoder.encodeWord("滤镜"))
        assertEquals("ntlm", encoder.encodeWord("虐恋"))
        assertNull(encoder.encodeWord(""))
        assertNull(encoder.encodeWord("   "))
        assertNull(encoder.encodeWord("WeChat"))
        assertNull(encoder.encodeWord("一".repeat(13)))
    }
}
