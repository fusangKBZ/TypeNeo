package com.typeneo.dict

import android.content.Context
import java.io.BufferedReader
import java.io.InputStream
import java.io.InputStreamReader

/**
 * Lightweight offline Hanzi-to-Xiaohe Shuangpin encoder backed by `hanzi_xiaohe_map.tsv`
 * (8,400+ canonical single Hanzi primary readings derived from `rime-ice/8105.dict.yaml`).
 *
 * Used for:
 * - Encoding manually added pure-Hanzi unigrams so Rust `UserDict` indexes them immediately.
 * - Encoding `LocalEcoEntry` names into 2-column `<word>\t<xiaohe>` lines for `TNSHD1` import.
 */
class HanziXiaoheEncoder(
    private val charToXiaohe: Map<Char, String>,
) {
    val size: Int
        get() = charToXiaohe.size

    fun encodeWord(word: String): String? {
        val cleaned = word.trim()
        if (cleaned.isEmpty() || cleaned.length > MAX_WORD_LEN) return null
        val sb = StringBuilder(cleaned.length * 2)
        for (ch in cleaned) {
            val code = charToXiaohe[ch] ?: return null
            sb.append(code)
        }
        return sb.toString()
    }

    companion object {
        const val DEFAULT_ASSET_PATH: String = "core_assets/hanzi_xiaohe_map.tsv"
        private const val MAX_WORD_LEN: Int = 12

        fun fromInputStream(input: InputStream): HanziXiaoheEncoder {
            val map = HashMap<Char, String>(9000)
            BufferedReader(InputStreamReader(input, Charsets.UTF_8)).use { reader ->
                while (true) {
                    val line = reader.readLine() ?: break
                    val tabIdx = line.indexOf('\t')
                    if (tabIdx == 1 && line.length >= 4) {
                        val ch = line[0]
                        val code = line.substring(tabIdx + 1).trim()
                        if (code.length == 2) {
                            map.putIfAbsent(ch, code)
                        }
                    }
                }
            }
            return HanziXiaoheEncoder(map)
        }

        fun fromAssets(
            context: Context,
            assetPath: String = DEFAULT_ASSET_PATH,
        ): HanziXiaoheEncoder = runCatching {
            context.assets.open(assetPath).use { fromInputStream(it) }
        }.getOrElse { HanziXiaoheEncoder(emptyMap()) }
    }
}
