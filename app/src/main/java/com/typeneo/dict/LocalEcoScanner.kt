package com.typeneo.dict

import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.provider.ContactsContract

/**
 * Bitmasks aligned strictly with `contracts/rust_ime_core.udl` and `rust-core/crates/typeneo-core/src/engine.rs`.
 */
object LocalEcoConstants {
    const val SOURCE_CORE: Int = 1 shl 0
    const val SOURCE_EXT: Int = 1 shl 1
    const val SOURCE_CONTACTS: Int = 1 shl 2
    const val SOURCE_APPS: Int = 1 shl 3
    const val SOURCE_USER: Int = 1 shl 4

    const val FLOW_LOCAL_DECODE: Int = 1 shl 0
    const val FLOW_OFFLINE_ASR_HOTWORD: Int = 1 shl 1
    const val FLOW_CLOUD_ASR_HOTWORD: Int = 1 shl 2
    const val FLOW_SYSTEM_ASR_HOTWORD: Int = 1 shl 3

    /** Contacts are permanently restricted to local decoding only (zero hotword / cloud export). */
    fun enforceFlowPolicy(sourceFlags: Int, requestedFlows: Int): Int {
        return if ((sourceFlags and SOURCE_CONTACTS) != 0) {
            requestedFlows and FLOW_LOCAL_DECODE
        } else {
            requestedFlows
        }
    }
}

data class LocalEcoEntry(
    val text: String,
    val sourceFlags: Int,
    val allowedFlows: Int,
) {
    init {
        require((sourceFlags and LocalEcoConstants.SOURCE_CONTACTS) == 0 || allowedFlows == LocalEcoConstants.FLOW_LOCAL_DECODE) {
            "SOURCE_CONTACTS entries must permanently stay LOCAL_ONLY (FLOW_LOCAL_DECODE)"
        }
    }
}

data class LocalEcoScanResult(
    val contacts: List<LocalEcoEntry>,
    val apps: List<LocalEcoEntry>,
) {
    val allEntries: List<LocalEcoEntry> get() = contacts + apps
}

fun interface ContactsNameSource {
    /** Must return display names ONLY — zero phone numbers, emails, or notes. */
    fun readContactNames(): List<String>
}

fun interface LauncherAppNameSource {
    /** Must query ACTION_MAIN + CATEGORY_LAUNCHER activities (NO QUERY_ALL_PACKAGES). */
    fun readLauncherAppNames(): List<String>
}

/**
 * Scans device contacts (display names only, zero phone numbers) and launcher app labels
 * without requiring QUERY_ALL_PACKAGES.
 *
 * Security invariant: every contact entry is permanently tagged with
 * [LocalEcoConstants.SOURCE_CONTACTS] + [LocalEcoConstants.FLOW_LOCAL_DECODE] (LOCAL_ONLY).
 */
class LocalEcoScanner(
    private val contactsSource: ContactsNameSource,
    private val appsSource: LauncherAppNameSource,
) {
    fun scan(
        includeContacts: Boolean = true,
        includeApps: Boolean = true,
    ): LocalEcoScanResult {
        val contacts = if (includeContacts) {
            normalizeContactNames(contactsSource.readContactNames()).map { name ->
                LocalEcoEntry(
                    text = name,
                    sourceFlags = LocalEcoConstants.SOURCE_CONTACTS,
                    allowedFlows = LocalEcoConstants.FLOW_LOCAL_DECODE,
                )
            }
        } else {
            emptyList()
        }

        val apps = if (includeApps) {
            normalizeNames(appsSource.readLauncherAppNames()).map { name ->
                LocalEcoEntry(
                    text = name,
                    sourceFlags = LocalEcoConstants.SOURCE_APPS,
                    allowedFlows = LocalEcoConstants.FLOW_LOCAL_DECODE,
                )
            }
        } else {
            emptyList()
        }

        return LocalEcoScanResult(contacts = contacts, apps = apps)
    }

    private fun normalizeContactNames(raw: List<String>): List<String> {
        val seen = LinkedHashSet<String>()
        for (item in raw) {
            val cleaned = item.trim().replace(CONTROL_CHAR_REGEX, "")
            if (cleaned.isEmpty() || cleaned.length > MAX_ENTRY_LEN) continue
            for (term in ContactNameNormalizer.extractTerms(cleaned)) {
                seen.add(term)
            }
        }
        return seen.toList()
    }

    private fun normalizeNames(raw: List<String>): List<String> {
        val seen = LinkedHashSet<String>()
        for (item in raw) {
            val cleaned = item.trim().replace(CONTROL_CHAR_REGEX, "")
            if (cleaned.isEmpty() || cleaned.length > MAX_ENTRY_LEN) continue
            seen.add(cleaned)
        }
        return seen.toList()
    }

    companion object {
        private const val MAX_ENTRY_LEN = 64
        private val CONTROL_CHAR_REGEX = Regex("[\\p{Cntrl}]")

        /** Explicit single-column projection: display name ONLY (never phone numbers). */
        val CONTACTS_PROJECTION: Array<String> = arrayOf(
            ContactsContract.Contacts.DISPLAY_NAME_PRIMARY,
        )

        fun fromContext(context: Context): LocalEcoScanner {
            val appCtx = context.applicationContext
            val contacts = ContactsNameSource {
                val names = mutableListOf<String>()
                try {
                    appCtx.contentResolver.query(
                        ContactsContract.Contacts.CONTENT_URI,
                        CONTACTS_PROJECTION,
                        null,
                        null,
                        null,
                    )?.use { cursor ->
                        val nameIdx = cursor.getColumnIndex(ContactsContract.Contacts.DISPLAY_NAME_PRIMARY)
                        if (nameIdx >= 0) {
                            while (cursor.moveToNext()) {
                                val name = cursor.getString(nameIdx)
                                if (!name.isNullOrBlank()) names.add(name)
                            }
                        }
                    }
                } catch (_: SecurityException) {
                    // Permission not granted; return empty gracefully.
                }
                names
            }

            val apps = LauncherAppNameSource {
                val pm = appCtx.packageManager
                val launcherIntent = Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_LAUNCHER)
                val resolved = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    pm.queryIntentActivities(launcherIntent, PackageManager.ResolveInfoFlags.of(0L))
                } else {
                    @Suppress("DEPRECATION")
                    pm.queryIntentActivities(launcherIntent, 0)
                }
                resolved.mapNotNull { info ->
                    info.loadLabel(pm)?.toString()?.takeIf { it.isNotBlank() }
                }
            }

            return LocalEcoScanner(contactsSource = contacts, appsSource = apps)
        }
    }
}

/**
 * Pure-local, zero-dependency contact display-name normalizer for Chinese IME decoding.
 *
 * Rules:
 * 1. Strips noise (control chars, digits, Latin prefixes, emoji) and splits on whitespace,
 *    punctuation, and bracketed notes (e.g. `张三（财务部）` -> `张三`, `财务部`).
 * 2. Strips trailing role/title suffixes from glued 4+ char entries (e.g. `张三经理` -> `张三`,
 *    `王建国主任` -> `王建国`) while preserving 2–3 char short honorifics (`张总`, `林医生`).
 * 3. Decomposes glued org+name and name+org strings (e.g. `财务部李明`, `华为科技张三经理`,
 *    `李明财务部`) to emit both the person name and 2–6 char org/department short names.
 * 4. Drops standalone generic role/noise words (`经理`, `财务`, `客服`, `公司`, etc.) and overly
 *    long unparseable notes so the local lexicon stays clean.
 */
object ContactNameNormalizer {
    private val BRACKET_REGEX = Regex("[（(\\[【《<]([^）)\\]】》>]{1,24})[）)\\]】》>]")
    private val SPLIT_REGEX = Regex("[\\s\\u3000\\-—–_/\\\\·•|,，、;；:：+@#.。!！?？~～]+")
    private val HANZI_RUN_REGEX = Regex("[\\u4e00-\\u9fff]+")

    private val COMPOUND_SURNAMES: Set<String> = setOf(
        "欧阳", "上官", "司马", "诸葛", "东方", "皇甫", "夏侯", "慕容", "公孙", "宇文",
        "长孙", "司徒", "司空", "令狐", "南宫", "尉迟", "轩辕", "独孤", "端木", "百里",
        "呼延", "太史", "申屠", "闻人", "澹台", "宗政", "濮阳", "公冶", "钟离", "鲜于",
        "闾丘", "赫连", "仲孙", "公羊", "乐正", "拓跋", "百里", "东郭", "南门", "西门",
    )

    // Top 300+ common Chinese single-char surnames (covers >99.5% of Chinese names)
    private const val SINGLE_SURNAMES: String =
        "王李张刘陈杨黄赵吴周徐孙马朱胡郭何林高罗郑梁谢宋唐许邓冯韩曹曾彭萧蔡潘田董袁于余叶蒋杜苏魏程吕丁沈任姚卢傅钟姜崔谭廖范汪陆金石戴贾韦夏邱方侯邹熊孟秦白江阎薛尹段雷黎史龙陶贺顾毛郝龚邵万钱严赖武覃莫孔向汤温康施文牛樊葛邢安齐易乔伍庞颜倪庄聂章鲁岳翟殷詹申欧耿关兰焦俞左柳甘祝包宁尚符舒阮柯纪梅童凌毕单季裴霍涂成苗谷盛曲翁冉骆蓝路游辛靳管柴蒙鲍喻祁全屈房解蒲卫简时连车项明席麻屈闵解" +
            "房缪干解应宗宣郁单杭洪包诸左石崔吉钮龚程嵇邢滑裴陆荣翁荀羊於惠甄曲家封芮羿储靳汲邴糜松井段富巫乌焦巴弓牧隗山谷车侯宓蓬全郗班仰秋仲伊宫宁仇栾暴甘钭厉戎祖武符刘景詹束龙叶幸司韶郜黎蓟薄印宿白怀蒲邰从鄂索咸籍赖卓蔺屠蒙池乔阴鬱胥能苍双闻莘党翟谭贡劳逄姬申扶堵冉宰郦雍卻璩桑桂濮牛寿通边扈燕冀郏浦尚农温别庄晏柴瞿阎充慕连茹习宦艾鱼容向古易慎戈廖庾终暨居衡步都耿满弘匡国文寇广禄阙东欧殳沃利蔚越夔隆师巩厍聂晁勾敖融冷訾辛阚那简饶空曾毋沙乜养鞠须丰巢关蒯相查后荆红游竺权逯盖益桓公"

    private val ROLE_SUFFIXES: List<String> = listOf(
        "常务副总经理", "执行总裁", "副总经理", "技术总监", "运营总监", "销售总监", "财务总监",
        "产品总监", "市场总监", "行政总监", "人事总监", "项目经理", "产品经理", "客户经理",
        "销售经理", "区域经理", "大区经理", "渠道经理", "业务经理", "总经理", "董事长", "副总裁",
        "副总监", "副经理", "副主任", "副科长", "副处长", "副局长", "副部长", "副院长", "副校长",
        "副行长", "副书记", "副所长", "副站长", "副厂长", "副队长", "副教授", "护士长", "工程师",
        "设计师", "架构师", "总经理", "总裁", "副总", "总监", "经理", "主任", "科长", "处长",
        "局长", "部长", "院长", "校长", "行长", "书记", "所长", "站长", "厂长", "队长", "医生",
        "大夫", "护士", "律师", "老师", "教授", "讲师", "顾问", "主管", "组长", "班长", "秘书",
        "助理", "司机", "师傅", "老板", "会计", "出纳", "财务", "人事", "行政", "销售", "客服",
        "总",
    ).distinct().sortedByDescending { it.length }

    private val ORG_SUFFIXES: List<String> = listOf(
        "有限责任公司", "股份有限公司", "有限公司", "研究院", "研究所", "实验室", "工作室", "事务所",
        "委员会", "办事处", "派出所", "公安局", "教育局", "财政局", "税务局", "民政局", "卫健委",
        "街道办", "营业部", "事业部", "研发部", "技术部", "产品部", "运营部", "市场部", "销售部",
        "商务部", "财务部", "人事部", "行政部", "法务部", "采购部", "客服部", "售后部", "工程部",
        "质量部", "品控部", "项目部", "后勤部", "办公室", "幼儿园", "集团", "公司", "科技", "网络",
        "信息", "软件", "电子", "汽车", "医药", "生物", "金融", "证券", "保险", "基金", "银行",
        "地产", "建设", "工程", "物流", "快递", "贸易", "商贸", "实业", "传媒", "文化", "教育",
        "咨询", "设计", "医院", "诊所", "药房", "学校", "大学", "学院", "中学", "小学", "社区",
        "物业", "中心", "协会", "学会", "分会", "支行", "分行", "部", "科", "处", "局", "院",
        "厅", "馆", "厂", "店", "站", "行", "社",
    ).distinct().sortedByDescending { it.length }

    private val LEGAL_COMPANY_TAILS: List<String> = listOf(
        "有限责任公司", "股份有限公司", "有限公司",
    )

    private val GENERIC_NOISE_WORDS: Set<String> = setOf(
        "总经理", "副总经理", "董事长", "执行总裁", "副总裁", "副总", "总裁", "总监", "副总监",
        "技术总监", "运营总监", "销售总监", "财务总监", "产品总监", "市场总监", "行政总监", "人事总监",
        "项目经理", "产品经理", "客户经理", "销售经理", "区域经理", "大区经理", "渠道经理", "业务经理",
        "经理", "副经理", "主任", "副主任", "科长", "副科长", "处长", "副处长", "局长", "副局长",
        "部长", "副部长", "院长", "副院长", "校长", "副校长", "行长", "副行长", "书记", "副书记",
        "所长", "站长", "厂长", "队长", "主管", "组长", "班长", "秘书", "助理", "老师", "教授",
        "讲师", "医生", "大夫", "护士", "护士长", "律师", "顾问", "司机", "师傅", "老板", "会计",
        "出纳", "财务", "人事", "行政", "销售", "商务", "市场", "运营", "产品", "研发", "技术",
        "开发", "测试", "设计", "设计师", "工程师", "架构师", "客服", "前台", "保安", "快递",
        "外卖", "物业", "中介", "维修", "同事", "同学", "朋友", "家人", "亲戚", "客户", "领导",
        "备用", "新号", "小号", "老号", "办公", "座机", "电话", "手机", "微信", "公司", "有限公司",
        "科技公司", "单位", "部门", "办公室", "本人", "自己",
    )

    fun extractTerms(raw: String): List<String> {
        val out = LinkedHashSet<String>()
        val rawSegments = ArrayList<String>(4)

        // 1. Pull bracketed notes out as separate segments (e.g. "张三（财务部）" -> "张三", "财务部")
        for (m in BRACKET_REGEX.findAll(raw)) {
            val inner = m.groupValues[1].trim()
            if (inner.isNotEmpty()) rawSegments.add(inner)
        }
        val mainPart = BRACKET_REGEX.replace(raw, " ")
        val primarySegments = SPLIT_REGEX.split(mainPart).filter { it.isNotBlank() }

        // Process primary segments first so the contact's name appears before bracketed org notes
        val orderedSegments = ArrayList<String>(primarySegments.size + rawSegments.size)
        orderedSegments.addAll(primarySegments)
        for (seg in rawSegments) {
            orderedSegments.addAll(SPLIT_REGEX.split(seg).filter { it.isNotBlank() })
        }

        for (seg in orderedSegments) {
            for (m in HANZI_RUN_REGEX.findAll(seg)) {
                processHanziChunk(m.value, out)
            }
        }
        return out.toList()
    }

    private fun processHanziChunk(chunk: String, out: LinkedHashSet<String>) {
        if (chunk.length < 2 || chunk in GENERIC_NOISE_WORDS) return

        // 2-char chunk: always keep (e.g. "张三", "张总", "华为")
        if (chunk.length == 2) {
            out.add(chunk)
            return
        }

        // 3-char chunk: strip trailing "总" on 2-char person name (e.g. "张三总" -> "张三"),
        // otherwise keep verbatim (preserves "陈明轩", "林医生", "张秘书", "王老板", "财务部").
        if (chunk.length == 3) {
            if (chunk.endsWith("总") && looksLikePersonName(chunk.substring(0, 2))) {
                addIfClean(chunk.substring(0, 2), out)
            } else {
                out.add(chunk)
            }
            return
        }

        // 4+ char glued chunk:
        // Priority 1: strip trailing role/title suffix (e.g. "张三经理", "王建国主任", "华为科技张三经理")
        val strippedRolePrefix = stripTrailingRole(chunk)
        if (strippedRolePrefix != null) {
            if (strippedRolePrefix.length >= 2) {
                if (looksLikePersonName(strippedRolePrefix)) {
                    addIfClean(strippedRolePrefix, out)
                    return
                }
                // Prefix may itself be "单位+姓名" (e.g. "华为科技张三" from "华为科技张三经理")
                if (trySplitOrgAndName(strippedRolePrefix, out)) return
                if (strippedRolePrefix.length <= 6 && strippedRolePrefix !in GENERIC_NOISE_WORDS) {
                    addIfClean(strippedRolePrefix, out)
                    return
                }
            }
            // Single-char prefix + 3+ char role (e.g. "张副总经理") -> skip 4+ char glued title
            return
        }

        // Priority 2 & 3: glued "单位+姓名" or "姓名+单位"
        if (trySplitOrgAndName(chunk, out)) return

        // Priority 4: unrecognized 4..6 char chunk (e.g. compound surname "欧阳娜娜", org "字节跳动",
        // or standalone local phrase "绝密联系人") -> preserve; >6 char unparseable notes -> drop
        if (chunk.length <= 6) {
            out.add(chunk)
        } else {
            val trimmedOrg = trimLegalCompanyTail(chunk)
            if (trimmedOrg != null) addIfClean(trimmedOrg, out)
        }
    }

    private fun stripTrailingRole(chunk: String): String? {
        for (role in ROLE_SUFFIXES) {
            if (chunk.length > role.length && chunk.endsWith(role)) {
                val prefix = chunk.substring(0, chunk.length - role.length)
                // Guard: avoid stripping "总" from non-name words like "汇总" / "副总"
                if (role == "总" && !looksLikePersonName(prefix)) continue
                return prefix
            }
        }
        return null
    }

    private fun trySplitOrgAndName(chunk: String, out: LinkedHashSet<String>): Boolean {
        if (chunk.length < 4) return false

        // A. Org prefix + Name suffix (e.g. "财务部李明", "华为科技张三", "市教育局王建国")
        var bestOrgPrefixSplit: Triple<Int, String, String>? = null
        for (nameLen in intArrayOf(3, 2, 4)) {
            if (chunk.length - nameLen < 2) continue
            val orgPart = chunk.substring(0, chunk.length - nameLen)
            val namePart = chunk.substring(chunk.length - nameLen)
            if (!looksLikePersonName(namePart)) continue
            if (nameLen == 4 && !startsWithCompoundSurname(namePart)) continue
            val suffixLen = longestOrgSuffixLength(orgPart)
            if (suffixLen > 0) {
                if (bestOrgPrefixSplit == null || suffixLen > bestOrgPrefixSplit.first) {
                    bestOrgPrefixSplit = Triple(suffixLen, orgPart, namePart)
                }
            }
        }

        // B. Name prefix + Org suffix (e.g. "李明财务部", "张三华为科技", "王建国市教育局")
        var bestNamePrefixSplit: Triple<Int, String, String>? = null
        for (nameLen in intArrayOf(2, 3, 4)) {
            if (chunk.length - nameLen < 2) continue
            val namePart = chunk.substring(0, nameLen)
            val orgPart = chunk.substring(nameLen)
            if (!looksLikePersonName(namePart)) continue
            if (nameLen == 4 && !startsWithCompoundSurname(namePart)) continue
            val suffixLen = longestOrgSuffixLength(orgPart)
            if (suffixLen > 0) {
                if (bestNamePrefixSplit == null || suffixLen > bestNamePrefixSplit.first) {
                    bestNamePrefixSplit = Triple(suffixLen, namePart, orgPart)
                }
            }
        }

        val chooseOrgFirst = when {
            bestOrgPrefixSplit != null && bestNamePrefixSplit == null -> true
            bestOrgPrefixSplit == null && bestNamePrefixSplit != null -> false
            bestOrgPrefixSplit != null && bestNamePrefixSplit != null ->
                bestOrgPrefixSplit.first >= bestNamePrefixSplit.first
            else -> return false
        }

        if (chooseOrgFirst) {
            val (_, orgPart, namePart) = bestOrgPrefixSplit!!
            addIfClean(namePart, out)
            addOrgIfClean(orgPart, out)
        } else {
            val (_, namePart, orgPart) = bestNamePrefixSplit!!
            addIfClean(namePart, out)
            addOrgIfClean(orgPart, out)
        }
        return true
    }

    private fun longestOrgSuffixLength(orgPart: String): Int {
        if (orgPart.length < 2) return 0
        for (suffix in ORG_SUFFIXES) {
            if (orgPart.endsWith(suffix)) return suffix.length
        }
        return 0
    }

    private fun addOrgIfClean(orgPart: String, out: LinkedHashSet<String>) {
        val candidate = if (orgPart.length in 2..6) {
            orgPart
        } else {
            trimLegalCompanyTail(orgPart) ?: return
        }
        addIfClean(candidate, out)
    }

    private fun trimLegalCompanyTail(orgPart: String): String? {
        for (tail in LEGAL_COMPANY_TAILS) {
            if (orgPart.endsWith(tail)) {
                val core = orgPart.removeSuffix(tail)
                if (core.length in 2..6) return core
            }
        }
        return null
    }

    private fun addIfClean(term: String, out: LinkedHashSet<String>) {
        if (term.length in 2..6 && term !in GENERIC_NOISE_WORDS) {
            out.add(term)
        }
    }

    private fun startsWithCompoundSurname(text: String): Boolean =
        text.length >= 2 && text.substring(0, 2) in COMPOUND_SURNAMES

    private fun looksLikePersonName(text: String): Boolean {
        if (text.length < 2 || text in GENERIC_NOISE_WORDS) return false
        if (startsWithCompoundSurname(text)) {
            return text.length in 3..4
        }
        return text.length in 2..3 && SINGLE_SURNAMES.indexOf(text[0]) >= 0
    }
}
