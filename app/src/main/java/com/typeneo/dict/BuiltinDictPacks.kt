package com.typeneo.dict

/**
 * Bundled domain dictionary packs shipped under `app/src/main/assets/builtin_dicts/`.
 *
 * Packs with `defaultEnabled = true` (currently `daily_colloquial`) are compiled and mounted
 * automatically once on first startup, guarded by a `.automounted` sentinel so explicit user
 * toggle-off is never overridden. All other packs remain **default OFF**.
 */
data class BuiltinDictPack(
    val id: String,
    val name: String,
    val subtitle: String,
    val assetPath: String,
    val approxCountLabel: String,
    val defaultEnabled: Boolean = false,
) {
    val shardFileName: String
        get() = "builtin_$id.tnshd1"
}

object BuiltinDictCatalog {
    val packs: List<BuiltinDictPack> = listOf(
        BuiltinDictPack(
            id = "daily_colloquial",
            name = "日常口语与高频生活",
            subtitle = "高频口语短句、职场沟通、餐饮外卖、日常出行与现代生活表达（默认开启）",
            assetPath = "builtin_dicts/builtin_daily_colloquial.txt",
            approxCountLabel = "约 3,900 词",
            defaultEnabled = true,
        ),
        BuiltinDictPack(
            id = "thuocl_it",
            name = "科技与互联网（THUOCL IT）",
            subtitle = "清华开源计算机、软件、网络与人工智能专业词汇",
            assetPath = "builtin_dicts/builtin_thuocl_it.txt",
            approxCountLabel = "约 8,000 词",
        ),
        BuiltinDictPack(
            id = "gov_admin",
            name = "政务公文与行政办公",
            subtitle = "公文写作、机关部门、督查整改与日常行政高频短语",
            assetPath = "builtin_dicts/builtin_gov_admin.txt",
            approxCountLabel = "约 700 词",
        ),
        BuiltinDictPack(
            id = "thuocl_law",
            name = "法律与行政法规（THUOCL Law）",
            subtitle = "清华开源法学、民商刑法与行政诉讼高频术语",
            assetPath = "builtin_dicts/builtin_thuocl_law.txt",
            approxCountLabel = "约 6,000 词",
        ),
        BuiltinDictPack(
            id = "thuocl_caijing",
            name = "财经与商业办公（THUOCL Finance）",
            subtitle = "清华开源金融、财务、投研与市场营销常用词汇",
            assetPath = "builtin_dicts/builtin_thuocl_caijing.txt",
            approxCountLabel = "约 3,800 词",
        ),
        BuiltinDictPack(
            id = "hot_memes_ent",
            name = "网络热梗与文娱热词",
            subtitle = "社交媒体热词、职场情绪梗、影视综艺与消费流行语",
            assetPath = "builtin_dicts/builtin_hot_memes_ent.txt",
            approxCountLabel = "约 1,480 词",
        ),
        BuiltinDictPack(
            id = "life_maternal",
            name = "生活与母婴育儿",
            subtitle = "孕产护理、新生儿喂养、辅食早教、儿童健康与居家日常生活高频词",
            assetPath = "builtin_dicts/builtin_life_maternal.txt",
            approxCountLabel = "约 1,250 词",
        ),
        BuiltinDictPack(
            id = "film_tv_variety",
            name = "影视综艺与娱乐热词",
            subtitle = "电影院线、热播剧集、综艺选秀、动漫追番与影评弹幕高频词",
            assetPath = "builtin_dicts/builtin_film_tv_variety.txt",
            approxCountLabel = "约 1,180 词",
        ),
    )

    fun findById(id: String): BuiltinDictPack? = packs.firstOrNull { it.id == id }

    fun packIdFromShard(shardIdOrPath: String): String? {
        val lower = shardIdOrPath.replace('\\', '/').lowercase()
        val fileName = lower.substringAfterLast('/')
        return packs.firstOrNull { fileName == it.shardFileName.lowercase() || lower.contains(it.shardFileName.lowercase()) }?.id
    }

    fun isBuiltinShard(shardIdOrPath: String): Boolean = packIdFromShard(shardIdOrPath) != null
}
