#!/usr/bin/env python3
"""Build zero-PII modern colloquial Chinese benchmark `eval_v5_colloquial.json`.

Strictly disjoint from `eval_v2_stratified.json`, `eval_v3_sentence.json`, and
`eval_v4_domain_ctx24.json`, and splits `dev` / `final_eval` cleanly with ZERO overlap.

Buckets (balanced across `dev` and frozen `final_eval`):
- `v_ge_o_colloquial`: spoken `V+个+O` / `...先` / `V+一下` phrases (including free combos NOT in `builtin_daily_colloquial.txt`)
- `daily_chat_short`: everyday spoken responses, reactions, & short chat sentences
- `life_errands_food`: dining, delivery, commute, shopping, errands spoken clauses
- `work_casual_ctx24`: casual workplace chat with 12-24 char conversational context
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from xiaohe_encoder import DEFAULT_XIAOHE_TABLE_PATH, XiaoheTable  # noqa: E402

ZERO_INITIAL_CODES = frozenset(
    {"aa", "ah", "ai", "an", "ao", "ee", "eg", "ei", "en", "er", "oo", "ou"}
)
NV_LV_CODES = frozenset({"nv", "nt", "lv", "lt"})

# Each tuple: (prev_word, target_text, pinyin_tuple)
_DEV_ITEMS: dict[str, list[tuple[str, str, tuple[str, ...]]]] = {
    "v_ge_o_colloquial": [
        ("", "上个班先", ("shang", "ge", "ban", "xian")),
        ("", "摸个鱼先", ("mo", "ge", "yu", "xian")),
        ("", "吹个水先", ("chui", "ge", "shui", "xian")),
        ("", "歇个气先", ("xie", "ge", "qi", "xian")),
        ("", "打个盹先", ("da", "ge", "dun", "xian")),
        ("", "蹭个饭先", ("ceng", "ge", "fan", "xian")),
        ("", "啃个瓜先", ("ken", "ge", "gua", "xian")),
        ("", "补个觉先", ("bu", "ge", "jiao", "xian")),
        ("", "溜个弯先", ("liu", "ge", "wan", "xian")),
        ("", "冲个凉先", ("chong", "ge", "liang", "xian")),
        ("", "撸个铁先", ("lu", "ge", "tie", "xian")),
        ("", "抢个券先", ("qiang", "ge", "quan", "xian")),
        ("我刚到家准备先", "换个鞋先", ("huan", "ge", "xie", "xian")),
        ("太热了出去", "买瓶冰水", ("mai", "ping", "bing", "shui")),
        ("中午没时间先", "啃口面包", ("ken", "kou", "mian", "bao")),
        ("好久没聚了周末", "约顿烧烤", ("yue", "dun", "shao", "kao")),
        ("今天挺累的打算", "泡壶热茶", ("pao", "hu", "re", "cha")),
        ("电脑又卡了先", "清下垃圾", ("qing", "xia", "la", "ji")),
        ("这个文件你先", "帮我瞄眼", ("bang", "wo", "miao", "yan")),
        ("顺路下楼帮我", "捎杯豆浆", ("shao", "bei", "dou", "jiang")),
    ],
    "daily_chat_short": [
        ("", "这波不亏", ("zhe", "bo", "bu", "kui")),
        ("", "挺离谱的", ("ting", "li", "pu", "de")),
        ("", "笑不活了", ("xiao", "bu", "huo", "le")),
        ("", "你别急啊", ("ni", "bie", "ji", "a")),
        ("", "我服了你", ("wo", "fu", "le", "ni")),
        ("", "算我输吧", ("suan", "wo", "shu", "ba")),
        ("", "说来话长", ("shuo", "lai", "hua", "chang")),
        ("", "真没绷住", ("zhen", "mei", "beng", "zhu")),
        ("", "早点躺平", ("zao", "dian", "tang", "ping")),
        ("", "纯属巧合", ("chun", "shu", "qiao", "he")),
        ("", "怪不好意思", ("guai", "bu", "hao", "yi", "si")),
        ("", "看破不说破", ("kan", "po", "bu", "shuo", "po")),
        ("昨晚熬夜追剧今天早上", "起不来了", ("qi", "bu", "lai", "le")),
        ("听说下周又要连续加班", "心态崩了", ("xin", "tai", "beng", "le")),
        ("他那个方案写得真是", "没谁了", ("mei", "shei", "le")),
        ("我觉得你说的确实", "很有道理", ("hen", "you", "dao", "li")),
        ("别想那么多了今晚", "早点歇着", ("zao", "dian", "xie", "zhe")),
        ("刚刚差点把手机摔地上", "吓我一跳", ("xia", "wo", "yi", "tiao")),
        ("这周雨下个不停阳台", "衣服没干", ("yi", "fu", "mei", "gan")),
        ("周末在家躺了一整天", "真舒坦啊", ("zhen", "shu", "tan", "a")),
    ],
    "life_errands_food": [
        ("", "顺路买点菜", ("shun", "lu", "mai", "dian", "cai")),
        ("", "点份猪脚饭", ("dian", "fen", "zhu", "jiao", "fan")),
        ("", "买杯冰美式", ("mai", "bei", "bing", "mei", "shi")),
        ("", "外卖快到了", ("wai", "mai", "kuai", "dao", "le")),
        ("", "地铁挤爆了", ("di", "tie", "ji", "bao", "le")),
        ("", "驿站取个件", ("yi", "zhan", "qu", "ge", "jian")),
        ("", "阳台收被子", ("yang", "tai", "shou", "bei", "zi")),
        ("", "楼下拿牛奶", ("lou", "xia", "na", "niu", "nai")),
        ("", "超市抢打折", ("chao", "shi", "qiang", "da", "zhe")),
        ("", "出门忘带伞", ("chu", "men", "wang", "dai", "san")),
        ("今天不想做饭了我们", "下楼吃面", ("xia", "lou", "chi", "mian")),
        ("你点奶茶的话帮我也", "带杯柠檬", ("dai", "bei", "ning", "meng")),
        ("快递刚显示放丰巢了", "待会去拿", ("dai", "hui", "qu", "na")),
        ("下午天气预报说有雨", "记得收衣", ("ji", "de", "shou", "yi")),
        ("晚高峰这段路特别堵", "坐地铁快", ("zuo", "di", "tie", "kuai")),
        ("冰箱里面啥也没剩了", "去补点货", ("qu", "bu", "dian", "huo")),
        ("这家烧烤摊味道不错", "下次再来", ("xia", "ci", "zai", "lai")),
        ("刚点的外卖撒了一半", "真是无语", ("zhen", "shi", "wu", "yu")),
        ("手机充电线又找不到", "借我用下", ("jie", "wo", "yong", "xia")),
        ("天气突然降了好多度", "多穿件衣", ("duo", "chuan", "jian", "yi")),
    ],
    "work_casual_ctx24": [
        ("今天这个需求改动不大我这边争取下班前先", "搞定掉", ("gao", "ding", "diao")),
        ("刚才开会讨论的方案我整理了一下待会发到", "群里面", ("qun", "li", "mian")),
        ("你帮我看下这个报错日志是不是接口又突然", "超时了", ("chao", "shi", "le")),
        ("下午两点还有个评审会大家记得提前十分钟", "进会议", ("jin", "hui", "yi")),
        ("这版测试包我已经打包好了你装到真机上面", "测一下", ("ce", "yi", "xia")),
        ("老板刚问起上周的进度咱们要不要先简单去", "汇报下", ("hui", "bao", "xia")),
        ("报销的发票我昨晚已经上传了麻烦财务帮忙", "审核下", ("shen", "he", "xia")),
        ("明天上午我要去医院复查先在系统里面提个", "请假单", ("qing", "jia", "dan")),
        ("刚才网络断了一下导致刚才那段发言我完全", "没听清", ("mei", "ting", "qing")),
        ("下周五就是月底了各组抓紧把这周的总结先", "写完吧", ("xie", "wan", "ba")),
        ("我把设计稿的新链接发你邮箱了你抽空打开", "瞧一眼", ("qiao", "yi", "yan")),
        ("今天上午一直忙着修线上问题午饭到现在还", "没来及", ("mei", "lai", "ji")),
        ("如果明天下雨就不去团建了改成在公司附近", "吃火锅", ("chi", "huo", "guo")),
        ("麻烦把那份报价单再核对一遍没问题我们就", "盖章发", ("gai", "zhang", "fa")),
        ("你这周的任务排得太满了要不把那块先分我", "做一点", ("zuo", "yi", "dian")),
        ("刚拉完最新代码好像有两处冲突我先在本地", "解决掉", ("jie", "jue", "diao")),
        ("等会儿开完站会我们两个人顺便拉个小会去", "对下表", ("dui", "xia", "biao")),
        ("这个客户比较着急希望咱们今晚能先给一版", "初稿看", ("chu", "gao", "kan")),
        ("系统刚提示内存占满了先把不用的测试服务", "关了吧", ("guan", "le", "ba")),
        ("我马上要进地铁可能没信号有什么急事直接", "打语音", ("da", "yu", "yin")),
    ],
}

_TEST_ITEMS: dict[str, list[tuple[str, str, tuple[str, ...]]]] = {
    "v_ge_o_colloquial": [
        ("", "蹲个坑先", ("dun", "ge", "keng", "xian")),
        ("", "烫个发先", ("tang", "ge", "fa", "xian")),
        ("", "炫个瓜先", ("xuan", "ge", "gua", "xian")),
        ("", "搬个砖先", ("ban", "ge", "zhuan", "xian")),
        ("", "刷个牙先", ("shua", "ge", "ya", "xian")),
        ("", "洗个车先", ("xi", "ge", "che", "xian")),
        ("", "剪个片先", ("jian", "ge", "pian", "xian")),
        ("", "存个图先", ("cun", "ge", "tu", "xian")),
        ("", "热个菜先", ("re", "ge", "cai", "xian")),
        ("", "晒个被先", ("shai", "ge", "bei", "xian")),
        ("", "薅个毛先", ("hao", "ge", "mao", "xian")),
        ("", "挂个水先", ("gua", "ge", "shui", "xian")),
        ("晚上凉快了下去", "溜达一圈", ("liu", "da", "yi", "quan")),
        ("刚买的新手机先", "贴张钢膜", ("tie", "zhang", "gang", "mo")),
        ("这周太忙还没空", "理下头发", ("li", "xia", "tou", "fa")),
        ("回家顺便帮我", "买盒草莓", ("mai", "he", "cao", "mei")),
        ("饭点到了先去", "占张桌子", ("zhan", "zhang", "zhuo", "zi")),
        ("有点饿了夜里", "煮碗面条", ("zhu", "wan", "mian", "tiao")),
        ("明天还要早起先", "定个闹表", ("ding", "ge", "nao", "biao")),
        ("等会儿有空帮我", "看下代码", ("kan", "xia", "dai", "ma")),
    ],
    "daily_chat_short": [
        ("", "真有一套", ("zhen", "you", "yi", "tao")),
        ("", "别整这出", ("bie", "zheng", "zhe", "chu")),
        ("", "我真服啦", ("wo", "zhen", "fu", "la")),
        ("", "太懂事了", ("tai", "dong", "shi", "le")),
        ("", "好久不见", ("hao", "jiu", "bu", "jian")),
        ("", "听劝准没错", ("ting", "quan", "zhun", "mei", "cuo")),
        ("", "这就去办", ("zhe", "jiu", "qu", "ban")),
        ("", "太有梗了", ("tai", "you", "geng", "le")),
        ("", "稳如老狗", ("wen", "ru", "lao", "gou")),
        ("", "真是绝绝", ("zhen", "shi", "jue", "jue")),
        ("", "差点笑喷", ("cha", "dian", "xiao", "pen")),
        ("", "一点没变", ("yi", "dian", "mei", "bian")),
        ("刚才差点睡过头幸好", "赶上了车", ("gan", "shang", "le", "che")),
        ("这个电影开头很闷后面", "越看越爽", ("yue", "kan", "yue", "shuang")),
        ("今天太阳这么好真适合", "出去溜达", ("chu", "qu", "liu", "da")),
        ("他每次都说马上就到", "其实没出", ("qi", "shi", "mei", "chu")),
        ("你买的那双鞋子看着", "挺舒服的", ("ting", "shu", "fu", "de")),
        ("这几天降温特别厉害", "别冻着了", ("bie", "dong", "zhe", "le")),
        ("咱们好久没一起吃顿", "像样的饭", ("xiang", "yang", "de", "fan")),
        ("昨晚睡得挺早今天精神", "好多了呀", ("hao", "duo", "le", "ya")),
    ],
    "life_errands_food": [
        ("", "喝碗绿豆汤", ("he", "wan", "lv", "dou", "tang")),
        ("", "点个黄焖鸡", ("dian", "ge", "huang", "men", "ji")),
        ("", "买份手抓饼", ("mai", "fen", "shou", "zhua", "bing")),
        ("", "公交刚开走", ("gong", "jiao", "gang", "kai", "zou")),
        ("", "忘了交电费", ("wang", "le", "jiao", "dian", "fei")),
        ("", "快递被拒收", ("kuai", "di", "bei", "ju", "shou")),
        ("", "猫粮快见底", ("mao", "liang", "kuai", "jian", "di")),
        ("", "屋里好闷热", ("wu", "li", "hao", "men", "re")),
        ("", "顺手扔垃圾", ("shun", "shou", "reng", "la", "ji")),
        ("", "楼下修拉链", ("lou", "xia", "xiu", "la", "lian")),
        ("今晚想喝点热乎的去", "煮锅粥喝", ("zhu", "guo", "zhou", "he")),
        ("这家奶茶味道太甜了", "下次半糖", ("xia", "ci", "ban", "tang")),
        ("早饭没来及吃路边买", "两个肉包", ("liang", "ge", "rou", "bao")),
        ("骑车忘记戴头盔差点", "被罚钱了", ("bei", "fa", "qian", "le")),
        ("楼下新开的超市今天", "全场八折", ("quan", "chang", "ba", "zhe")),
        ("客厅空调好像不制冷", "喊人来看看", ("han", "ren", "lai", "kan", "kan")),
        ("周末跟爸妈一起去郊", "外摘草莓", ("wai", "zhai", "cao", "mei")),
        ("出门之前一定记得把", "窗户关严", ("chuang", "hu", "guan", "yan")),
        ("刚才外卖小哥送错了", "正在换回", ("zheng", "zai", "huan", "hui")),
        ("今天排了一个小时队", "终于吃到", ("zhong", "yu", "chi", "dao")),
    ],
    "work_casual_ctx24": [
        ("这个需求咱们明天早上再拉个短会重新去", "梳理下", ("shu", "li", "xia")),
        ("刚发你的表格里有一列公式好像不小心被", "删掉了", ("shan", "diao", "le")),
        ("下午我要去客户那边驻场晚点回来再跟你", "同步吧", ("tong", "bu", "ba")),
        ("你先别急着上线等测试那边回归完了再点", "发布吧", ("fa", "bu", "ba")),
        ("昨天提到的那个文档我已经补全了现在就", "发给你", ("fa", "gei", "ni")),
        ("午休时间快结束了大家吃完饭抓紧回来先", "歇五分", ("xie", "wu", "fen")),
        ("今天这个会开得太久了脑子现在有点转不", "动了呀", ("dong", "le", "ya")),
        ("麻烦帮忙把电脑重启一下看下输入法还会", "卡顿吗", ("ka", "dun", "ma")),
        ("我刚刚提交了一个补丁你拉下来帮忙快速", "看一眼", ("kan", "yi", "yan")),
        ("这个月的考勤明天就截止了别忘记及时去", "补下卡", ("bu", "xia", "ka")),
        ("要是下周项目能顺利收尾我请大家一起去", "喝奶茶", ("he", "nai", "cha")),
        ("刚刚语音里面声音有点炸麦你方便重新再", "说一遍", ("shuo", "yi", "bian")),
        ("这批物料周五早上必须寄出你今天提前去", "打包好", ("da", "bao", "hao")),
        ("会议纪要我只记了一半剩下的你这边帮我", "补两句", ("bu", "liang", "ju")),
        ("咱们这个功能上线后用户反馈明显比之前", "顺手多", ("shun", "shou", "duo")),
        ("我今天要早走半小时家里水管坏了得回去", "等师傅", ("deng", "shi", "fu")),
        ("刚问了运维那边说是数据库刚刚抖了一下", "已恢复", ("yi", "hui", "fu")),
        ("下班前记得把工位上的电脑锁屏顺手把灯", "关一下", ("guan", "yi", "xia")),
        ("这个方案预算超了点你看看有没有办法再", "省一点", ("sheng", "yi", "dian")),
        ("明天早上十点前我要交初稿今晚估计还得", "加会儿", ("jia", "hui", "er")),
    ],
}


def _norm(s: str) -> str:
    return "".join(s.strip().lower().split())


def _has_zero_or_nvlv(code: str) -> bool:
    for i in range(0, len(code), 2):
        syl = code[i : i + 2]
        if syl in ZERO_INITIAL_CODES or syl in NV_LV_CODES:
            return True
    return False


def _encode_split(
    split_name: str,
    domain_map: dict[str, list[tuple[str, str, tuple[str, ...]]]],
    table: XiaoheTable,
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    idx = 0
    for bucket in sorted(domain_map.keys()):
        for prev_word, text, pinyins in domain_map[bucket]:
            assert len(text) == len(pinyins), f"Length mismatch: {text} vs {pinyins}"
            code = table.word_pinyin_to_xiaohe(pinyins)
            assert len(code) == len(text) * 2, f"Bad xiaohe code len: {text} -> {code}"
            for i in range(0, len(code), 2):
                syl = code[i : i + 2]
                assert table.is_valid_syllable(syl), f"Invalid syllable {syl} in {text} ({code})"
            if prev_word:
                assert 4 <= len(prev_word) <= 24, f"prev_word len out of [4,24]: {len(prev_word)} ({prev_word})"
            idx += 1
            out.append(
                {
                    "sample_id": f"{split_name}5_{idx:04d}",
                    "code": code,
                    "text": text,
                    "bucket": bucket,
                    "syllable_count": len(text),
                    "is_short_word": len(text) <= 2,
                    "is_en_whitelist": False,
                    "is_hard_neg": False,
                    "prev_word": prev_word,
                    "has_zero_or_nvlv": _has_zero_or_nvlv(code),
                }
            )
    return out


def _collect_existing_texts(eval_paths: Sequence[Path]) -> set[str]:
    existing: set[str] = set()
    for p in eval_paths:
        if not p.is_file():
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        for sp in ("dev", "final_eval"):
            for it in doc.get("splits", {}).get(sp, []):
                if not it.get("is_en_whitelist", False):
                    existing.add(_norm(str(it["text"])))
    return existing


def build_eval_v5_dataset(
    table: XiaoheTable | None = None,
    exclude_paths: Sequence[Path] | None = None,
) -> dict[str, object]:
    if table is None:
        table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)

    dev_items = _encode_split("dev", _DEV_ITEMS, table)
    test_items = _encode_split("test", _TEST_ITEMS, table)

    dev_texts = {_norm(str(x["text"])) for x in dev_items}
    test_texts = {_norm(str(x["text"])) for x in test_items}
    overlap_internal = sorted(dev_texts & test_texts)
    if overlap_internal:
        raise AssertionError(f"eval_v5 dev/final_eval overlap: {overlap_internal}")

    if exclude_paths is None:
        eval_dir = REPO_ROOT / "assets-prebuilt" / "eval_v2"
        exclude_paths = [
            eval_dir / "eval_v2_stratified.json",
            eval_dir / "eval_v3_sentence.json",
            eval_dir / "eval_v4_domain_ctx24.json",
        ]
    existing = _collect_existing_texts(exclude_paths)
    overlap_ext = sorted((dev_texts | test_texts) & existing)
    if overlap_ext:
        raise AssertionError(f"eval_v5 overlaps existing eval sets: {overlap_ext}")

    return {
        "schema_version": 1,
        "dataset_id": "eval_v5_colloquial",
        "description": "Zero-PII modern colloquial Chinese benchmark (V+个+O, daily chat, food/errands, casual workplace ctx24)",
        "stats": {
            "dev_count": len(dev_items),
            "final_eval_count": len(test_items),
            "buckets": sorted(_DEV_ITEMS.keys()),
            "iso_count": sum(1 for x in dev_items + test_items if not x["prev_word"]),
            "ctx_count": sum(1 for x in dev_items + test_items if x["prev_word"]),
            "overlap_with_v2_v3_v4": 0,
        },
        "splits": {
            "dev": dev_items,
            "final_eval": test_items,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build eval_v5_colloquial.json benchmark")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "assets-prebuilt" / "eval_v2" / "eval_v5_colloquial.json",
    )
    args = parser.parse_args(argv)

    doc = build_eval_v5_dataset()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(doc["stats"], ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
