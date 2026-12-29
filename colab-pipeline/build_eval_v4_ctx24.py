#!/usr/bin/env python3
"""Build zero-PII multi-domain 16-24 char context benchmark `eval_v4_domain_ctx24.json`.

Domains (balanced across `dev` and frozen `final_eval`, strictly disjoint targets):
- `colloquial_ctx24`: modern daily chat & multi-clause colloquial Chinese
- `gov_admin_ctx24`: government / administration / policy & office writing
- `news_tech_ctx24`: news / software / AI / engineering

Every item carries a realistic `prev_word` context of 12-24 CJK chars, real Xiaohe
double-pinyin codes verified against `XiaoheTable`, and conforms to the exact eval
JSON schema used by `p35_unified_pmi_fusion.py` and `corpus_dedup_v2.py`.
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

# Each tuple: (prev_word_12_to_24_chars, target_text, pinyin_tuple)
# Strictly hand-crafted, zero-PII, non-overlapping with eval_v2/eval_v3.
_DEV_ITEMS: dict[str, list[tuple[str, str, tuple[str, ...]]]] = {
    "colloquial_ctx24": [
        ("今天天气确实不错我们吃完午饭准备一起去公园", "散步", ("san", "bu")),
        ("最近加班实在有点多周末我想在家好好睡个懒觉", "休息", ("xiu", "xi")),
        ("昨晚那家火锅店排队太久了我朋友提议换一家去", "吃饭", ("chi", "fan")),
        ("刚下地铁外面就开始下大雨我忘记带伞只好暂时", "避雨", ("bi", "yu")),
        ("你明天早上出门记得把阳台上的衣服收进来免得", "淋湿", ("lin", "shi")),
        ("我觉得这家咖啡馆的环境非常安静很适合独自", "发呆", ("fa", "dai")),
        ("周末本来打算自驾出去玩的但是高速堵车只好", "改期", ("gai", "qi")),
        ("妈妈让我顺路去菜市场买点新鲜蔬菜晚上回家做", "晚饭", ("wan", "fan")),
        ("这双运动鞋穿了将近两年鞋底已经磨损得厉害该", "换新", ("huan", "xin")),
        ("昨晚追剧不小心熬到凌晨两点今天早上差点没有", "醒来", ("xing", "lai")),
        ("手机电量只剩百分之五了我得赶紧找个地方给它", "充电", ("chong", "dian")),
        ("这个包裹昨天显示已经到了驿站下班顺便过去", "取件", ("qu", "jian")),
        ("天气逐渐转凉早晚温差特别大出门记得多加一件", "外套", ("wai", "tao")),
        ("我们好几个月没见面了找个周末大家聚在一起聊", "聊天", ("liao", "tian")),
        ("厨房里的调味料快用完了明天逛超市的时候顺便", "补货", ("bu", "huo")),
        ("他今天讲话声音有点沙哑应该是感冒了需要多喝", "热水", ("re", "shui")),
    ],
    "gov_admin_ctx24": [
        ("各部门要对照年度目标任务清单进一步压实工作", "责任", ("ze", "ren")),
        ("为确保各项惠企纾困举措落地见效需要加强部门", "协同", ("xie", "tong")),
        ("会后请综合处结合大家提出的修改意见抓紧完善", "细则", ("xi", "ze")),
        ("坚持问题导向和目标导向持续开展常态化督查和", "调度", ("diao", "du")),
        ("聚焦群众急难愁盼问题不断提升基层治理精细化", "水平", ("shui", "ping")),
        ("严格落实公文审核流程确保上报文稿内容严谨且", "妥当", ("tuo", "dang")),
        ("各单位要按季度报送工作进展并同步更新问题整改", "台账", ("tai", "zhang")),
        ("围绕重点产业项目落地进一步优化要素保障机制", "配套", ("pei", "tao")),
        ("坚持依法行政原则稳步推进政务服务事项实现全", "网办", ("wang", "ban")),
        ("结合巡视反馈意见制定整改措施实行清单化闭环", "督办", ("du", "ban")),
        ("要加大政策宣传解读力度让企业真正享受到改革", "红利", ("hong", "li")),
        ("强化数字政府建设推动跨部门数据资源共享互通", "复用", ("fu", "yong")),
        ("切实精简会议数量和文件篇幅为基层干部减负增", "效能", ("xiao", "neng")),
        ("统筹推进老旧管网排查修缮坚决守好城市运行这", "红线", ("hong", "xian")),
        ("根据党组会议部署要求请牵头处室按时提交落实", "简报", ("jian", "bao")),
        ("广泛征求社会各界意见建议并组织相关领域专家", "论证", ("lun", "zheng")),
    ],
    "news_tech_ctx24": [
        ("随着大语言模型推理需求不断增长端侧芯片算力", "跃升", ("yue", "sheng")),
        ("团队在最新基准测试中通过算子融合显著降低了", "延迟", ("yan", "chi")),
        ("分布式存储系统在节点故障后能够自动触发副本", "恢复", ("hui", "fu")),
        ("最新数据显示今年新能源汽车出口规模继续保持", "上扬", ("shang", "yang")),
        ("为了兼顾端侧隐私与识别速度本地语音转写组件", "发布", ("fa", "bu")),
        ("工程团队重构了异步渲染管线使高帧率滚动更加", "流畅", ("liu", "chang")),
        ("安全研究团队在例行审计中及时修复了一个严重", "漏洞", ("lou", "dong")),
        ("多家科技企业联合发布开源协议推动跨平台接口", "互通", ("hu", "tong")),
        ("新一代固态电池在能量密度和循环寿命方面实现", "飞跃", ("fei", "yue")),
        ("面对突发流量高峰后端网关会自动启动限流降级", "熔断", ("rong", "duan")),
        ("编译器针对移动端向量指令集开启优化后显著减小", "体积", ("ti", "ji")),
        ("自动化回归测试流水线每次提交都会验证核心功能", "稳定", ("wen", "ding")),
        ("研究人员利用稀疏注意力机制把长文本上下文窗口", "扩展", ("kuo", "zhan")),
        ("全球航运市场受季节性因素影响本周集装箱运价", "回落", ("hui", "luo")),
        ("气象台发布寒潮预警预计未来三天北方地区大幅", "降温", ("jiang", "wen")),
        ("开发框架升级后热重载速度加快明显改善了前端", "效率", ("xiao", "lv")),
    ],
}

_TEST_ITEMS: dict[str, list[tuple[str, str, tuple[str, ...]]]] = {
    "colloquial_ctx24": [
        ("明天早上有个重要面试今晚我得提前把闹钟定好", "早睡", ("zao", "shui")),
        ("冰箱里的牛奶快过保质期了今天下午记得把它给", "喝掉", ("he", "diao")),
        ("外面风特别大骑电动车上班的朋友记得戴好防风", "手套", ("shou", "tao")),
        ("昨天买的苹果味道特别清甜晚饭后我削两个大家", "分享", ("fen", "xiang")),
        ("这个周末如果天气晴朗的话我们打算去郊外湖边", "露营", ("lu", "ying")),
        ("最近电脑开机速度越来越慢估计是后台启动太多", "插件", ("cha", "jian")),
        ("下楼拿外卖的时候忘了带钥匙幸好家里还有人在", "开门", ("kai", "men")),
        ("这本小说前面铺垫虽然有点长但是看到后面特别", "精彩", ("jing", "cai")),
        ("健身教练建议我每次力量训练结束都要认真做完", "拉伸", ("la", "shen")),
        ("小区楼下新开了一家面包店每天早上路过都觉得", "很香", ("hen", "xiang")),
        ("假期火车票太难抢了幸亏提前设置了候补终于买", "成功", ("cheng", "gong")),
        ("家里猫咪最近特别掉毛每天都得花点时间帮它梳", "顺毛", ("shun", "mao")),
        ("昨晚雨下了一整夜今天早上起来觉得空气特别清", "凉爽", ("liang", "shuang")),
        ("刚学做菜火候还没掌握好差点把锅里的青菜炒糊", "尴尬", ("gan", "ga")),
        ("孩子马上要上小学了最近我们正在对比附近的各", "学区", ("xue", "qu")),
        ("朋友送了我一盒茶叶闻起来非常清香晚上泡一杯", "品尝", ("pin", "chang")),
    ],
    "gov_admin_ctx24": [
        ("各县区要紧盯年度考核指标抓紧补齐短板弱项并", "攻坚", ("gong", "jian")),
        ("完善跨部门联合巡查机制合力维护良好市场", "规矩", ("gui", "ju")),
        ("充分发挥社区网格员作用把矛盾纠纷化解在基层", "萌芽", ("meng", "ya")),
        ("加快完善老旧小区配套设施改造不断增强居民的", "幸福", ("xing", "fu")),
        ("围绕营商环境持续优化进一步压缩企业开办审批", "时限", ("shi", "xian")),
        ("坚持绿水青山理念扎实做好重点流域生态环境综合", "治理", ("zhi", "li")),
        ("定期组织业务骨干开展政策法规培训不断提升其", "素质", ("su", "zhi")),
        ("强化财政预算绩效管理把有限资金用在刀刃上提升", "实效", ("shi", "xiao")),
        ("加强重大项目全周期跟踪调度确保如期开工顺利", "投产", ("tou", "chan")),
        ("落实防火巡查值守要求全面清理重点场所各类", "火情", ("huo", "qing")),
        ("深入基层一线开展调查研究切实掌握第一手真实", "情况", ("qing", "kuang")),
        ("严格执行值班值守和信息报送制度遇有突发事件", "处置", ("chu", "zhi")),
        ("统筹做好稳就业促增收工作重点帮扶高校毕业生", "就业", ("jiu", "ye")),
        ("持续深化放管服改革全面推行高频事项掌上便捷", "办理", ("ban", "li")),
        ("健全完善长效监督考核机制推动各项决策部署落地", "见效", ("jian", "xiao")),
        ("认真梳理代表委员建议提案按时保质完成答复和", "办结", ("ban", "jie")),
    ],
    "news_tech_ctx24": [
        ("为了避免低精度量化带来明显掉点工程团队保留", "精度", ("jing", "du")),
        ("新型传感器阵列显著增强了机器人复杂地形下的", "感知", ("gan", "zhi")),
        ("开源社区最近发布了新版构建工具把增量编译耗时", "缩短", ("suo", "duan")),
        ("央行发布最新报告指出当前市场流动性总体保持", "充裕", ("chong", "yu")),
        ("随着高速铁路网络进一步延伸沿线城市群加速了", "融合", ("rong", "he")),
        ("数据库引入列式压缩引擎后历史分析查询的吞吐", "翻倍", ("fan", "bei")),
        ("移动端应用启动优化重点放在延迟初始化和资源", "裁剪", ("cai", "jian")),
        ("最新天文观测结果证实该系外行星大气中存在水", "蒸汽", ("zheng", "qi")),
        ("多家医院试点智能辅助分诊系统有效缓解了门诊", "拥堵", ("yong", "du")),
        ("通过动态批处理调度策略服务器显卡利用率得到", "提高", ("ti", "gao")),
        ("新版系统收紧了隐私授权策略阻止后台私自", "抓包", ("zhua", "bao")),
        ("光伏电站并网规模不断扩大储能调峰配套建设也", "提速", ("ti", "su")),
        ("研发人员改进了声学降噪算法在嘈杂地铁环境中", "清晰", ("qing", "xi")),
        ("国内多个港口启用自动化无人集卡实现全天候稳定", "装卸", ("zhuang", "xie")),
        ("通过引入分层缓存架构热点接口平均响应时间大幅", "下降", ("xia", "jiang")),
        ("团队正在评估不同词表压缩方案以平衡内存与", "耗时", ("hao", "shi")),
    ],
}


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
            assert 12 <= len(prev_word) <= 24, f"prev_word len out of [12, 24]: {len(prev_word)} ({prev_word})"
            idx += 1
            out.append(
                {
                    "sample_id": f"{split_name}4_{idx:04d}",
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


def build_eval_v4_dataset(table: XiaoheTable | None = None) -> dict[str, object]:
    if table is None:
        table = XiaoheTable.load(DEFAULT_XIAOHE_TABLE_PATH)

    dev_items = _encode_split("dev", _DEV_ITEMS, table)
    test_items = _encode_split("test", _TEST_ITEMS, table)

    dev_texts = {str(x["text"]) for x in dev_items}
    test_texts = {str(x["text"]) for x in test_items}
    overlap = sorted(dev_texts & test_texts)
    if overlap:
        raise AssertionError(f"eval_v4 dev/final_eval overlap: {overlap}")

    return {
        "schema_version": 1,
        "dataset_id": "eval_v4_domain_ctx24",
        "description": "Zero-PII multi-domain 16-24 char context benchmark (colloquial, gov_admin, news_tech)",
        "stats": {
            "dev_count": len(dev_items),
            "final_eval_count": len(test_items),
            "domains": sorted(_DEV_ITEMS.keys()),
            "min_prev_word_chars": min(len(str(x["prev_word"])) for x in dev_items + test_items),
            "max_prev_word_chars": max(len(str(x["prev_word"])) for x in dev_items + test_items),
        },
        "splits": {
            "dev": dev_items,
            "final_eval": test_items,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build eval_v4_domain_ctx24.json benchmark")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "assets-prebuilt" / "eval_v2" / "eval_v4_domain_ctx24.json",
    )
    args = parser.parse_args(argv)

    doc = build_eval_v4_dataset()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(doc["stats"], ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
