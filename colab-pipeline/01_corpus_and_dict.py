"""Step 1 (A1-01): Corpus preparation, Xiaohe 410 validation, collision matrix & EN whitelist.

Provides:
- Deterministic golden-sample Chinese lexicon covering RK-01..RK-04, IX-03, IX-04
- High-frequency Chinese starter lexicon (extendable with full 200k-300k corpus in Colab)
- Curated 2,000+ English tech/everyday whitelist source for `TNENW1`
- `Standard14` vs `LowConflict14` collision matrix on identical text
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Sequence

try:
    from .binary_compiler import (
        FLOW_ALL,
        SOURCE_CORE,
        TndatWordEntry,
        TnenwEntry,
    )
    from .xiaohe_encoder import (
        DEFAULT_XIAOHE_TABLE_PATH,
        XiaoheTable,
        build_collision_matrix,
    )
except ImportError:
    from binary_compiler import (
        FLOW_ALL,
        SOURCE_CORE,
        TndatWordEntry,
        TnenwEntry,
    )
    from xiaohe_encoder import (
        DEFAULT_XIAOHE_TABLE_PATH,
        XiaoheTable,
        build_collision_matrix,
    )

# Deterministic golden-sample lexicon covering RK-01, RK-02, RK-03, RK-03b, RK-04, IX-03, IX-04
# Format: (word, full_pinyin_tokens, base_count)
GOLDEN_ZH_LEXICON: tuple[tuple[str, tuple[str, ...], float], ...] = (
    # RK-01: 你在打什么 / 你在发什么 (BN UI · ZX DF · DF AS · UI DF · M ER)
    ("你在", ("ni", "zai"), 900.0),
    ("你", ("ni",), 1200.0),
    ("在", ("zai",), 1500.0),
    ("打", ("da",), 700.0),
    ("发", ("fa",), 620.0),
    ("懂", ("dong",), 420.0),
    ("什么", ("shen", "me"), 1100.0),
    ("神", ("shen",), 180.0),
    ("身", ("shen",), 200.0),
    ("么", ("me",), 350.0),
    ("你在打什么", ("ni", "zai", "da", "shen", "me"), 15.0),
    ("你在发什么", ("ni", "zai", "fa", "shen", "me"), 10.0),
    # RK-02: 人工智能 (rf gs vi ng) + forbidden errata verification words
    ("人工智能", ("ren", "gong", "zhi", "neng"), 550.0),
    ("人工", ("ren", "gong"), 320.0),
    ("智能", ("zhi", "neng"), 480.0),
    ("人", ("ren",), 1050.0),
    ("工", ("gong",), 280.0),
    ("知", ("zhi",), 260.0),
    ("能", ("neng",), 680.0),
    ("爹", ("die",), 90.0),      # dp (NOT dt)
    ("啊", ("a",), 820.0),        # aa (NOT as)
    ("分", ("fen",), 510.0),      # ff (NOT fn)
    ("非", ("fei",), 400.0),      # fw (NOT fi)
    ("上", ("shang",), 980.0),    # uh (NOT sh)
    ("非常", ("fei", "chang"), 640.0),
    ("分析", ("fen", "xi"), 460.0),
    ("上午", ("shang", "wu"), 380.0),
    # RK-03 & RK-03b: 我今天下午去见陈明轩讨论 (wo jb tm xx wu qu jm if mk xr tc ly)
    ("我", ("wo",), 2000.0),
    ("今天", ("jin", "tian"), 950.0),
    ("下午", ("xia", "wu"), 620.0),
    ("去见", ("qu", "jian"), 120.0),
    ("去", ("qu",), 900.0),
    ("见", ("jian",), 380.0),
    ("陈", ("chen",), 210.0),
    ("明", ("ming",), 260.0),
    ("轩", ("xuan",), 80.0),
    ("陈明", ("chen", "ming"), 22.0),
    ("陈明轩", ("chen", "ming", "xuan"), 12.0),
    ("讨论", ("tao", "lun"), 420.0),
    ("讨", ("tao",), 90.0),
    ("论", ("lun",), 150.0),
    ("晨", ("chen",), 95.0),
    ("鸣", ("ming",), 70.0),
    ("宣", ("xuan",), 85.0),
    ("沉", ("chen",), 100.0),
    ("名", ("ming",), 310.0),
    ("选", ("xuan",), 270.0),
    ("今", ("jin",), 190.0),
    ("天", ("tian",), 520.0),
    ("下", ("xia",), 580.0),
    ("午", ("wu",), 160.0),
    # RK-04 context: 发个 (fa ge)
    ("发个", ("fa", "ge"), 280.0),
    ("个", ("ge",), 1300.0),
    # IX-03 & IX-04: 小 (xn), 小河 (xn he), 天气 (tm qi)
    ("小", ("xiao",), 880.0),
    ("小河", ("xiao", "he"), 160.0),
    ("河", ("he",), 210.0),
    ("天气", ("tian", "qi"), 590.0),
    ("气", ("qi",), 270.0),
    ("和", ("he",), 1400.0),
    ("好", ("hao",), 1150.0),
    ("你好", ("ni", "hao"), 860.0),
    ("我们", ("wo", "men"), 1250.0),
    ("他们", ("ta", "men"), 780.0),
    ("这个", ("zhe", "ge"), 910.0),
    ("那个", ("na", "ge"), 740.0),
    ("时间", ("shi", "jian"), 720.0),
    ("工作", ("gong", "zuo"), 680.0),
    ("学习", ("xue", "xi"), 630.0),
    ("问题", ("wen", "ti"), 660.0),
    ("公司", ("gong", "si"), 600.0),
    ("朋友", ("peng", "you"), 540.0),
    ("地方", ("di", "fang"), 520.0),
    ("手机", ("shou", "ji"), 580.0),
    ("电脑", ("dian", "nao"), 490.0),
    ("输入法", ("shu", "ru", "fa"), 360.0),
    ("双拼", ("shuang", "pin"), 240.0),
    ("小鹤", ("xiao", "he"), 190.0),
    ("女性", ("nv", "xing"), 220.0),    # umlaut nv
    ("旅游", ("lv", "you"), 310.0),     # umlaut lv
    ("虐待", ("nue", "dai"), 60.0),     # umlaut nt
    ("略微", ("lue", "wei"), 110.0),    # umlaut lt
    ("中国", ("zhong", "guo"), 920.0),
    ("北京", ("bei", "jing"), 560.0),
    ("上海", ("shang", "hai"), 550.0),
    ("深圳", ("shen", "zhen"), 470.0),
    ("广州", ("guang", "zhou"), 420.0),
    ("杭州", ("hang", "zhou"), 430.0),
    ("会议", ("hui", "yi"), 400.0),
    ("项目", ("xiang", "mu"), 480.0),
    ("文件", ("wen", "jian"), 450.0),
    ("消息", ("xiao", "xi"), 460.0),
    ("晚上", ("wan", "shang"), 510.0),
    ("明天", ("ming", "tian"), 670.0),
    ("昨天", ("zuo", "tian"), 490.0),
    ("现在", ("xian", "zai"), 830.0),
    ("因为", ("yin", "wei"), 700.0),
    ("所以", ("suo", "yi"), 710.0),
    ("但是", ("dan", "shi"), 790.0),
    ("可以", ("ke", "yi"), 940.0),
    ("没有", ("mei", "you"), 1020.0),
    ("已经", ("yi", "jing"), 690.0),
    ("一起", ("yi", "qi"), 530.0),
    ("大家", ("da", "jia"), 610.0),
    ("知道", ("zhi", "dao"), 820.0),
    ("觉得", ("jue", "de"), 650.0),
    ("喜欢", ("xi", "huan"), 570.0),
    ("开始", ("kai", "shi"), 590.0),
    ("完成", ("wan", "cheng"), 440.0),
    ("准备", ("zhun", "bei"), 430.0),
    ("谢谢", ("xie", "xie"), 750.0),
    ("再见", ("zai", "jian"), 390.0),
    ("晚安", ("wan", "an"), 340.0),
    ("早上", ("zao", "shang"), 410.0),
    ("中午", ("zhong", "wu"), 380.0),
    ("周末", ("zhou", "mo"), 420.0),
    ("计划", ("ji", "hua"), 410.0),
    ("数据", ("shu", "ju"), 500.0),
    ("模型", ("mo", "xing"), 370.0),
    ("词库", ("ci", "ku"), 260.0),
    ("语音", ("yu", "yin"), 390.0),
    ("键盘", ("jian", "pan"), 350.0),
    ("系统", ("xi", "tong"), 530.0),
    ("版本", ("ban", "ben"), 430.0),
    ("更新", ("geng", "xin"), 440.0),
    ("下载", ("xia", "zai"), 460.0),
    ("安装", ("an", "zhuang"), 410.0),
    ("设置", ("she", "zhi"), 450.0),
    ("确认", ("que", "ren"), 400.0),
    ("取消", ("qu", "xiao"), 380.0),
    ("返回", ("fan", "hui"), 390.0),
    ("保存", ("bao", "cun"), 420.0),
    ("删除", ("shan", "chu"), 430.0),
    ("备份", ("bei", "fen"), 300.0),
    ("恢复", ("hui", "fu"), 320.0),
    ("搜索", ("sou", "suo"), 460.0),
    ("密码", ("mi", "ma"), 370.0),
    ("隐私", ("yin", "si"), 280.0),
    ("安全", ("an", "quan"), 470.0),
)

# High-frequency corpus sentences for collision analysis and golden LM training
GOLDEN_CORPUS_SENTENCES: tuple[tuple[str, ...], ...] = (
    ("我", "今天", "下午", "去见", "陈明轩", "讨论"),
    ("我", "今天", "下午", "去见", "陈明", "轩", "讨论"),
    ("我", "今天", "下午", "去", "见", "陈", "明", "轩", "讨论"),
    ("你在打什么",),
    ("你在发什么",),
    ("你在", "打", "什么"),
    ("你在", "发", "什么"),
    ("你在", "懂", "什么"),
    ("人工智能",),
    ("人工", "智能"),
    ("人", "工", "知", "能"),
    ("发个",),
    ("小河", "天气", "好"),
    ("小", "天气", "好"),
    ("你好", "我们", "今天", "一起", "讨论", "项目"),
    ("可以", "分析", "数据", "更新", "模型"),
    ("下午", "会议", "讨论", "人工智能", "计划"),
    ("上午", "完成", "工作", "保存", "文件"),
    ("非常", "喜欢", "小鹤", "双拼", "输入法"),
    ("明天", "晚上", "去见", "朋友", "聊天" if False else "再见"),
    ("我", "现在", "知道", "问题", "已经", "完成"),
    ("大家", "准备", "开始", "学习", "人工智能"),
    ("手机", "电脑", "系统", "版本", "更新"),
    ("备份", "恢复", "词库", "设置", "安全"),
    ("谢谢", "大家", "晚安"),
)

# Tech acronyms & branded casing for TNENW1 (preferred display casing + lower key + boost)
_EN_TECH_PRIORITY: tuple[tuple[str, float, int], ...] = (
    ("app", -3.2, 3),
    ("api", -3.4, 3),
    ("pdf", -3.5, 3),
    ("bug", -3.6, 3),
    ("WiFi", -3.6, 3),
    ("ok", -3.1, 2),
    ("AI", -3.2, 2),
    ("UI", -3.8, 2),
    ("UX", -4.0, 2),
    ("PR", -4.1, 2),
    ("CI", -4.2, 2),
    ("CD", -4.3, 2),
    ("QA", -4.2, 2),
    ("PM", -4.1, 2),
    ("HR", -4.2, 2),
    ("IP", -4.0, 2),
    ("OS", -4.0, 2),
    ("PC", -3.9, 2),
    ("VR", -4.4, 2),
    ("AR", -4.4, 2),
    ("ML", -4.1, 2),
    ("DL", -4.5, 2),
    ("CV", -4.5, 2),
    ("DB", -4.4, 2),
    ("IO", -4.6, 2),
    ("ID", -3.9, 2),
    ("QR", -4.3, 2),
    ("HD", -4.4, 2),
    ("TV", -4.1, 2),
    ("JS", -4.2, 2),
    ("TS", -4.3, 2),
    ("Go", -4.2, 2),
    ("hi", -3.5, 2),
    ("no", -3.6, 2),
    ("go", -4.0, 2),
    ("SDK", -4.0, 3),
    ("CLI", -4.1, 3),
    ("GUI", -4.2, 3),
    ("URL", -3.9, 3),
    ("URI", -4.5, 3),
    ("DNS", -4.3, 3),
    ("TLS", -4.4, 3),
    ("SSL", -4.4, 3),
    ("SSH", -4.2, 3),
    ("VPN", -3.9, 3),
    ("SQL", -3.9, 3),
    ("CPU", -3.8, 3),
    ("GPU", -3.7, 3),
    ("NPU", -4.3, 3),
    ("RAM", -4.0, 3),
    ("ROM", -4.2, 3),
    ("SSD", -4.1, 3),
    ("HDD", -4.6, 3),
    ("USB", -3.8, 3),
    ("NFC", -4.3, 3),
    ("GPS", -4.1, 3),
    ("SIM", -4.2, 3),
    ("SMS", -4.2, 3),
    ("OTP", -4.3, 3),
    ("LLM", -3.7, 3),
    ("NLP", -4.0, 3),
    ("ASR", -4.0, 3),
    ("TTS", -4.1, 3),
    ("OCR", -4.1, 3),
    ("RAG", -4.2, 3),
    ("IME", -4.2, 3),
    ("JVM", -4.4, 3),
    ("APK", -4.0, 3),
    ("AAB", -4.6, 3),
    ("NDK", -4.3, 3),
    ("JNI", -4.4, 3),
    ("IDE", -4.1, 3),
    ("Git", -3.7, 3),
    ("Mac", -3.8, 3),
    ("iOS", -3.8, 3),
    ("Win", -4.1, 3),
    ("CSS", -3.9, 3),
    ("XML", -4.1, 3),
    ("CSV", -4.0, 3),
    ("ZIP", -3.9, 3),
    ("RAR", -4.5, 3),
    ("PNG", -3.9, 3),
    ("JPG", -3.9, 3),
    ("GIF", -4.0, 3),
    ("SVG", -4.2, 3),
    ("WAV", -4.4, 3),
    ("PPT", -3.8, 3),
    ("DOC", -3.9, 3),
    ("XLS", -4.1, 3),
    ("TXT", -4.0, 3),
    ("RGB", -4.5, 3),
    ("FPS", -4.1, 3),
    ("DPI", -4.5, 3),
    ("CDN", -4.4, 3),
    ("SLA", -4.6, 3),
    ("KPI", -4.1, 3),
    ("OKR", -4.2, 3),
    ("ROI", -4.3, 3),
    ("CEO", -4.1, 3),
    ("CTO", -4.2, 3),
    ("CFO", -4.5, 3),
    ("COO", -4.5, 3),
    ("VIP", -3.9, 3),
    ("DIY", -4.3, 3),
    ("FAQ", -4.2, 3),
    ("ETA", -4.4, 3),
    ("TBD", -4.4, 3),
    ("BTW", -4.3, 3),
    ("FYI", -4.3, 3),
    ("LOL", -4.4, 3),
    ("OMG", -4.4, 3),
    ("THX", -4.3, 3),
    ("PLS", -4.4, 3),
    ("JSON", -3.7, 3),
    ("YAML", -4.0, 3),
    ("TOML", -4.3, 3),
    ("HTML", -3.8, 3),
    ("HTTP", -3.8, 3),
    ("HTTPS", -3.9, 3),
    ("gRPC", -4.3, 3),
    ("REST", -4.1, 3),
    ("CRUD", -4.5, 3),
    ("OAuth", -4.3, 3),
    ("ONNX", -4.1, 3),
    ("CUDA", -4.2, 3),
    ("SIMD", -4.5, 3),
    ("Rust", -3.9, 3),
    ("Java", -3.8, 3),
    ("Python", -3.6, 3),
    ("Kotlin", -3.8, 3),
    ("Swift", -4.0, 3),
    ("Linux", -3.8, 3),
    ("Android", -3.6, 3),
    ("Docker", -3.8, 3),
    ("GitHub", -3.7, 3),
    ("GitLab", -4.1, 3),
    ("Colab", -3.9, 3),
    ("Gradle", -4.1, 3),
    ("Cargo", -4.1, 3),
    ("Redis", -4.0, 3),
    ("Kafka", -4.2, 3),
    ("Nginx", -4.2, 3),
    ("Excel", -3.8, 3),
    ("Word", -3.8, 3),
    ("PowerPoint", -4.1, 3),
    ("Chrome", -3.9, 3),
    ("Safari", -4.1, 3),
    ("Zoom", -4.0, 3),
    ("Slack", -4.1, 3),
    ("Figma", -4.0, 3),
    ("Notion", -4.0, 3),
    ("Bluetooth", -4.1, 3),
    ("ASAP", -4.2, 3),
    ("README", -4.2, 3),
    ("CHANGELOG", -4.6, 3),
    ("WebRTC", -4.5, 3),
    ("WebSocket", -4.5, 3),
    ("SQLite", -4.1, 3),
    ("Postgres", -4.2, 3),
    ("MySQL", -4.1, 3),
    ("MongoDB", -4.3, 3),
    ("PyTorch", -4.0, 3),
    ("TensorFlow", -4.2, 3),
    ("NumPy", -4.2, 3),
    ("Pandas", -4.2, 3),
    ("TypeScript", -4.0, 3),
    ("JavaScript", -3.9, 3),
    ("React", -4.0, 3),
    ("Vue", -4.1, 3),
    ("Angular", -4.3, 3),
    ("Node", -4.1, 3),
    ("Webpack", -4.4, 3),
    ("Vite", -4.2, 3),
    ("Kubernetes", -4.2, 3),
    ("Terraform", -4.5, 3),
    ("Prometheus", -4.5, 3),
    ("Grafana", -4.5, 3),
    ("Markdown", -4.1, 3),
    ("Unicode", -4.3, 3),
    ("ASCII", -4.3, 3),
    ("Regex", -4.2, 3),
    ("Cron", -4.4, 3),
    ("Mutex", -4.5, 3),
    ("Async", -4.2, 3),
    ("Await", -4.3, 3),
    ("Token", -3.9, 3),
    ("Prompt", -3.9, 3),
    ("Agent", -3.9, 3),
    ("Vector", -4.2, 3),
    ("Embedding", -4.3, 3),
    ("Transformer", -4.3, 3),
    ("Diffusion", -4.4, 3),
    ("Checkpoint", -4.3, 3),
    ("Benchmark", -4.2, 3),
    ("Latency", -4.2, 3),
    ("Throughput", -4.3, 3),
    ("Pipeline", -4.1, 3),
    ("Workflow", -4.1, 3),
    ("Dashboard", -4.2, 3),
    ("Analytics", -4.2, 3),
    ("Telemetry", -4.4, 3),
    ("Schema", -4.2, 3),
    ("Payload", -4.2, 3),
    ("Endpoint", -4.2, 3),
    ("Webhook", -4.3, 3),
    ("Callback", -4.3, 3),
    ("Middleware", -4.4, 3),
    ("Microservice", -4.5, 3),
    ("Container", -4.3, 3),
    ("Cluster", -4.2, 3),
    ("Replica", -4.4, 3),
    ("Shard", -4.3, 3),
    ("Snapshot", -4.2, 3),
    ("Rollback", -4.2, 3),
    ("Failover", -4.5, 3),
    ("Fallback", -4.3, 3),
    ("Timeout", -4.2, 3),
    ("Retry", -4.2, 3),
    ("Throttle", -4.4, 3),
    ("Debounce", -4.5, 3),
    ("Checksum", -4.4, 3),
    ("Manifest", -4.2, 3),
    ("Firmware", -4.4, 3),
    ("Driver", -4.3, 3),
    ("Kernel", -4.2, 3),
    ("Runtime", -4.1, 3),
    ("Compiler", -4.3, 3),
    ("Debugger", -4.4, 3),
    ("Profiler", -4.5, 3),
    ("Linter", -4.5, 3),
    ("Parser", -4.3, 3),
    ("Lexer", -4.6, 3),
    ("Codec", -4.4, 3),
    ("Bitmap", -4.5, 3),
    ("Shader", -4.4, 3),
    ("Texture", -4.4, 3),
    ("Canvas", -4.2, 3),
    ("Viewport", -4.4, 3),
    ("Gesture", -4.3, 3),
    ("Haptic", -4.4, 3),
    ("Widget", -4.2, 3),
    ("Dialog", -4.3, 3),
    ("Drawer", -4.4, 3),
    ("Navbar", -4.4, 3),
    ("Sidebar", -4.4, 3),
    ("Toolbar", -4.3, 3),
    ("Tooltip", -4.4, 3),
    ("Modal", -4.3, 3),
    ("Banner", -4.3, 3),
    ("Badge", -4.3, 3),
    ("Avatar", -4.3, 3),
    ("Emoji", -4.1, 3),
    ("Sticker", -4.3, 3),
    ("Playlist", -4.4, 3),
    ("Podcast", -4.3, 3),
    ("Stream", -4.1, 3),
    ("Upload", -4.0, 3),
    ("Download", -3.9, 3),
    ("Sync", -4.0, 3),
    ("Backup", -4.0, 3),
    ("Restore", -4.1, 3),
    ("Import", -4.0, 3),
    ("Export", -4.0, 3),
    ("Merge", -4.0, 3),
    ("Branch", -4.1, 3),
    ("Commit", -4.0, 3),
    ("Rebase", -4.4, 3),
    ("Deploy", -4.0, 3),
    ("Release", -4.0, 3),
    ("Hotfix", -4.3, 3),
    ("Patch", -4.2, 3),
    ("Build", -4.0, 3),
    ("Debug", -4.0, 3),
    ("Crash", -4.1, 3),
    ("Error", -3.9, 3),
    ("Alert", -4.2, 3),
    ("Queue", -4.2, 3),
    ("Stack", -4.2, 3),
    ("Cache", -4.0, 3),
    ("Proxy", -4.2, 3),
    ("Tokenize", -4.6, 3),
    ("Quantize", -4.6, 3),
    ("Prune", -4.6, 3),
    ("Finetune", -4.4, 3),
    ("Dataset", -4.2, 3),
    ("Corpus", -4.3, 3),
    ("Lexicon", -4.4, 3),
    ("Phoneme", -4.6, 3),
    ("Syllable", -4.4, 3),
    ("Bigram", -4.5, 3),
    ("Trigram", -4.6, 3),
    ("Unigram", -4.6, 3),
    ("Gaussian", -4.6, 3),
    ("Entropy", -4.5, 3),
    ("Logit", -4.6, 3),
    ("Softmax", -4.5, 3),
    ("Dropout", -4.5, 3),
    ("Tensor", -4.3, 3),
    ("Matrix", -4.2, 3),
    ("Scalar", -4.5, 3),
    ("Batch", -4.1, 3),
    ("Epoch", -4.3, 3),
    ("Gradient", -4.4, 3),
    ("Optimizer", -4.5, 3),
    ("Scheduler", -4.4, 3),
    ("Tokenizer", -4.3, 3),
    ("Decoder", -4.2, 3),
    ("Encoder", -4.2, 3),
    ("Backbone", -4.5, 3),
    ("LoRA", -4.3, 3),
    ("FLOPs", -4.6, 3),
    ("TOPS", -4.6, 3),
    ("Mbps", -4.4, 3),
    ("Gbps", -4.6, 3),
    ("MIME", -4.6, 3),
    ("CORS", -4.4, 3),
    ("CSRF", -4.6, 3),
    ("HMAC", -4.6, 3),
    ("SHA", -4.4, 3),
    ("AES", -4.3, 3),
    ("RSA", -4.4, 3),
    ("ECC", -4.6, 3),
    ("KDF", -4.7, 3),
    ("GCM", -4.6, 3),
    ("AAD", -4.7, 3),
    ("TLV", -4.6, 3),
    ("ABI", -4.4, 3),
    ("FFI", -4.4, 3),
    ("IPC", -4.4, 3),
    ("RPC", -4.3, 3),
    ("LRU", -4.4, 3),
    ("FIFO", -4.5, 3),
    ("LIFO", -4.7, 3),
    ("BTree", -4.7, 3),
    ("Trie", -4.5, 3),
    ("Hash", -4.1, 3),
    ("Heap", -4.4, 3),
    ("Pool", -4.3, 3),
    ("Lock", -4.2, 3),
    ("Atomic", -4.4, 3),
    ("Mutex", -4.5, 3),
    ("Thread", -4.2, 3),
    ("Fiber", -4.6, 3),
    ("Spawn", -4.5, 3),
    ("Yield", -4.5, 3),
    ("Flush", -4.4, 3),
    ("Seek", -4.5, 3),
    ("Mmap", -4.5, 3),
    ("Arena", -4.6, 3),
    ("Slice", -4.4, 3),
    ("Tuple", -4.4, 3),
    ("Trait", -4.5, 3),
    ("Crate", -4.5, 3),
    ("Macro", -4.4, 3),
    ("Struct", -4.3, 3),
    ("Enum", -4.3, 3),
    ("Regex", -4.2, 3),
)

# Curated high-frequency everyday English words (combined with _EN_TECH_PRIORITY -> > 2,000 unique words)
_EN_COMMON_WORDS_RAW = """
able about above accept access accord account across act action active activity actual actually
add addition address adjust admin admit adopt adult advance advice advise affair affect afford
afraid after afternoon again against age agency agenda agent aggressive agree agreement ahead aid
aim air aircraft airline airport alarm album alcohol align alike alive all allow almost alone along
already also alter always amazing among amount analysis analyst analyze ancient anger angle angry
animal announce annual another answer anticipate anxiety anxious any anybody anyone anything anyway
anywhere apart apartment apparent apparently appeal appear appearance apple application apply
appoint appointment appreciate approach appropriate approval approve approximate area argue argument
arise arm armed army around arrange arrangement array arrest arrival arrive art article artist
artistic aside ask asleep aspect assault assert assess assessment asset assign assignment assist
assistance assistant associate association assume assumption assure athlete athletic atmosphere
attach attachment attack attempt attend attention attitude attorney attract attractive attribute
audience author authority auto automatic autumn available average avoid awake award aware away
awful baby back background backup bad badly bag bake balance ball ban band bank bar bare barely
barrier base baseball basic basically basis basket basketball bath bathroom battery battle bay be
beach beam bean bear beard beat beautiful beauty because become bed bedroom beer before begin
beginning behalf behave behavior behind being belief believe bell belong below belt bench bend
beneath benefit beside besides best bet better between beyond bias bible bicycle bid big bike bill
billion bind biological bird birth birthday bit bite black blade blame blank blanket blind block
blog blood blow blue board boat body boil bold bomb bond bone bonus book boom boot border bore
boring born borrow boss both bother bottle bottom bounce bound boundary bow bowl box boy brain
branch brand brave bread break breakfast breast breath breathe brick bridge brief briefly bright
brilliant bring broad broadcast broken brother brown brush bubble bucket budget buffer bug build
building bulb bulk bullet bunch burden burn burst bury bus bush business busy but butter button
buy buyer by bye cabin cabinet cable cafe cake calculate calendar call calm camera camp campaign
campus can cancel cancer candidate candle candy cap capable capacity capital captain capture car
carbon card care career careful carefully carpet carrier carry cart case cash cast castle cat
catch category cattle cause caution cave cease ceiling celebrate celebration cell cellular center
central century ceremony certain certainly chain chair chairman challenge chamber champion
championship chance change channel chaos chapter character characteristic characterize charge
charity chart chase chat cheap cheat check cheek cheese chef chemical chemistry chest chicken
chief child childhood chip chocolate choice choose chop chorus church cigarette circle circuit
circumstance cite citizen city civil civilian claim clarify clash class classic classical
classroom clay clean clear clearly clerk clever click client cliff climate climb clinic clinical
clip clock close closely closer closest cloth clothes clothing cloud club clue cluster coach
coal coast coat code coffee coin coincide cold collapse collar colleague collect collection
collector college color column combination combine comedy comfort comfortable command comment
commercial commission commit commitment committee common commonly communicate communication
community commute company comparable compare comparison compete competition competitive
competitor complain complaint complete completely complex complexity compliance complicate
complicated component compose composition comprehensive compress compromise computer concentrate
concentration concept concern concerned concerning concert conclude conclusion concrete condition
conduct conference confidence confident confirm conflict confront confuse confusion connect
connection conscious consensus consequence conservative consider considerable consideration
consist consistent constant constantly constitute construct construction consult consultant
consume consumer consumption contact contain container contemporary content contest context
continue continued continuous contract contrast contribute contribution control controversial
controversy convention conventional conversation convert convince cook cookie cooking cool
cooperate cooperation coordinate cop cope copy copyright core corn corner corporate corporation
correct correction correctly correlate correspond corridor cost costly costume cottage cotton
couch could council counsel count counter country countryside county couple courage course court
cousin cover coverage cow crack craft crash crazy cream create creation creative creativity
creature credit crew crime criminal crisis crisp criteria critic critical criticism criticize
crop cross crowd crowded crucial cruel cruise cry crystal cultural culture cup cupboard cure
curious currency current currently curriculum curtain curve custom customer customize cut cute
cycle dad daily damage damp dance dancer danger dangerous dare dark darkness data database date
daughter dawn day dead deadline deadly deal dealer dear death debate debt decade decay decent
decide decision deck declare decline decorate decrease dedicate deep deeply deer defeat defend
defendant defender defense defensive deficit define definitely definition degree delay delegate
delete deliberate delicate delight deliver delivery demand democracy democrat democratic
demonstrate denial dense density dental deny department departure depend dependent depending
depict deploy deposit depress depressed depression depth deputy derive describe description
desert deserve design designer desire desk desktop desperate despite destroy destruction detail
detailed detect detection detective determine develop developer development device devil devote
dialogue diamond diary dictate dictionary die diet differ difference different differently
difficult difficulty dig digital dignity dimension dining dinner dip direct direction directly
director dirt dirty disability disable disabled disagree disappear disappoint disappointed
disaster disc discipline disclose discount discourage discover discovery discrimination discuss
discussion disease dish disk dismiss disorder display dispute dissolve distance distant distinct
distinction distinguish distribute distribution district disturb dive diverse diversity divide
dividend division divorce do doctor document documentary dog dollar domain domestic dominant
dominate donate donation door dose dot double doubt down downtown dozen draft drag drama dramatic
dramatically draw drawer drawing dream dress drift drill drink drive driver drop drug drum drunk
dry dual duck due dull dumb dump duration during dust dusty duty dynamic each eager ear early
earn earnings earth ease easily east eastern easy eat echo economic economics economist economy
edge edit edition editor editorial educate education educational educator effect effective
effectively efficiency efficient effort egg eight eighteen eighty either elbow elder elderly
elect election electric electrical electricity electronic electron element elementary elephant
elevator eleven eliminate elite else elsewhere email embarrass embrace emerge emergency emission
emotion emotional emphasis emphasize employ employee employer employment empty enable encode
encounter encourage end ending enemy energy enforce enforcement engage engagement engine engineer
engineering enhance enjoy enormous enough ensure enter enterprise entertain entertainment entire
entirely entity entrance entry envelope environment environmental episode equal equally equation
equip equipment equity equivalent era error escape especially essay essential essentially
establish establishment estate estimate eternal ethic ethical ethnic evaluate evaluation even
evening event eventually ever every everybody everyday everyone everything everywhere evidence
evident evil evolution evolve exact exactly exam examination examine example exceed excellent
except exception excess exchange excite excited excitement exciting exclude excuse executive
exercise exhaust exhibit exhibition exist existence existing exit exotic expand expansion
expect expectation expense expensive experience experiment experimental expert explain
explanation explicit explode exploit explore explosion export expose exposure express expression
extend extension extensive extent external extra extraordinary extreme extremely eye fabric face
facility fact factor factory faculty fade fail failure faint fair fairly faith fall false fame
familiar family famous fan fancy fantastic far farm farmer fashion fast fat fatal fate father
fault favor favorite fear feature federal fee feed feedback feel feeling fellow female fence
festival fetch fever few fiber fiction field fifteen fifth fifty fight fighter figure file fill
film filter final finally finance financial find finding fine finger finish fire firm firmly first
fish fishing fist fit fitness five fix fixed flag flame flash flat flavor flaw flee fleet flesh
flex flexible flight flip float flock flood floor flour flow flower fluid flush fly focus fog
fold folk follow follower following fond food fool foot football for forbid force forecast
foreign foreigner forest forever forget forgive fork form formal format formation former formerly
formula forth fortunately fortune forty forum forward foster found foundation founder fountain
four fourteen fourth fraction fragile frame framework frank free freedom freeze french frequency
frequent frequently fresh friction friend friendly friendship frighten frog from front frost
frown frozen fruit frustrate frustration fuel fulfill full fully fun function functional fund
fundamental funding funeral funny fur furniture furthermore fury future gain galaxy gallery game
gang gap garage garden garlic gas gate gather gauge gay gaze gear gender gene general generally
generate generation generous genetic genius genre gentle gentleman gently genuine geography get
ghost giant gift gifted girl girlfriend give given glad glance glass glimpse global globe glory
glove glow glue go goal goat god gold golden golf good goodbye goods gorgeous govern government
governor grab grace grade gradually graduate grain grand grandfather grandmother grant grape graph
graphic grasp grass grateful grave gravity gray great greatly green greet grey grief grin grip
grocery gross ground group grow growth guarantee guard guess guest guide guideline guilt guilty
guitar gun gut guy gym habit habitat hair half hall hammer hand handful handle hang happen
happiness happy harbor hard hardly hardware harm harmful harmony harvest hat hate have hazard
he head headache headline headquarters health healthy hear hearing heart heat heaven heavily
heavy heel height helicopter hell hello help helpful helpless hence her herb here heritage hero
herself hey hidden hide high highlight highly highway hill him himself hint hip hire his
historian historic historical history hit hobby hold holder hole holiday hollow holy home
homeless homework honest honestly honey honor hook hope hopefully horizon horizontal horn horror
horse hospital host hostage hot hotel hour house household housing how however huge human humor
hundred hunger hungry hunt hunter hurry hurt husband hybrid hypothesis ice icon idea ideal
identical identification identify identity ideology idiom idiot idle if ignore ill illegal
illness illustrate illustration image imagination imagine immediate immediately immigrant
immigration immune impact implement implementation implication imply importance important impose
impossible impress impression impressive improve improvement impulse in incentive inch incident
include including income incorporate increase increasingly incredible indeed independence
independent index indicate indication indicator indigenous indirect individual indoor induce
industrial industry inevitable inevitably infant infect infection inflation influence inform
informal information ingredient inherent inherit initial initially initiative inject injury
innocent innovation innovative input inquire inquiry insect insert inside insight insist inspect
inspection inspector inspire install installation instance instant instead instinct institution
institutional instruct instruction instructor instrument insurance insure intact integrate
integration integrity intellectual intelligence intelligent intend intense intensity intention
interact interaction interactive interest interested interesting interior internal international
internet interpret interpretation interrupt interval intervention interview intimate into
introduce introduction invade invasion invent invention invest investigate investigation
investigator investment investor invisible invite involve involved involvement iron irony island
isolate isolated isolation issue it item its itself jacket jam jar jaw jazz jeans jet jewel
jewelry job join joint joke journal journalism journalist journey joy judge judgment judicial
juice jump jungle junior jury just justice justify keep keeper kettle key keyboard kick kid
kill killer killing kind king kingdom kiss kitchen knee knife knock knot know knowledge lab
label labor laboratory lack ladder lady lake lamp land landing landscape lane language lap laptop
large largely laser last late lately later latin latter laugh laughter launch laundry law lawn
lawsuit lawyer lay layer lazy lead leader leadership leading leaf league lean leap learn learner
learning least leather leave lecture left leg legacy legal legend legislation legitimate lemon
lend length lens less lesson let letter level liberal liberty library license lid lie life
lifestyle lifetime lift light lighting lightly lightning like likelihood likely limb limit
limitation limited line linear link lion lip liquid list listen listener literally literary
literature little live lively liver living load loan lobby local locate location lock log logic
logical lonely long lookup loop loose lord lose loss lost lot loud lounge love lovely lover
low lower loyal loyalty luck lucky luggage lunch lung luxury machine mad magazine magic magnetic
magnitude mail main mainly maintain maintenance major majority make maker makeup male mall mama
man manage management manager mandate manipulate manner mansion manual manufacture manufacturer
many map marble march margin marine mark market marketing marriage married marry mask mass
massive master match mate material math mathematical mathematics matter mature max maximum may
maybe mayor me meal mean meaning meaningful meanwhile measure measurement meat mechanic
mechanical mechanism medal media medical medication medicine medium meet meeting melt member
membership memo memory mental mention menu merchant mercy mere merely merit mess message metal
meter method metric microphone microscope middle midnight midst might mild military milk mill
million mind mine mineral minimal minimize minimum minister ministry minor minority minus minute
miracle mirror miss missile mission mistake mix mixed mixture mobile mode model moderate modern
modest modify module moisture mom moment momentum money monitor monkey monster month monthly
mood moon moral more moreover morning mortgage mostly mother motion motivate motivation motor
mount mountain mouse mouth move movement movie much mud multiple multiply mum murder muscle
museum music musical musician must mutual my myself mystery myth nail naked name narrative
narrow nasty nation national native natural naturally nature near nearby nearly neat necessarily
necessary necessity neck need needle negative neglect negotiate negotiation neighbor neighborhood
neither nerve nervous nest net network neutral never nevertheless new newly news newspaper next
nice night nightmare nine nineteen ninety no noble nobody nod noise noisy nominate nomination
none nonetheless noon nor norm normal normally north northern nose not notable note notebook
nothing notice notify notion novel now nowhere nuclear number numerous nurse nut oak obey object
objective obligation observation observe observer obstacle obtain obvious obviously occasion
occasional occasionally occupation occupy occur ocean odd odds of off offend offense offensive
offer office officer official often oh oil ok okay old olympic on once one ongoing onion online
only onto open opening openly operate operating operation operational operator opinion opponent
opportunity oppose opposite opposition opt optic optical optimal optimism optimistic option
optional or oral orange orbit order ordinary organ organic organization organize orientation
origin original originally other otherwise ought our ours ourselves out outcome outdoor outer
outfit outlet outline outlook output outside oven over overall overcome overhang overhead
overlap overlook overnight override overseas oversee oversleep overtake overwhelm owe own owner
ownership pace pack package packet pad page pain painful paint painter painting pair palace pale
palm pan panel panic pants paper parade parallel parameter parent park parking parliament part
partial partially participant participate participation particle particular particularly partly
partner partnership party pass passage passenger passing passion passive past paste pat path
patience patient pattern pause pay payment peace peaceful peak pearl peasant peer pen penalty
pencil penny people pepper per perceive percent percentage perception perfect perfectly perform
performance perhaps period periodic permanent permission permit persist person personal
personality personally perspective persuade pet phase phenomenon philosophy phone photo
photograph photographer photography phrase physical physically physics piano pick picture pie
piece pig pile pill pilot pin pine pink pioneer pipe pit pitch place plain plan plane planet
planner planning plant plastic plate platform play player pleasant please pleased pleasure plenty
plot plug plus pocket poem poet poetry point pointer polar pole police policeman policy polish
polite political politically politician politics poll pollution pond pool poor pop popular
popularity population porch pork port portable portion portrait portray pose position positive
possess possession possibility possible possibly post postal poster pot potato potential
potentially pound pour poverty powder power powerful practical practice praise pray prayer
preach precede precious precise precisely predict prediction prefer preference pregnancy
pregnant prejudice preliminary premise premium preparation prepare presence present presentation
preserve president presidential press pressure presumably pretend pretty prevent previous
previously price pride priest primarily primary prime primitive prince princess principal
principle print printer prior priority prison prisoner privacy private probably problem
procedure proceed process produce producer product production productive productivity profession
professional professor profile profit profound program progress project prominent promise promote
promotion prompt proof proper properly property proportion proposal propose proposed prosecute
prosecution prosecutor prospect protect protection protective protein protest protocol proud prove
provide provider province provision provoke psychological psychologist psychology pub public
publication publicity publish publisher pull pulse pump punch punish punishment pupil purchase
pure purple purpose purse pursue push put puzzle qualify quality quantity quarter queen query
quest question quick quickly quiet quietly quit quite quote rabbit race racial racism rack radar
radical radio rail railroad rain raise rally ramp random range rank rapid rapidly rare rarely rat
rate rather rating ratio rational raw reach react reaction read reader readiness reading ready
real realistic reality realize really realm rear reason reasonable rebel rebuild recall receive
receiver recent recently reception recession recipe recipient recognize recommend recommendation
record recording recover recovery recruit red reduce reduction refer reference reflect reflection
reform refugee refuse regard regarding regardless regime region regional register regret regular
regularly regulate regulation reinforce reject relate relation relationship relative relatively
relax release relevant reliable relief relieve religion religious rely remain remaining remark
remarkable remedy remember remind reminder remote removal remove render rent repair repeat
replace replacement reply report reporter represent representation representative reproduce
republic republic republican reputation request require requirement rescue research researcher
resemble reservation reserve resident resist resistance resolution resolve resort resource
respect respond response responsibility responsible rest restaurant restore restrict restriction
result resume retail retain retire retirement retreat return reveal revenue reverse review
revolution revolutionary reward rhythm rib rice rich rid ride rider ridge ridiculous right
rigid ring riot rise risk risky rival river road roast rob robot rock rocket role roll romantic
roof room root rope rose rough roughly round route routine row royal rub rubber rubbish rude
rug ruin rule ruler rumor run runner running rural rush sad sadly safe safety sail saint sake
salad salary sale sales salt same sample sanction sand sandwich satellite satisfaction satisfy
sauce save saving say scale scan scandal scare scared scary scenario scene schedule scheme
scholar scholarship school science scientific scientist scope score scratch scream screen screw
script sea seal search season seat second secondary secret secretary section sector secure
security see seed seek seem segment seize seldom select selection self sell seller senate senator
send senior sense sensitive sensitivity sensor sentence separate separately sequence series
serious seriously servant serve server service session set setting settle settlement seven
seventeen seventy several severe sex sexual shade shadow shaft shake shall shallow shame shape
share shark sharp sharply shatter she sheep sheer sheet shelf shell shelter shift shine shiny
ship shirt shock shoe shoot shop shopping shore short shortly shot should shoulder shout shove
show shower shrink shrug shut shy sick side sigh sight sign signal signature significance
significant significantly silence silent silk silly silver similar similarly simple simply
simultaneous sin since sing singer single sink sir sister sit site situation six sixteen sixty
size ski skill skilled skin skip skirt skull sky slam slap slave sleep sleeve slice slide
slight slightly slim slip slope slow slowly small smart smash smell smile smoke smooth snap
snow so soap soccer social society sock soft softly software soil solar soldier solid solution
solve some somebody somehow someone something sometimes somewhat somewhere son song soon sorry
sort soul sound soup source south southern space spare spark speak speaker special specialist
specialize species specific specifically speech speed spell spend sphere spice spider spill spin
spirit spiritual spit splash split spoil sponsor spoon sport spot spouse spray spread spring
squad square squeeze stable stadium staff stage stair stake stall stamp stand standard standing
star stare start startup state statement station statistical statistics status stay steady steal
steam steel steep steer stem step stick sticky stiff still stimulate sting stir stock stomach
stone stop storage store storm story stove straight strain strange stranger strap strategic
strategy straw streak stream street strength strengthen stress stretch strict strictly strike
string strip stroke strong strongly structure struggle stuck student studio study stuff stumble
stupid style subject submit subsequent subsidy substance substantial subtle suburb succeed
success successful successfully such suck sudden suddenly sue suffer sufficient sugar suggest
suggestion suicide suit suitable suite sum summary summer summit sun sunlight sunny super
superior supermarket supply support supporter suppose supposed suppress supreme sure surely
surface surgeon surgery surplus surprise surprised surprising surround survey survive survivor
suspect suspend sustain swallow swear sweat sweep sweet swell swim swing switch sword
symbol sympathetic sympathy symptom system table tablet tackle tail tailor take tale talent talk
tall tank tap tape target task taste tax taxi tea teach teacher teaching team tear tech
technical technique technology teen teenager telephone telescope television tell temperature
temple temporary tempt ten tend tendency tennis tense tension tent term terminal terms terrible
territory terror terrorism terrorist test testify testimony text than thank thanks that the
theater theft their them theme themselves then theology theory therapy there thereby therefore
these they thick thief thin thing think thinking third thirst thirsty thirteen thirty this
thorough though thought thousand thread threat threaten three threshold throat through throughout
throw thumb thunder thus ticket tide tie tight tightly till timber time timeline timer tiny
tip tire tired tissue title to tobacco today toe together toilet tolerance tolerate tomato
tomorrow tone tongue tonight too tool tooth top topic torch toss total totally touch tough tour
tourism tourist tournament toward towards towel tower town toy trace track trade tradition
traditional traffic tragedy trail train trainer training trait transfer transform transformation
transition translate translation transmit transparency transparent transport trap trash travel
tray treasure treat treatment treaty tree tremble tremendous trend trial triangle tribe trick
trigger trim trip triumph troop tropical trouble truck true truly trust truth try tube tune
tunnel turn turtle twelve twenty twice twin twist two type typical typically ugly ultimate
ultimately umbrella unable unacceptable unaware uncle uncomfortable unconscious uncover under
undergo undergraduate understand understanding undertake unemployment unexpected unfair unfold
unfortunately unhappy uniform union unique unit unite united unity universal universe university
unknown unless unlike unlikely unlock unnecessary unpleasant until unusual up update upgrade
upon upper upset urban urge urgent us usage use used useful user usual usually utility utilize
utter vacation valid valley valuable value van vanish variable variation variety various vary vast
vegetable vehicle vendor venture venue verb verbal verdict version versus vertical very vessel
veteran via viable vibrant vice victim victory video view viewer village violate violation violent
virtual virtue virus visible vision visit visitor visual vital vivid vocabulary vocal voice
volume voluntary volunteer vote voter vulnerable wage waist wait waiter wake walk wall wallet
wander want war warm warmth warn warning wash waste watch water wave way we weak weakness
wealth wealthy weapon wear weather web website wedding week weekend weekly weigh weight weird
welcome welfare well west western wet whale what whatever wheat wheel when whenever where
whereas wherever whether which while whip whisper white who whoever whole whom whose why wide
widely widespread width wife wild wildlife will willing win wind window wine wing winner winter
wipe wire wisdom wise wish wit with withdraw within without witness wolf woman wonder wonderful
wood wooden wool word work worker working workplace workshop world worried worry worse worst
worth worthwhile worthy would wound wrap wreck wrist write writer writing wrong yard yeah year
yellow yes yesterday yet yield you young your yours yourself youth zebra zero zone zoom
"""


def build_golden_zh_entries(
    xiaohe_table: XiaoheTable,
    lexicon: Sequence[tuple[str, tuple[str, ...], float]] = GOLDEN_ZH_LEXICON,
) -> tuple[list[TndatWordEntry], list[dict[str, object]], dict[str, int]]:
    """Build TNDAT1 word entries (with <unk>=0, <bos>=1, <eos>=2), lexicon metadata, and word->id."""
    converted = xiaohe_table.convert_lexicon_to_xiaohe(lexicon)
    total_count = sum(float(c) for _, _, c in lexicon)
    # Deterministic order: special tokens first, then lexicon order
    entries: list[TndatWordEntry] = [
        TndatWordEntry(0, "<unk>", "", 0, -10.0, SOURCE_CORE, FLOW_ALL),
        TndatWordEntry(1, "<bos>", "", 0, 0.0, SOURCE_CORE, FLOW_ALL),
        TndatWordEntry(2, "<eos>", "", 0, 0.0, SOURCE_CORE, FLOW_ALL),
    ]
    word_to_id: dict[str, int] = {"<unk>": 0, "<bos>": 1, "<eos>": 2}
    meta_records: list[dict[str, object]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for (word, _py, count), rec in zip(lexicon, converted):
        code = str(rec["code"])
        if (word, code) in seen_pairs:
            continue
        seen_pairs.add((word, code))
        wid = len(entries)
        blp = math.log((float(count) + 0.5) / (total_count + 0.5 * len(lexicon)))
        entries.append(
            TndatWordEntry(
                word_id=wid,
                text=word,
                code=code,
                syllable_count=int(rec["syllable_count"]),
                base_log_prob_ln=blp,
                source_flags=SOURCE_CORE,
                allowed_flows=FLOW_ALL,
            )
        )
        word_to_id.setdefault(word, wid)
        meta_records.append(
            {
                "word_id": wid,
                "word": word,
                "full_pinyin": rec["full_pinyin"],
                "syllables": rec["syllables"],
                "code": code,
                "syllable_count": int(rec["syllable_count"]),
                "corpus_count": float(count),
                "base_log_prob_ln": blp,
            }
        )
    return entries, meta_records, word_to_id


def build_curated_en_whitelist(target_min: int = 2000) -> list[TnenwEntry]:
    """Return a deduplicated, curated 2k-5k English whitelist for `TNENW1`."""
    entries_by_lower: dict[str, TnenwEntry] = {}
    for display, prior_ln, min_k in _EN_TECH_PRIORITY:
        low = display.lower()
        if not (2 <= len(low) <= 24 and low.isascii() and low.isalpha()):
            continue
        if low not in entries_by_lower or prior_ln > entries_by_lower[low].freq_prior_ln:
            entries_by_lower[low] = TnenwEntry(
                display=display,
                lower=low,
                freq_prior_ln=prior_ln,
                min_key_len=min_k,
            )

    raw_tokens = _EN_COMMON_WORDS_RAW.split()
    for rank, tok in enumerate(raw_tokens):
        low = tok.strip().lower()
        if not (2 <= len(low) <= 24 and low.isascii() and low.isalpha()):
            continue
        if low in entries_by_lower:
            continue
        # Smooth Zipf-like natural log prior descending from -4.0 to -8.5
        prior_ln = -4.0 - 4.5 * (rank / max(1, len(raw_tokens)))
        min_k = 2 if len(low) == 2 else 3
        entries_by_lower[low] = TnenwEntry(
            display=low,
            lower=low,
            freq_prior_ln=round(prior_ln, 6),
            min_key_len=min_k,
        )

    result = sorted(entries_by_lower.values(), key=lambda e: (-e.freq_prior_ln, e.lower))
    if len(result) < target_min:
        raise ValueError(
            f"Curated EN whitelist has {len(result)} unique words, expected >= {target_min}"
        )
    return result


def run_step1(
    out_dir: Path,
    xiaohe_table_path: Path = DEFAULT_XIAOHE_TABLE_PATH,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    table = XiaoheTable.load(xiaohe_table_path)
    _tndat_entries, meta_records, _word_to_id = build_golden_zh_entries(table)

    word_to_syls = {str(r["word"]): list(r["syllables"]) for r in meta_records}
    corpus_syl_seqs: list[list[str]] = []
    for sent in GOLDEN_CORPUS_SENTENCES:
        seq: list[str] = []
        for w in sent:
            if w in word_to_syls:
                seq.extend(word_to_syls[w])
        if seq:
            corpus_syl_seqs.append(seq)

    collision_matrix = build_collision_matrix(table, meta_records, corpus_syl_seqs)
    en_entries = build_curated_en_whitelist()

    (out_dir / "zh_lexicon_xiaohe.json").write_text(
        json.dumps(meta_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "collision_matrix.json").write_text(
        json.dumps(collision_matrix, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "en_whitelist_source.json").write_text(
        json.dumps(
            [
                {
                    "display": e.display,
                    "lower": e.lower,
                    "freq_prior_ln": e.freq_prior_ln,
                    "min_key_len": e.min_key_len,
                }
                for e in en_entries
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "xiaohe_syllable_count": len(table.canonical_codes),
        "xiaohe_table_sha256": table.sha256_hex,
        "zh_lexicon_count": len(meta_records),
        "en_whitelist_count": len(en_entries),
        "collision_matrix": collision_matrix,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="TypeNeo Step 1: Corpus, Xiaohe & collision matrix")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSON artifacts")
    parser.add_argument(
        "--xiaohe-table",
        type=Path,
        default=DEFAULT_XIAOHE_TABLE_PATH,
        help="Path to contracts/xiaohe_syllable_table.json",
    )
    args = parser.parse_args()
    summary = run_step1(args.out_dir, args.xiaohe_table)
    print(
        json.dumps(
            {
                "xiaohe_syllable_count": summary["xiaohe_syllable_count"],
                "zh_lexicon_count": summary["zh_lexicon_count"],
                "en_whitelist_count": summary["en_whitelist_count"],
                "delta_low_minus_std": summary["collision_matrix"]["delta_low_minus_std"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
