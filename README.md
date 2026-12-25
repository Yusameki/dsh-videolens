<div align="center">

# 🎬 dsh-videolens

**让只会读字的 AI，真正“看”得懂一条视频。**

`yt-dlp` + `ffmpeg` + `faster-whisper` 串成一条流水线，
产出一份**给模型读**的上下文包 —— 而不是给人看的字幕稿。

![python](https://img.shields.io/badge/python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![ffmpeg](https://img.shields.io/badge/needs-ffmpeg-007808?style=flat-square&logo=ffmpeg&logoColor=white)
![whisper](https://img.shields.io/badge/ASR-faster--whisper-8A2BE2?style=flat-square)
![license](https://img.shields.io/badge/license-MIT-blue?style=flat-square)

</div>

---

## 这玩意儿解决什么

你把一条视频甩给 AI，它多半只能回你一句“我没法看视频”。

要么你自己看完再复述一遍，要么截几张图 —— 前者浪费你的时间，后者只能看到封面和标题。

`dsh-videolens` 走另一条路：把视频**拆成模型能读的东西**。

> ⚠️ **它不是转录工具。**
> 目标是让模型理解内容，所以口播、弹幕、画面三路证据一起打包，
> 最后只留一份 `context.md`。你不需要读它，模型需要。

```
  URL
   │
   ├─ yt-dlp ──► 元信息（标题/作者/简介/播放量）
   │           ├─ 音频 ──► ffmpeg ──► 16 kHz mono PCM ──► faster-whisper ──► 带时间轴的口播
   │           ├─ 视频 ──► ffmpeg ──► 抽帧拼图（一眼看完整条片的画面变化）
   │           └─ 弹幕 ──► XML 解析 ──► 观众在说什么（往往比正文更真）
   │
   └─► context.md   ← 模型读这一份就够了
```

## 为什么弹幕也要抓

口播告诉你 UP 想说什么，弹幕告诉你观众听成了什么。

很多时候后者信息量更大：哪句被集体吐槽、哪个梗被反复刷、哪里其实没人看懂 —— 这些在正文里是看不见的。

## 快速开始

```bash
# 核心依赖（不装跑不起来）
pip install faster-whisper numpy
# 还要有 ffmpeg、yt-dlp 在 PATH 里

# 可选依赖（不装也能跑，功能降级，代码里会自动跳过）
pip install rapidocr-onnxruntime opencc-python-reimplemented
#   rapidocr  → 画面文字 OCR，不装则 context.md 里没有「画面文字」一节
#   opencc    → 中文转录简繁统一（仅 zh 语种启用，不影响日/英等外语），不装则保留原样（PyPI 包名 opencc-python-reimplemented）

# 跑
python videolens.py "https://www.bilibili.com/video/BVxxxxxxxxx/"

# 指定输出目录 / 语言 / 模型
python videolens.py "https://youtu.be/xxxxxxxx" -o ./out/ep01 --lang auto --model small

# 只要音频，不要画面（省流量）
python videolens.py "URL" --no-video
```

跑完你会得到：

```
out/<id>/
├── context.md          ← 模型读这个（元信息 + 速览 + 术语对照 + 口播 + 画面文字 + 弹幕 + 画面说明）
├── transcript.json     ← 结构化分段（含 confidence / low_confidence），方便二次处理
├── transcript.md       ← 带时间轴的人读版
├── danmaku.txt         ← 弹幕，按时间排序
├── frames.md           ← 抽帧格子与时间戳索引
├── grid.png            ← 整条片子的抽帧总览图（每格左下角带 mm:ss 时间戳）
├── ocr_raw.json        ← 常规模式全量原始 OCR（含坐标/置信度/时间戳，供离线重建与评测）
├── cache_meta.json     ← 分阶段缓存与参数指纹
└── meta.json           ← yt-dlp 原始元数据
```

## 参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `-o, --out` | `./out/<id>` | 输出目录 |
| `--lang` | `auto` | 转录语言（默认自动检测；可手动指定 `zh`/`en`/`ja` 等） |
| `--model` | `medium` | faster-whisper 模型名（`tiny`/`base`/`small`/`medium`/`large-v3`） |
| `--model-dir` | 自动查找 | 指向本地已下载的 snapshot，避免联网下载 |
| `--frames` | `30` | 总览图目标帧数，`0` 表示不抽帧 |
| `--max-gap` | `15` | 抽帧最大时间间隔（秒）；长视频自动增加帧数，>120 格拆为多张 `grid_N.png`（`0` 表示不限） |
| `--no-video` | 关 | 不下载视频（只要音频和转录） |
| `--no-danmaku` | 关 | 不抓弹幕 |
| `--no-ocr` | 关 | 跳过抽帧画面的文字 OCR |
| `--lyrics` | 关 | 歌词模式：2fps 密抽帧 + 帧间差分筛 + OCR，产出 `lyrics.txt` / `lyrics_sheet_N.png` / `lyrics_index.md` |
| `--lyrics-diff` | `0.015` | 差分阈值（0~1）。0 = 不筛、每帧都 OCR |
| `--sheet-engine` | `pil` | 拼图引擎。`pil` 能烧真实时间戳，`ffmpeg` 更快但只能按帧序号打码 |
| `--frame-strategy` | `uniform` | 抽帧策略：`uniform`（均匀抽帧）或 `hybrid`（场景切换 + `--max-gap` 均匀补齐，自动切 PIL 拼图） |
| `--scene-threshold` | `0.35` | `--frame-strategy hybrid` 的 ffmpeg 场景切换阈值 |
| `--min-scene-gap` | `2.0` | `hybrid` 模式下相邻场景切换帧的最小间隔（秒），防止快剪爆格 |
| `--no-initial-prompt` | 关 | 关闭根据标题/简介自动构造的 Whisper `initial_prompt` 与 `hotwords` |
| `--initial-prompt` | 无 | 手动覆写 Whisper `initial_prompt` 文本 |
| `--force` | 关 | 忽略 `cache_meta.json` 与已有缓存产物，强制全链路重跑 |
| `--rebuild` | 关 | 离线重建模式：直接读取已有目录中的 `meta.json`/`transcript.json`/`danmaku*.xml`/`ocr_raw.json`，不联网、不跑 Whisper/OCR，仅重跑后处理并重写 `context.md` |

## v4 新增能力（压缩、缓存、速览与混合抽帧）

- **分阶段缓存与离线重建**：默认按 `cache_meta.json` 复用已有音视频、转录与 `ocr_raw.json`（`--lyrics` 落盘 `ocr_raw_lyrics.json`），二次重跑秒级完成；调完后处理规则可用 `python videolens.py out/<id> --rebuild` 无损重建 `context.md`。
- **常规模式 `画面文字` 压缩**：按行聚簇拼接 + 自适应跨帧合并（输出 `[mm:ss-mm:ss]` 时间跨度）+ 常驻 UI 折叠 + 底边短时口播重合硬字幕折叠（保护具体数值与专名）+ 同行多列 `|` 紧凑排版，末尾附按置信度升序排列的 `### 待核对 / low-confidence OCR` 清单。
- **专名增强与纯规则速览**：自动从标题/简介提取短 `initial_prompt` 与 `hotwords` 提升 Whisper 专名命中率；在 `context.md` 头部追加纯规则 `## 速览 / overview`（≤35 行，优先使用章节目录）与非破坏性 `## 术语对照 / glossary`（绝不篡改 `transcript.json` 原文）。
- **混合抽帧（`--frame-strategy hybrid`）**：先用 ffmpeg `select='gt(scene,...)'` 捕获真实 `pts_time` 场景切换帧，再按 `--min-scene-gap` 防爆格并沿 `--max-gap` 均匀补齐静态长段，强制走 PIL 拼图保证时间戳对齐。
- **离线质量评测**：仓库提供 `tools/eval_context.py`，支持单样本诊断、前后基线对比（含 `--must-keep` 核对清单，仅在 `## 画面文字` 节内检查保留率）以及批量目录扫描。

## `--lyrics` 模式

`--lyrics` 以 2fps 密抽帧，先做 64×36 灰度帧间差分筛选再送 OCR，产出 `lyrics.txt`、`lyrics_sheet_N.png` 与 `lyrics_index.md`。

实测《故障极其猫~~~》（5:53，共 706 帧，标准稿 126 句）在不同阈值下的表现：

| 阈值 | OCR 帧数（706 帧中） | 耗时（全片 5:53） | 内容级召回 |
| --- | --- | --- | --- |
| 0.03 | 495（70%） | 3.1 分钟 | 110/126 |
| 0.02 | 580（82%） | — | 117/126 |
| **0.015（默认）** | **625（89%）** | **约 3.9 分钟** | **121/126** |
| 0.01 | 660（93%） | — | 124/126 |
| 0 | 706（100%） | 约 4.4 分钟 | 124/126 |

阈值选择建议：

- 默认 `0.015` 是**求稳**档，不是最快档。
- 想要快：`--lyrics-diff 0.03`，代价是全片少 11 句。
- **静图背景 / 慢节奏 MV 建议 `--lyrics-diff 0`**——这类视频画面变化小，差分筛选会误判「没变」，直接不筛最保险。
- `0.01` 已接近不筛的极限，再往下是拿 OCR 耗时换那 3 句。
- **注意**：即使 `--lyrics-diff 0` 也不是 100% 正确。实测不筛帧时内容级召回 `124/126`，剩下 2 句是 OCR 认字本身的问题（`故障极其猫` 认成 `故障极真猫`、`那是一场璀璨宿命` 字序排成 `璀璨宿命那是一场`）。

## 踩过的坑（都已内置规避）

| 症状 | 原因 | 本仓库怎么处理 |
| --- | --- | --- |
| `Could not create temporary directory` | 沙箱/受限环境拒绝写系统临时目录 | 启动时把 `TMPDIR`/`TEMP`/`TMP` 重定向到输出目录下的 `.tmp/` |
| `TypeError: open() got an unexpected keyword argument 'metadata_errors'` | 新版 faster-whisper 的 `av.open(...)` 与旧版 PyAV 不兼容 | **完全绕开 PyAV**：ffmpeg 解成 raw PCM，用 numpy 读进来直接喂 `transcribe(samples)` |
| `Library cublas64_12.dll is not found` | 缺 CUDA 运行库（`nvidia-cublas-cu12` / `nvidia-cudnn-cu12`），或本机没有 NVIDIA GPU | 默认 `--device auto`：先试 CUDA `float16`，异常自动回落 CPU `int8`（实测同一段 60 秒音频：GPU 6.8s / CPU 36.9s）；要强制 GPU 用 `--device cuda`，失败直接报错不静默降级 |
| 模型加载时 `ConnectTimeout` | 没网还要从 HuggingFace 下载 | 自动在本地 HF 缓存里找 `models--Systran--faster-whisper-<size>` snapshot |
| 弹幕抓回来是解析不开的压缩体 | 直接 curl `comment.bilibili.com` 拿到的是 gzip 包装 | 走 yt-dlp 的 `--write-subs --sub-langs danmaku --sub-format xml` |
| 写出来的中文文件读不了 | Windows 下手动 `open()` 默认 GBK | 所有输出显式 `encoding="utf-8"` |
| `ffmpeg drawtext` 报 `No option name near` | Windows 字体路径 `C:/` 和时间格式里的冒号未转义，以及 `%{pts\:hms}` 过长 | 字体路径写成 `C\:/...`，文本冒号写成 `\\:`，并用 `%{eif\:trunc(t/60)\:d\:2}\:%{eif\:mod(trunc(t)\,60)\:d\:2}` 格式化为 `mm:ss` |

## 已知限制

- 转录质量取决于音源；BGM 大声、多人抢话的片段会掉字（已通过词级置信度标 `⚠️` 提示）。
- ~~日语腔的中文配音会出简繁混杂的转录~~（已解决：仅在检测到 `zh` 语种时接入 `opencc` 做 `t2s` 简繁统一，不误伤日/英等其他语种）。
- 弹幕只有 B 站有；其他站点为空是正常的。
- OCR 认不出的花字就没了；颜文字、纯装饰符号会被当噪音过滤掉（按符号占比判，`GPT`、`[Intro]` 这类正常短词不受影响）。
- `context.md` 是给模型读的，长视频（>1 小时）建议配合分段或摘要流程使用，别整份塞进上下文。
- `--lyrics` 的输出**不保证逐字正确**。OCR 会认错字、会把同一帧里上下两行黏成一句、会把中英混排的标题拼在一起（实测：`那是一场璀璨宿命` → `璀璨宿命那是一场`，字全对但顺序反了）。这份输出是给下游 LLM 或人眼整理的**草稿**，不是可直接发布的字幕。
- 验收别只看「某个时间点附近有没有输出」，那会放过字序颠倒和中英混拼。要看**内容级召回**：同一时间窗口内文本相似度够不够。仓库里带了 `tools/eval_lyrics.py` 干这个。

<div align="center">

---

<i>做这个的原因很简单：不想再让人替 AI 看视频。</i> ✨

</div>
