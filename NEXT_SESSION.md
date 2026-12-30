# SurgSLOT-SpineEndo 视频辅助标注接力 · V8 → V9

## V9 完成情况

本文件下文保留 V8 → V9 的原计划和基线。V9 已完成 97 项契约测试、四次片段验证和八次 90 帧运行。继续开发前，请先读 [V9 评估报告](outputs/v9_review_7n7j0v5b/assessment/README.md) 和包内 README。主对照为 `v9`、`sparse9`、`final`，`auto9` 是无医生首轮。原始目录按评估目录内的 `all_runs.json` 解析。保持历史产物只读。

固定 18 帧仍建议保留。无医生和固定稀疏的 72 帧留出平均 IoU 均有下降。下轮优先查同输入多次细化为何出现横向缺口，见 [dura 对照](outputs/v9_review_7n7j0v5b/assessment/dura_review.jpg) 和 [器械重放](outputs/v9_review_7n7j0v5b/assessment/replay.json)。第 75 帧上下两处需分开复核。追加标注和等预算换帧的收益尚未得到证实。

请用中文接续当前仓库的开发。先读根目录 `AGENTS.md`、`surgslot-sam3/video_annotate/README.md`、实际代码和下列本地报告。向我简述核验结果、推断和实施方案，然后继续完成开发、测试、真实推理和评估。沿用现有架构。以当前工作区为准，很多实现和测试仍未被 Git 跟踪，保留全部已有修改。

## 下一轮目标

长期目标是让逐帧医生粗标、稀疏医生标注、完全无医生标注共用可靠的辅助标注流程。V8 已明显减少开头跳变。建议 V9 优先查明无医生组的组织类别为什么大量缺失，改善有证据支持的恢复，同时减少稀疏模式需要人工补标的工作量。下列实现思路可以根据实测调整，阈值和医学语义尚未得到独立确认。

### 1. 先定位缺失发生在哪一步

- 先用已有输出建立可重复的 V8 基线，按类别和轨迹区段统计原始 YOLO 实例、映射与阈值、轨迹准入、同区域竞争、SAM3 细化、双向传播、冲突拦截和最终 LabelMe 的保留情况。区分没有检测、检测类别错误、证据不足而留空、细化失败、融合阶段丢弃。不要把所有缺失归因于置信度阈值。
- 优先查 `bone`、`lig flavum`、`fat`、`soft tissue` 和 `blood vessel`。重点回看第 71–77 帧的 `fat` 与 `lig flavum` 竞争。当前无医生结果暂留未知，稀疏组有医生传播支持。判断能否用竞争区间前后的稳定语义、实例身份、几何和外观、独立双向传播恢复局部结果。防止同一错误种子参与自证，支持不足时仍保留未知并给出复核原因。
- 如果私有模型原始检测已缺失或持续错类，明确区分模型限制和融合限制。不要按病例名、帧号、坐标或固定多边形索引做业务特例。不要仅为提高覆盖率而填满未知区域。

### 2. 改善稀疏标注和复核效率

- 根据持续语义冲突、缺失区间、单侧支持、强反光、错类风险和短暂目标，输出可追溯的优先复核列表。尽量合并重复报警，建议少量有代表性的医生补标帧，给出帧号、区域、候选类别、原因及预期影响范围。
- 先保留原始 18 帧固定间隔基线。若试验主动选帧，选帧过程只能看当时可用的输入和推理证据。锁定清单后才能读取新增医生 JSON，重新计算共同留出集。将等预算对照和额外加标的收益分开报告。不要让保留作评估的医生标注、逐帧组预测或事后发现的争议坐标泄漏给无医生组。
- `disc`、`bubble` 无 YOLO 来源。固定稀疏组没采到唯一的 `bubble` 医生帧。不要强行生成这两类或声称能从现有检测可靠发现它们。

### 3. 保持已解决问题，复查仍有争议的局部区域

帧号从 1 开始，代码中的 `frame_index` 和 `shape_index` 从 0 开始。下列位置只用于回归与复核。

| 帧号 | 已有结果和要检查的风险 |
| --- | --- |
| 1–4 | 第 1、4 帧拦截来自第 11 帧的远距离单向 soft tissue。第 2 帧上方补入 14,071 像素 fat。第 3 帧两块 bone 分别改为上方 lig flavum 34,094 像素和左下 fat 9,527 像素。上方两处缺少强同类检测，仍需医生确认。第 3→4 帧器械交界可能存在真实运动和遮挡。 |
| 9、23、75 | 第 9 帧 fat 仅生成候选。第 23 帧因其他医生区域重叠保留原语义。第 75 帧自动补入 4,559 像素 fat，存在低置信度异类竞争，优先复核。 |
| 20、22 | 第 20 帧全标注组相对同次回退补入 23,594 个器械像素。无医生和稀疏组已抑制高光过扩。第 22 帧全标注、稀疏组器械均连通，无医生组仍有 65 像素孤岛。保留真实孔洞和遮挡，不要只靠面积删除小区域。 |
| 29、50、54 | 第 29 帧下方误标器械已撤销。第 50 帧争议区恢复为 retractor，另外两处 soft tissue 保留。第 54 帧疑似 dura 多标仅复核，尚未获确认。 |

## 在本机找到准确基线

根目录为 `/home/share/yzy/SpineEndo-WM/SurgSLOT-SpineEndo`。先激活已有环境。在仓库根目录执行下列只读定位命令，不依赖上一轮临时脚本。

```bash
conda activate surgslot-sam3
python - <<'PY'
from pathlib import Path
import json

assessment, = Path("outputs").glob("*/assessment_version_8_qfp8a624")
versions = json.loads((assessment / "versions.json").read_text())
for tag in ("v8", "sparse8", "auto8"):
    run = (assessment / versions[tag]).resolve()
    report = json.loads((run / "run_report.json").read_text())
    assert report["status"] == "complete" and report["frames"] == 90
    print(tag, run.name, report["manual_json_count"], report["parameters"]["correction_mode"])
PY
```

- 从该评估目录的 `README.md`、`versions.json`、`summary.json`、`comparison.json`、`switches.csv` 和 `changes.csv` 开始。实际查看 `opening_comparison.jpg`、`opening_detail.jpg`、`opening_review.mp4`、`additional_review.jpg`、`glare_and_ambiguity.jpg`、`instrument_regression.jpg`。再读同病例目录下的 `assessment_version_5_3GXVGdKT/README.md` 和 `heldout.py`。
- `v8` 是含 90 份医生 JSON 的 `version_8`。之前的 `version_6` 因日志管道中断保留失败记录，`version_7` 是未加入同类实例缺标检查的中间结果。`auto8`、`sparse8` 是评估别名，指向本轮先完成的两个独立 `version_1` 实验。其后新增的同类实例缺标检查依赖连续医生区域，在这两组无触发条件。按 `versions.json` 解析相对路径。
- 查看各组 `run_report.json`、`source_sha256.json`、`yolo/json/track_report.json` 和逐帧原始预测。`sam3/json/` 下查看 `credibility_report.json`、`continuity_report.json`、`isolated_seeds.json`、`monitor_report.json`、`spatial_report.json`、`review.json` 及最终 JSON。备选方案与同次回退位于 `sam3/refined/`。历史评估脚本有固定写入目录且相互引用，先阅读再复用纯函数，所有新评估写入新目录。

## 已核对的量化基线

V5 → V8 全标注组开头四帧光流对齐换类比例从 4.83% 降至 0.81%，出现或消失比例从 14.23% 降至 13.48%，平均覆盖率从 33.97% 升至 34.07%。换类比例只在两帧均有且仅有一个类别的有效像素上计算。沿用历史 960 × 540 栅格和前后向光流一致性校验，同时报告覆盖率、空白及交叠。

| 当前组别 | 与 V5 共同可比帧对 | 光流 IoU | 全图覆盖率 | 多类交叠率 |
| --- | ---: | ---: | ---: | ---: |
| 逐帧 | 545 | 0.8180 | 36.47% | 0.21% |
| 18 帧稀疏 | 542 | 0.8808 | 37.35% | 0.57% |
| 无医生 | 199 | 0.8886 | 22.33% | 0.13% |

三组可比较子集不同，不能根据这些 IoU 对三组排序。无医生组在 545 个固定参考帧对中只匹配 201 对，V5 为 206 对。无医生组开头换类率从 0.25% 上升到 0.31%。

交接时按 V5 的 `heldout.py` 口径从现有结果只读复算了下表。稀疏输入为第 1、6、11、…、86 帧，余下 72 帧仅用于评估。只比较有医生正区域的类别和帧，缺失记零。有输出代表该帧出现同类掩膜，位置未必正确。数值代表与医生粗标的一致性，不能作为临床准确率。

| 类别 | 无医生有输出帧 / 医生正帧 | 无医生平均 IoU | 稀疏平均 IoU |
| --- | ---: | ---: | ---: |
| retractor | 71 / 71 | 0.925 | 0.930 |
| dura | 60 / 72 | 0.703 | 0.845 |
| bone | 4 / 72 | 0.027 | 0.649 |
| lig flavum | 15 / 72 | 0.028 | 0.628 |
| fat | 19 / 67 | 0.019 | 0.517 |
| soft tissue | 4 / 24 | 0.049 | 0.291 |
| blood vessel | 3 / 29 | 0.000 | 0.577 |
| disc | 0 / 47 | 0.000 | 0.727 |
| bubble | 0 / 1 | 0.000 | 0.000 |

## 实现边界与运行方式

- 核心包为 `surgslot-sam3/video_annotate/`。先查 `evidence.py`、`tracking.py`、`semantics.py`、`lifecycle.py`、`prompts.py` 和 `track_fusion.py`。结合 `credibility.py`、`isolation.py`、`correction.py`、`continuity.py`、`instance_gap.py`、`monitor.py`、`restart.py`、`spatial.py`、`sam3_stage.py`、`sam3_engine.py` 理解现有隔离、复核和传播。旧脚本仅作兼容入口。不改 SAM2、SAM3 核心模型或训练代码。
- 从全标注 `run_report.json` 读取实际图像、医生目录、模型包、checkpoint 和参数。当前使用私有 `spineendo-yolov11-seg-1.0.0`、variant `l`、`surgslot-sam3_iSurg.pt`、图像尺寸 672、10 FPS，三个 YOLO 阈值依次为 0.25、0.50、0.70。不要因 IDE 中打开 PELD 项目而自动更换模型。若用户要求比较新模型，另做同条件独立对照，先核对接口和真实类别。
- 保持医生最终标签空间、可配置的 `--instrument-label retractor` 或其他医生标签或 `ignore`，BF、Care 仅留原始审计。医生缺标不作为负证据，保护可信内部和合法层叠。默认 `--correction-mode conservative`，本轮对比实验显式使用 `--correction-mode auto`。自动更改均留来源、分数、独立锚点、理由、原区域、复核标志和回退，不能把未经确认的更改反灌传播。
- 使用现有 Conda 环境，从 `surgslot-sam3/` 运行 `python -m video_annotate`。稀疏组从原始医生 JSON 按序重建独立只读链接目录，无医生组完全省略 `--manual`。先检查可用显存，长任务保持日志输出端可用。模型、输入及历史输出只读，不在日志、文档或测试里增加患者身份信息。

## 交付和验证

上次 82 项 CPU 契约测试及编译均通过。新增针对本次改动的回归测试，在仓库根目录执行。

```bash
conda activate surgslot-sam3
python -m unittest discover -s surgslot-sam3/test -p 'test_*video*annotate*.py' -v
python -m compileall -q surgslot-sam3/video_annotate surgslot-sam3/test/test_*video*annotate*.py
```

涉及真实推理时先做相关片段的小样本验证，再按相同参数进行三组 90 帧对照。全标注组优先使用 `version_9`，已存在就选择下一个空版本。稀疏组、无医生组和新评估各用独立的新目录，不覆盖既有产物。验证来源 SHA-256、相对 imagePath、空 imageData、不复制原图、来源信息和回退几何。

最终用中文交付代码改动、测试结果、各组真实运行目录、V8 与新版逐类留出结果和缺失原因统计、开头四帧与重点风险对照图、复核优先列表及仍未解决的问题。说明收益来自可靠补全还是暂留未知，列出退化、未经确认的自动改动和任何未实际执行的实验。
