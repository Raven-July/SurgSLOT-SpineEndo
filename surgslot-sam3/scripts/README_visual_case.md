# 视觉案例 → 机器初始标注 → 原有帧间传播

在仓库根目录使用 `surgslot-sam3` 环境运行。

```text
inputs/round_1/
├── manual/<参考视频>/   # 医生标注：图片 + 同名 LabelMe JSON
├── raw/<待标视频>/      # 仅图片
└── generated/<待标视频>/
    ├── 原始图片         # 全帧逐字节复制，保持文件名
    ├── 同名.json        # 仅有通过检查的机器锚点帧
    └── visual_case_report.json
```

```bash
conda activate surgslot-sam3
python surgslot-sam3/scripts/visual_case_annotate.py --dry-run
python surgslot-sam3/scripts/visual_case_annotate.py --gpu 1
```

`--round-root` 默认 `inputs/round_1`，其下使用 `manual/raw/generated`。
`--manual` 可指定人工根目录或单个视频；`--input` 可指定 raw 根目录或单个视频；
`--output-root` 可指定 generated 的父目录。原输入只读，已有 generated 视频目录拒绝覆盖。
失败保留 `FAILED.json` 与已写文件，继续处理本批其他视频，最后报错列出失败视频；
检查后可用 `--input` 单独选择失败视频及另一个 `--output-root` 重跑。

## 案例和初始 mask 的生成方式

1. 从人工 JSON 中收集所有有效类别，排除 `automatic=true` 的旧机器补充，
   沿用原传播脚本的伪小圈过滤规则。
2. 在 `outputs` 中自动寻找与人工来源匹配的传播结果。
   检查源 JSON 哈希，或未变更的医生区域与相同图片；不复用已改人工区域或已改图片的结果。
   可用 `--reference-output-root` 改搜索位置。若 `--manual` 是单视频，
   可用 `--reference-results` 明确指定包含逐帧 JSON 与 `run_report.json` 的主输出目录。
3. 优先选择该帧 `surgslot.temporal[label].used=true` 的最终 mask，
   只保留与同帧有效医生区域接触的连通区域。每类默认最多 3 例：
   先选较大区域，再优先跨视频、跨时间选择，减少相邻近似样本。
   某类没有 tracked 案例时回退有效人工 mask，报告 `manual_fallback_labels`；
   `--require-tracked` 则直接报错列出这些类别。
4. 从现有 SurgSLOT 图像骨干提取 L2 归一化的稠密特征。
   用参考 mask 内部特征与目标特征做余弦匹配，并与参考 mask 外部特征作对比。
   只有绝对相似度和前景优势同时足够时，才在目标图中形成提示区域。
   对这些区域独立产生正点和外接框，由 SAM 解码 mask；
   每次清空提示状态，只复用图像特征，不使用视频传播记忆。
   完整 SAM 连通区域须有足够比例的视觉匹配支持，不按粗特征网格逐像素裁边。
   不训练模型、不向目标帧复制坐标、不使用文本检测、不回灌预测为新案例。
5. 对同类多个案例逐像素严格多数投票。低视觉匹配分数的案例投空票，
   单案例类别采用更严格的置信门槛；再移除过小连通区域，拒绝占画面比例过高的结果。
   默认每 16 帧及末帧尝试全部类别；类别不出现或没有共识时不强行造 mask。
6. 所有图片复制到 generated，只有非空锚点输出 LabelMe JSON；
   不写空 JSON，未标类别不作为负样本。形状标记机器生成及待复核，
   原传播入口无需改变读取、细化、融合或传播算法即可使用。

| 参数 | 默认 | 含义 |
|---|---:|---|
| `--examples-per-class` | 3 | 每类案例数上限，tracked 案例优先 |
| `--anchor-stride` | 16 | 初始标注帧间隔，另外包含末帧 |
| `--gpu` | 0 | 当前 CUDA 可见设备编号 |
| `--image-size` | 672 | 模型输入分辨率，至少112且为14的倍数 |
| `--mask-threshold` | 0.6 | 单个案例的像素概率阈值 |
| `--presence-threshold` | 0.7 | 视觉匹配置信分数阈值（非校准概率） |
| `--single-case-presence` | 0.9 | 仅有一个案例时的额外置信下限 |
| `--similarity-threshold` | 0.55 | 参考前景与目标的余弦相似度门槛 |
| `--match-margin` | 0.02 | 前景匹配优于参考外部匹配的余弦差值门槛 |
| `--match-temperature` | 0.05 | 匹配分数 sigmoid 的温度 |
| `--max-match-regions` | 4 | 每个案例最多解码的目标提示连通区域数 |
| `--min-feature-support` | 0.35 | SAM 完整区域内所需的视觉支持比例 |
| `--max-area-fraction` | 0.85 | 融合后允许占画面的最大比例 |
| `--min-component-area` | 64 | 投票后连通区域的最小像素数 |
| `--min-area` | 8 | 导出 Polygon 的最小轮廓面积 |
| `--polygon-epsilon` | 1 | Polygon 简化容差，原图像素 |

每个 `visual_case_report.json` 保存案例图片和标注路径、来源哈希、tracked 标记、
每帧每类投票情况、匹配分数及其前景优势、已成功生成锚点的类别 `detected_labels`，
以及始终未生成锚点的 `unseeded_labels`。后者可能表示该视频没有该类，
也可能是迁移未成功；不能将它视为证明该类不存在。
所有案例共识为空时写报告并报错，避免把空目录当作有效传播输入。

## 交给原有传播入口

```bash
python surgslot-sam3/scripts/labelme_video_annotate.py \
  --input inputs/round_1/generated/邢静远Segment0001_t23p000s_fps10_n90 \
  --gpus 1 --name visual_case_v1 --fps 10
```

也可以顺序处理全部 generated 视频，GPU 编号按可用资源选择：

```bash
for sequence in inputs/round_1/generated/*/; do
  python surgslot-sam3/scripts/labelme_video_annotate.py \
    --input "$sequence" --gpus 1 --name visual_case_v1 --fps 10 || break
done
```

传播输出放在 `outputs/<视频名>/visual_case_v1{,_visual,_refined,_filtered}`。
`refined` 仅对比图；`filtered` 仅 tracked mask 的叠加图与 MP4，
每个连通区域绘制保证在 mask 内的中心点，不输出 JSON。
详见 [传播与输出说明](README_labelme_video.md)。

## 验证与限制

```bash
python -m unittest discover -s surgslot-sam3/test -p 'test_*annotate.py' -v
```

参考类别覆盖与目标识别率是两件事。视觉匹配会受组织外观、视角、
目标尺寸与遮挡影响；分数是启发式而非经过校准的医学类别概率。
投票、tracked 来源和区域支持检查可以减少不稳定结果，不能证明语义正确。
尤其只有一个人工案例的类别缺少多案例投票保护，需结合生成报告及传播可视化检查。
此入口不发现人工案例中从未出现的新类别。

`--method memory` 保留实验性的“参考图 → 目标图”两帧记忆迁移方式用于对照，
其 `presence` 来自 tracker 的目标存在分数。在当前数据的一次试跑中，
第一段视频没有通过共识的锚点，因此默认使用 `--method feature`。
历史诊断产物放在 `outputs/validation`，不作为 generated 传播输入。

## 本轮实际验证（2026-10-30）

- 25 个参考案例覆盖 9 类：8 类各 3 个 tracked 案例，`bubble` 使用 1 个人工回退案例。
- 5 段 raw 视频共 450 张图片已逐字节复制至 `inputs/round_1/generated`，
  每段 7 个锚点（第 1、17、33、49、65、81、90 帧），合计 35 个锚点。
  生成阶段合计 166.5 秒，不包含案例库构建与模型加载。
- `bubble` 本轮未通过置信与共识检查；部分视频的 `blood vessel`、`fat` 也没有初始锚点。
  每段实际结果以 `visual_case_report.json` 的 `unseeded_labels` 为准，不能据此判断类别不存在。
- 32 项无 GPU 单元/接口测试通过；真实三帧样本已完成局部细化、双向传播和新格式导出，
  两个 MP4 均完整解码为 3 帧，`filtered` 仅图像/视频，`refined` 仅对比图。
- 按函数 AST 对照仓库原版本，传播入口中已有定义仅 `export_results`、
  `export_refinements`、`parse_args`、`main` 有变化，传播、细化与时序融合算法未变。

只读复验脚本：`outputs/validation/verify_visual_case_round1.py`；
验证报告：`outputs/validation/visual_case_round1_verification.json`；
案例图：`outputs/validation/visual_case_reference_gallery.jpg`；
三帧结果：`outputs/validation/visual_case_e2e/Segment0005_t37p000s_fps10_n90/`。
这些是来源完整性、接口与导出验证，不是医学语义精度评估。
