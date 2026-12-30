# SurgSLOT-SpineEndo 开发约定

## 作用范围

本文件适用于整个仓库。当前视频辅助标注工作以 `surgslot-sam3` 为主；除非任务明确要求，不要修改 `surgslot-sam2`、SAM3 核心模型或训练代码。

## 当前视频标注结构

- 视频标注实现位于 `surgslot-sam3/video_annotate/` 包；`scripts/labelme_video_annotate.py` 仅为旧调用的兼容入口。不要把新业务逻辑放回 `scripts/`。
- 推荐模块边界：配置与 CLI、序列/LabelMe I/O、YOLO 适配器、标签映射、证据融合、SAM3 细化与传播、mask/多边形几何、可视化与报告。
- 业务模块之间传递明确的数据对象，不要继续传递不断动态添加字段的 `argparse.Namespace`。模型相关依赖采用延迟导入，确保 CPU 单元测试无需加载 checkpoint 或 CUDA。
- 更新文档和测试中的旧脚本路径；业务代码不得反向 import `scripts/`。

## 运行环境

- 统一使用现有 Conda 环境：先执行 `conda activate surgslot-sam3`，再运行 YOLO、SAM3、测试和验证命令。
- 不要修改或依赖系统 Python，也不要在业务代码中硬编码 Conda 解释器的绝对路径。新增依赖前先检查该环境是否已经提供；私有 YOLO 与 SAM3 应在同一环境内运行。

## 输入、模型和标签

- 图像序列是必需输入；医生 LabelMe 标注是可选输入。兼容当前图片与同名 JSON 共目录的数据，同时允许图片目录和医生 JSON 目录分离。
- 输入图像、医生 JSON、checkpoint 和私有 YOLO 模型目录一律只读。运行前后不得改写、移动或删除源文件；重要来源继续记录 SHA-256。
- YOLO 模型不进入仓库，也不假定固定绝对路径。启动参数传入模型包目录，再按其公开接口加载 `weights/loader.pyc` 和 variant；错误信息中不得泄露或复制模型内容。
- 已确认模型实际类名为 `Instrument, Bone, LF, SoftTissue, Vessel, Dura, Fat, BF, Care`；本项目医生类名为 `blood vessel, bone, bubble, disc, dura, fat, lig flavum, retractor, soft tissue`。
- 医生标签体系是唯一最终标签空间。固定映射为 `Bone -> bone`、`LF -> lig flavum`、`SoftTissue -> soft tissue`、`Vessel -> blood vessel`、`Dura -> dura`、`Fat -> fat`；`Instrument` 默认映射为 `retractor`，但必须允许启动参数按视频改为另一个医生标签或 `ignore`。`BF`、`Care` 永远不进入 SAM3 和最终标签，仅在原始 YOLO 审计记录中标记为 ignored。`disc`、`bubble` 没有 YOLO 来源。
- YOLO JSON 必须保留原始类别、类别 ID、实例置信度、mask 几何和映射结果；阈值过滤前后的数量写入报告。不要只保存渲染图。

## 融合与传播语义

- 有医生标注时，医生提供的类别和正区域是最高优先级证据；缺少某类标注不表示该类为负类或背景。YOLO 用于补充空帧、缺失类别和传播锚点，不得无记录地覆盖医生区域。
- 无医生标注时，使用经过标签映射和置信度过滤的 YOLO 实例作为 SAM3 细化/传播种子；若所有预测均被过滤，应给出可诊断的失败或空结果，而不是伪造锚点。
- YOLO 置信度必须进入种子选择、候选融合或冲突处理，不能仅用一个全局阈值后丢弃。传播距离、双向一致性、SAM presence、YOLO confidence 和来源优先级分别保留，便于复核。
- 同一帧同一类别可有多个实例；在传播前可以按类别合并 mask，但原始实例及 provenance 必须保留。人工正区域的可信内部不得被自动结果擦除。
- 保持现有保守策略：细化失败回退、正区域保护、双向相邻锚点、空预测参与融合、孔洞可往返、原始人工重叠不算新增冲突、大范围语义冲突进入人工复核而非强制互斥。

## 输出契约

单次运行的目录固定为：

```text
outputs/<case>/version_<N>/
├── yolo/
│   ├── visual/
│   └── json/
└── sam3/
    ├── visual/
    ├── refined/
    └── json/
```

- `yolo/visual` 保存逐帧可视化和可选预览视频；`yolo/json` 保存逐帧结构化预测及运行报告。
- `sam3/visual` 保存最终融合结果可视化；`sam3/refined` 保存医生/YOLO 锚点的细化候选及对照；`sam3/json` 保存最终 LabelMe JSON、复核信息和运行报告。
- 不复制原图。LabelMe `imagePath` 应可靠指向输入图像（优先使用从 JSON 所在目录可解析的相对路径），并保持 `imageData: null`。
- 默认绝不覆盖已有 `version_<N>` 或其中的文件。JSON 使用临时文件加原子替换；失败时保留 `FAILED.json` 和必要工作目录以便诊断。
- 每个自动 shape 标注来源（manual/yolo/sam3）、置信度/融合分数、源帧和是否需要复核。报告中记录模型路径、variant、阈值、标签映射、输入哈希、运行参数和统计信息，但不嵌入权重。

## 测试与验证

- 当前无 GPU 契约测试入口：

  ```bash
  python -m unittest discover -s surgslot-sam3/test -p 'test_*video*annotate*.py' -v
  ```

- 保持原有 21 项 SAM3 契约和新增的 YOLO 结果解析、标签映射、置信度融合、可选医生目录、目录布局、相对 `imagePath`、不复制原图和不可覆盖测试。
- YOLO/SAM3 适配器使用 fake model/result 测试；常规测试不得依赖私有模型、GPU 或网络。真实模型 smoke test 单独标记并由用户显式运行。
- 改动后至少运行相关单测和 `python -m compileall`（限定到新包及测试）。涉及真实推理时，先做少量帧 smoke test，再运行 90 帧全量任务。

## 仓库卫生

- `inputs/` 是本地临床数据，`outputs/` 是生成物，二者不得提交。不要在日志、测试 fixture 或文档中新增可识别患者内容。
- 保留用户已有改动，不清理或覆盖未跟踪数据。不要提交 checkpoint、YOLO 权重、临时概率 `.npz`、可视化图片或视频。
- 代码格式遵循现有 Black 风格（88 列）；优先添加小而有职责的模块和纯函数，避免形成新的单文件流程脚本。
