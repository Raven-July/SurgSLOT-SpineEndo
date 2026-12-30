# 视频辅助标注入口已迁移

当前 YOLO + 医生标注 + SAM3 流程位于 `surgslot-sam3/video_annotate/`。

请阅读 [`../video_annotate/README.md`](../video_annotate/README.md)，或在激活
`surgslot-sam3` Conda 环境后直接运行：

```bash
bash surgslot-sam3/run_video_annotate_2gpu.sh \
  --images inputs/manual/example_case \
  --manual inputs/manual/example_case
```

`labelme_video_annotate.py` 仅作为旧调用方式的兼容入口，不再承载业务实现。
