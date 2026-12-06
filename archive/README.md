# 历史数据与实验结果

`legacy/` 保留重组前的 109 个文件，包括代码、结果表、实验设置和失败记录。内容未改动；[manifest.json](manifest.json) 记录逐文件 SHA-256。

## 有哪些数据？

- [数据统计](legacy/docs/data_statistics.csv)：42 次历史主实验的数据规模、种子和投毒数量。
- [检测结果](legacy/docs/aggregate_results/detection_by_seed.csv)。
- [阈值校准结果](legacy/docs/aggregate_results/calibration_by_seed.csv)。
- [删除后重训练结果](legacy/docs/aggregate_results/removal_by_seed.csv)。

四份 CSV 的唯一维护位置在这里。原 `docs/` 中的重复副本已核对一致后移除。

**当前仓库没有原始训练文本、逐样本输出、影响矩阵或 checkpoint。** 历史文档提到的私人备份也不在这里。已有汇总数据可以复用，但不能代替缺失的逐样本记录。

## 如何判断能否复用？

- [主实验设置](legacy/coling2027/README.md)和[主实验结果](legacy/coling2027/RESULTS.md)：先核对模型、数据、种子和训练条件。
- [删除对照实验](legacy/coling2027/removal_controls/RESULTS.md)：包含 NLL、置信度和随机删除等对照。
- [实现审计](legacy/coling2027/deep_audit/FINDINGS.md)：记录 GSM8K 的 padding、监督位置和删除预算问题。旧结果不能当作修复后的结果。
- [复现与失败记录](legacy/rebuttal/FINDINGS.md)：保留不支持原有结论的证据。
- [原始数据说明](legacy/docs/DATA.md)：记录数据来源、固定版本和缺失项。

## 怎样避免重复工作？

- 先查对应结果和配置；条件一致且记录足够，就复用。
- 需要原始输出或 checkpoint 时，先找回旧文件，再决定是否重跑。
- 新实验保存完整配置、样本 ID、逐题结果和 checkpoint。
- 归档只读。修正代码或重跑时使用新文件、新输出目录。

校验现有文件是否完整：

```bash
python scripts/check_archive.py
```

历史命令中的相对路径以 `archive/legacy/` 为根目录。旧脚本可能依赖缺失的数据、GPU 或旧环境。旧文档内指向缺失私人文件的链接保留原样。
