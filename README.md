# Data & Learning Dynamics

研究一个基础问题：**训练数据怎样改变模型的行为？**

## 四个问题

- **Q1：学过一道题，对原题和新题分别有什么帮助？**
- **Q2：帮助来自题目的含义，还是相似的写法？**
- **Q3：多个样本的作用，会相加、互补，还是重复？**
- **Q4：影响分数，能预测真实变化吗？**

这些作用可以同时存在。后门是一个可控的研究场景，高影响分数本身不代表样本有害。

## 从哪里开始？

- 看设计：[从三个经典问题到大规模验证](docs/EXPERIMENT_PROTOCOL.md)。先分析真假话、圆桌帽子和蓝眼睛岛民，再做小实验，最后用独立题集检验结论。
- 找旧数据和结果：[archive](archive/README.md)。复用前先检查实验条件。
- 看代码：`data_learning_dynamics/mechanisms/`。包含损失、权重干预、训练重放和数值参考。

当前处于设计与代码核对阶段。模型适配、题目生成和完整实验脚本尚未完成。核对后再上机器。

## 本地检查

这些检查使用合成输入和随机初始化的小模型，不下载预训练权重。

```bash
python -m pip install -e '.[test]'
python -m experiments.mechanisms.check_reference
python -m unittest discover -s tests -v
python scripts/check_archive.py
```

历史情感分类代码保留在 `experiments/sentiment/`；用法见其 [README](experiments/sentiment/README.md)。新输出写入 `outputs/`，不覆盖历史记录。

项目代码使用 [MIT 许可](LICENSE)。外部数据、模型和依赖见 [第三方说明](THIRD_PARTY_NOTICES.md)。
