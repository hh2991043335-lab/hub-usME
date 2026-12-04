# 第八周作业 · 中文问句匹配

课程示例以 AFQMC 训练为主。本次换用课程附带的 **LCQMC** 中文问句匹配数据，训练 Bi-Encoder 和 Cross-Encoder。两者从同一份中文 BERT 权重初始化。在清理后的 LCQMC 测试集上，正例 F1 分别为 **0.7896** 和 **0.8616**；沿用 LCQMC 验证阈值评估 AFQMC 后，分别为 **0.4291** 和 **0.2430**。 [LCQMC 论文](https://aclanthology.org/C18-1166/) · [中文 BERT 模型卡](https://huggingface.co/google-bert/bert-base-chinese)

## 数据划分

使用课程的 LCQMC 3 万条训练采样、带标签的验证和测试文件。AFQMC 只读取带标签的验证文件用于跨域评估。键按 Unicode NFKC、大小写折叠、去除空白及句序无关处理。组内同标重复保留首条，标签冲突整组删除，后续划分剔除此前出现过的键。送入模型的文本保留原样。行号及数据文件 SHA-256 可与课程源文件对账。

| 划分 | 原始记录 | 同标重复剔除 | 异标组剔除 | 跨集合剔除 | 保留 | 正例比例 |
|---|---:|---:|---:|---:|---:|---:|
| LCQMC 训练 | 30,000 | 26 | 10 | 0 | 29,964 | 58.39% |
| LCQMC 验证 | 8,802 | 6 | 0 | 45 | 8,751 | 49.78% |
| LCQMC 测试 | 12,500 | 0 | 2 | 24 | 12,474 | 49.97% |
| AFQMC 跨域 | 4,316 | 0 | 0 | 0 | 4,316 | 31.00% |

模型选择、分类阈值和 TF-IDF 校准均在 LCQMC 验证集完成。训练运行至第 3 轮，以各轮在验证集上能达到的最高正例 F1 选检查点。同分阈值取较高值。LCQMC 测试和 AFQMC 评估沿用已选阈值。单句重复可能仍存在，去重单位是一对问句。

## 两种训练方式

- **Bi-Encoder** 对两个问句分别编码，共享前 8 层 BERT。取排除 PAD、CLS 和 SEP 的平均池化向量，再做 L2 归一化。点积等于余弦相似度。CosineEmbeddingLoss 拉近正例，对余弦高于 margin 0.3 的负例施加惩罚。单句最长 64 token，文档向量可离线计算。
- **Cross-Encoder** 把两个问句拼为 `[CLS] A [SEP] B [SEP]`，取 CLS 向量接二分类头。训练用二元交叉熵。训练时随机交换句序，评估时将 A/B 与 B/A 的 logits 平均后取 sigmoid。句对最长 128 token，每对候选都需要联合编码。
- **共同训练设置**。各自冻结同一个 BERT 底座，在注意力及前馈线性层训练 rank=12、alpha=24 的 LoRA。随机种子 42，batch size 48，AdamW 峰值学习率 3e-4，10% 线性 warmup，其后线性衰减，梯度裁剪 1.0。运行于 NVIDIA GeForce RTX 4060 Laptop GPU，PyTorch 2.7.1+cu126，bf16 autocast。
- **CPU 基线**。多数类由 LCQMC 训练标签决定。字符 1–3 gram TF-IDF 词表由训练句学习，余弦阈值在同一验证集选择。

| 模型 | 可训练参数 | 最佳轮次 | 验证阈值 | 验证正例 F1 | 训练和验证耗时 |
|---|---:|---:|---:|---:|---:|
| Bi-Encoder | 1,327,104 | 3 | 0.662323 | 0.7839 | 182.9 秒 |
| Cross-Encoder | 1,327,873 | 3 | 0.550366 | 0.8413 | 180.6 秒 |

## 实测对比

| 评估集 | 方法 | Accuracy | 正例 F1 | Weighted-F1 | AP |
|---|---|---:|---:|---:|---:|
| LCQMC 测试 | 训练集多数类 | 49.97% | 0.6664 | 0.3330 | 0.4997 |
| LCQMC 测试 | 字符 TF-IDF 余弦 | 58.43% | 0.6917 | 0.5269 | 0.7053 |
| LCQMC 测试 | Bi-Encoder | 74.96% | 0.7896 | 0.7402 | 0.8880 |
| LCQMC 测试 | Cross-Encoder | 85.02% | 0.8616 | 0.8491 | 0.9519 |
| AFQMC 跨域 | 训练集多数类 | 31.00% | 0.4733 | 0.1467 | 0.3100 |
| AFQMC 跨域 | 字符 TF-IDF 余弦 | 54.26% | 0.4474 | 0.5595 | 0.3656 |
| AFQMC 跨域 | Bi-Encoder | 56.35% | 0.4291 | 0.5792 | 0.3694 |
| AFQMC 跨域 | Cross-Encoder | 68.54% | 0.2430 | 0.6283 | 0.4264 |

正例 F1 按 label=1 计算，Weighted-F1 按每类样本数加权。AP 表示平均精确率，衡量连续分数的排序表现。验证阈值分别为 Bi **0.662323**、Cross **0.550366**。分数尺度不同，阈值分别标定。

Cross 减 Bi 的正例 F1 差值在 LCQMC 测试集为 **+7.19 个百分点（95% 配对 bootstrap 区间 +6.60 至 +7.74）**，在 AFQMC 为 **-18.61 个百分点（95% 配对 bootstrap 区间 -21.50 至 -15.43）**。区间由同一批句对进行 1,000 次配对重采样得到，只反映这次评估样本的不确定性。换域后，Bi 的正例召回为 52.91%，Cross 为 16.29%。AFQMC 的正例比例也较低，跨域分数同时受文本分布、标注口径及固定阈值影响。

LCQMC 测试的批量平均耗时为 Bi 0.515 ms/对、Cross 0.918 ms/对。两者包含分词和评分，均从加载完成后的 GPU 计时。Bi 在此处对每对句子重新编码。向量缓存后的检索成本和实际大库召回率需要另测。

![匹配结果与验证曲线](results/comparison.png)

[已执行 Notebook](matching_report.ipynb) · [完整分数与混淆矩阵](results/comparison.json) · [LCQMC 测试逐对分数](results/test_scores.csv) · [AFQMC 跨域逐对分数](results/transfer_scores.csv)

### 跨域阈值重标

将 AFQMC 的 4,316 条句对按标签和种子 42 切成两半。仅在前一半的 2,158 条中选阈值，再在同一批 2,158 条留出样本上比较原阈值与重标阈值。这里使用了目标域校准标签，模型权重沿用 LCQMC 训练结果。

| 方法 | LCQMC 阈值 | AFQMC 校准阈值 | 留出集原 F1 | 留出集重标 F1 |
|---|---:|---:|---:|---:|
| tfidf | 0.379523 | 0.226577 | 0.4357 | 0.4795 |
| bi | 0.662323 | 0.209162 | 0.4153 | 0.4859 |
| cross | 0.550366 | 0.022457 | 0.2365 | 0.5030 |

重标前后使用同一批分数，AP 与排序保持一致。表中的改善来自决策阈值变化。前面的 AFQMC 全量表仍报告直接跨域的结果。 [校准划分与指标](results/transfer_recalibration.json)

### 错例

- **Bi 判对**（LCQMC 测试原文件第 15 行）。「世界杯哪位球员进球最多」／「世界杯单界进球最多是哪位球员」，金标 0，Bi 余弦 0.5039，Cross 匹配分数 0.8587。
- **Cross 判对**（LCQMC 测试原文件第 1 行）。「谁有狂三这张高清的」／「这张高清图，谁有」，金标 0，Bi 余弦 0.8332，Cross 匹配分数 0.4080。
- **两者都错**（LCQMC 测试原文件第 13 行）。「心各有所属是什么意思？」／「心有所属是什么意思?」，金标 0，Bi 余弦 0.9486，Cross 匹配分数 0.8948。

[LCQMC 错例](results/test_examples.json) · [AFQMC 错例](results/transfer_examples.json)

## 复现

建议 Python 3.11。具备 CUDA 12.6 环境时，可以先安装 PyTorch 的 cu126 wheel，再安装依赖。

```powershell
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt

python predict.py --method bi --left "怎么修改支付密码" --right "支付密码如何更改"
python predict.py --method cross --left "怎么修改支付密码" --right "支付密码如何更改"

python train.py --data-dir "../code/data" --output runs/repro
python evaluate.py --data-dir "../code/data" --artifacts runs/repro
python calibrate.py --artifacts runs/repro
```

底座默认加载 `google-bert/bert-base-chinese`，也可用 `--base` 指向课程的本地同版权重。提交附 LoRA、Cross 分类头和 TF-IDF 基线权重。训练和评估读课程数据所在路径，课程原始语料由使用者提供。Notebook 从已保存的实测结果重绘图表。比较固定单一种子和底座，模型分数不能直接延用到其他语料。课程仓库目标路径为 `陈泽宇/week08/`。
