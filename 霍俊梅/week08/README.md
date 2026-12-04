# Week08：BQ 句对相似度 —— 数据统计与模型实验

## 数据集

- 任务：判断两个句子的语义是否相似（`label=1` 正例，`label=0` 负例）
- 位置：`data/bq_corpus/`
- 文件：
  - `train_sample_10k.jsonl`（训练集，10000 条）
  - `validation.jsonl`（验证集，8620 条）
  - `test.jsonl`（测试集，8620 条）

数据格式（每行一个 JSON）：

```json
{"sentence1": "存款有保障吗", "sentence2": "不知道安全吗", "label": 1}
```

## 统计脚本

`data/analyze_dataset.py`：统计 train / validation 的正负样本个数、正例占比，以及句对总长度（`len(sentence1)+len(sentence2)`）的分位数。

```bash
cd data
python3 analyze_dataset.py
# 或指定文件
python3 analyze_dataset.py --files train_sample_10k.jsonl validation.jsonl
```

## 统计结果

| 数据集 | 样本总数 | 正例 | 负例 | 正例占比 |
|---|---|---|---|---|
| train.jsonl | 10000 | 4986 | 5014 | 49.86% |
| validation.jsonl | 8620 | 4329 | 4291 | 50.22% |

### 句对总长度分位数

| 数据集 | p50 | p90 | p95 | p99 | max | mean |
|---|---|---|---|---|---|---|
| train | 21 | 37 | 44 | 62 | 111 | 23.4 |
| validation | 21 | 37 | 44 | 64 | 27149 | 26.8 |

### 单句长度分位数

| 数据集 | sentence1 p50 / p95 / max | sentence2 p50 / p95 / max |
|---|---|---|
| train | 10 / 24 / 98 | 10 / 25 / 73 |
| validation | 10 / 24 / 76 | 10 / 26 / 27131 |

## 结论

- **正负样本基本 1:1**，无需处理类别不平衡。
- 句对总长 **p95 = 44**、p99 约 62~64；加上 `[CLS]`、`[SEP]` 等特殊 token 后，**建议 `seq_len = 64`**，可覆盖 99% 以上样本。
- ⚠️ **异常样本**：validation 中 `sentence2` 存在长度 27131 字符的样本（max），疑似脏数据/超长重复文本。按 `seq_len=64` 截断会丢失大量信息，建议先检查并清理该记录。

> test 集正例 4382 / 负例 4238，同样基本 1:1。

## 模型实现

两种经典文本匹配范式：**表示型 BiEncoder**（双塔，可预计算向量）与**交互型 CrossEncoder**（句对拼接，精度更高但无法预计算）。骨干均为本地 `bert-base-chinese`，只取前 4 层 Transformer 以适配本机训练。

### BiEncoder（`biencoder/`）

```
sentence1 → shared BERT → mean pooling → dropout → L2 归一化 ┐
sentence2 → shared BERT → mean pooling → dropout → L2 归一化 ┘→ cosine(s1, s2)
```

- **共享双塔**：两句话走同一套 BERT 参数，各得到 L2 归一化句向量（归一化后余弦相似度 = 点积，可矩阵化批量计算）。
- **两种损失**（`--loss`）：
  - `cosine`：`CosineEmbeddingLoss`，正例拉近、负例在 margin 外推远；
  - `triplet`：`TripletLoss`，约束 `sim(a, p) > sim(a, n) + margin`。负样本有两种来源：
    - **离线随机负采样**：`TripletDataset` 为每个正样本对预抽一条负样本（该 anchor 的负例配对，无则全局随机）。早期实验用这一版。
    - **在线批内难负采样**（当前训练循环默认）：把 batch 内其他 pair 的 positive 当候选，排除自身正例、与正例/锚点原文相同的句子（假负 mask），再在 top-K 最相似的候选里随机抽一个（`--topk_neg 5`；设 1 退化为 argmax）。此时 `TripletDataset` 仍会构建离线三元组，但训练不再使用其预抽的 negative。
- **训练**：`max_length=64` 单句截断（依据上文 p95=44），batch 32，3 epochs，lr 2e-5（分类/池化头 ×5），warmup 0.1，margin 0.3，seed 42。
- **评估**：输出连续余弦相似度，需在 validation 上搜阈值（`find_best_threshold`，枚举 0~1 共 101 个点、按 weighted F1 取最优），阈值写入 checkpoint；评估 test 时直接用 checkpoint 里的阈值，不重搜。
- 脚本：`biencoder/train.py`、`biencoder/evaluate.py`；产物：`outputs/checkpoints/biencoder_{loss}[_tag]_best.pt`、`outputs/logs/`、相似度分布图在 `outputs/figures/`。`--tag` 用于区分不同实验，避免覆盖默认 checkpoint/日志。

### CrossEncoder（`crossencoder/`）

```
[CLS] sentence1 [SEP] sentence2 [SEP] → BERT → CLS 向量 → dropout → Linear(H, 2) → logits
```

- **句对拼接**：tokenizer 自动生成 `token_type_ids`（0/1 区分两句），两句在每一层 Transformer 都交互。
- **训练**：`CrossEntropyLoss`，`max_length=128`（拼接后总长，约为单句 seq_len 的两倍），其余超参与 BiEncoder 一致（batch 32、3 epochs、lr 2e-5）。
- **评估**：二分类直接 `argmax(logits)`，**不需要阈值搜索**。
- 脚本：`crossencoder/train.py`、`crossencoder/evaluate.py`；checkpoint 为 `outputs/checkpoints/crossencoder_best.pt`。

> 参数量：BiEncoder 45.56M，CrossEncoder 45.57M（多一个 2 维分类头）。

## 实验结果

训练配置：bert-base-chinese（4 层）、batch 32、3 epochs、seed 42，macOS MPS 上完成。


### test 集结果（用 checkpoint 固定阈值 / argmax）

| 模型 | Acc | F1 (weighted) | F1 (正例) | AUC | 备注 |
|---|---|---|---|---|---|
| BiEncoder (cosine) | 0.7669 | 0.7668 | 0.7747 | 0.8397 | threshold=0.68 |
| BiEncoder (triplet，离线随机负) | 0.7524 | 0.7518 | 0.7665 | 0.8294 | threshold=0.62 |
| BiEncoder (triplet，批内 hardest) | 0.7327 | 0.7316 | 0.7509 | 0.8121 | threshold=0.53 |
| CrossEncoder | **0.7840** | **0.7839** | **0.7812** | — | argmax 决策 |

### 负采样策略消融（BiEncoder triplet，validation）

| 负采样策略 | val Acc | val F1(w) | val F1(正例) | 阈值 | test Acc |
|---|---|---|---|---|---|
| 离线随机负（`TripletDataset`） | 0.7537 | 0.7533 | 0.7641 | 0.62 | 0.7524 |
| 批内 hardest（argmax，无 mask） | 0.7280 | 0.7271 | 0.7433 | 0.53 | 0.7327 |
| 批内 top-5 随机 + 假负 mask | 0.7317 | 0.7316 | 0.7363 | 0.64 | 未评测 |
| （参考）cosine 损失 | **0.7686** | **0.7685** | **0.7735** | 0.68 | **0.7669** |

> 注：top-5+mask 版 best epoch 为第 2 个，第 3 个 epoch 不再提升（val F1 0.7313）。

分析：批内难负采样未超过离线随机负，原因有三——

1. **候选池有系统偏差**：批内候选全部来自"正例句"分布，而 BQ 客服问句成簇、标注正例稀疏（每个锚点平均 ~1.3 条、最多 8 条），top-K 里仍混着大量**未标注的近义句**（假负）。离线随机负虽然"简单"，但覆盖全分布、无此偏差。
2. **假负只能部分消除**：假负 mask 排除了原文完全相同的候选（模拟显示"必然假负"的批次占比从 12.6% 降到 0.13%），但近义改写无法靠字面判断，是 remaining 噪声的主要来源。
3. **训练预算太小**：3 epochs / 465 步，批内挖掘通常需要更大 batch 和更长训练；且训练 loss 从 0.21 降到 0.09 只说明三元组更容易满足，不等于判别力提升（val 在 epoch 3 反而回落）。

### 结论

- **CrossEncoder 比 BiEncoder 高约 1.7 个百分点 Acc/F1(weighted)**（test 0.7840 vs 0.7669），符合"交互型 > 表示型"的预期——代价是推理时每对都要完整过一次 BERT，无法预计算向量、不适合大规模检索。
- **BiEncoder 上 cosine 损失是最优方案**（test Acc 0.7669），优于所有 triplet 变体（离线随机负 0.7524、批内 hardest 0.7327、批内 top-5+mask 0.7316）。批内难负采样在小 batch、标注稀疏的数据上没有兑现收益，**最终以 cosine 作为主结果，triplet 各版本作为消融记录**。
- 各模型阈值均由 validation 搜出并写入 checkpoint（cosine 0.68 / triplet 离线 0.62 / 批内 hardest 0.53 / top-5+mask 0.64），test 评测未重搜，口径一致。
- 相似度分布图见 `outputs/figures/biencoder_{validation,test}_sim_dist.png`。
