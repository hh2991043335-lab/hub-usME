# 第八周作业：换数据集训练 BiEncoder / CrossEncoder

依据课包 `data/README.md`：用 **LCQMC 采样**替换课堂默认 AFQMC，练习表示型（Bi）与交互型（Cross）训练；另做一版 **RoBERTa** 基模对照。

## 实验设置

| 项 | 设置 |
|----|------|
| 训练数据 | LCQMC `train_sample_30k`（本机硬链接为 `train.jsonl`） |
| 域内评测 | LCQMC `validation`（8802） |
| 域迁移评测 | AFQMC `validation`（4316，通用→金融） |
| 架构 | BiEncoder + CosineEmbeddingLoss；CrossEncoder + CE |
| 基模 | `bert-base-chinese`；对照 `chinese-roberta-wwm-ext`（仅 Bi） |
| 训练 | 3 epoch，4 层，batch=32，seed=42，**XPU（Arc B580）** |
| 主结论 | 域内 Cross 最强（F1(w) 0.798）；RoBERTa Bi +2.5pt；迁移到 AFQMC 掉点明显 |

## 复现

```powershell
python d:\Agent开发作业\赵艺博\week08\scripts\run_hw.py
```

课包训练入口在：

`d:\BaiduNetdiskDownload\Agent开发学习资料\第八周 匹配任务\week8-文本匹配\week8-文本匹配\code`

## 产物

| 路径 | 说明 |
|------|------|
| `作业报告.md` | 结果与结论 |
| `outputs/*` | 训练/评测日志与 `results_summary.json` |
| 课包 `outputs/checkpoints/*lcqmc*` | 权重（体积大，不打进作业包） |
