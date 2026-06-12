## 试验方案

### 核心改动逻辑

在 `reader5.py` 的 `load_raw` 中，加了排序判断：

reader5.pyLines 185-192

​            if self.retrieval_top_k and self.retrieval_top_k < len(reports):

​                ranked_indices = rank_reports_by_similarity(

​                    claim, reports, self.st_model, self.retrieval_top_k

​                )

​                selected_reports = [reports[i] for i in ranked_indices]

​            else:

​                selected_reports = reports[:self.report_each_claim]

- `retrieval_top_k=30` 时，`30 < 30` 为 False，走原始顺序，等价于原始 CofCED，这就是基线
- `retrieval_top_k=15/20/10` 时，走语义排序+截断

------

### 试验设计

| 实验  | retrieval_top_k | 说明                    | 关键指标       |
| :---- | :-------------- | :---------------------- | :------------- |
| 基线  | 30              | 无排序，等价原始 CofCED | emaf1, maf1    |
| 对比1 | 20              | 语义排序后取 top 20     | 同上，对比提升 |
| 对比2 | 15              | 语义排序后取 top 15     | 同上，推荐值   |
| 对比3 | 10              | 语义排序后取 top 10     | 同上，验证召回 |

------

### 改动文件清单

| 文件                         | 改动                                                   |
| :--------------------------- | :----------------------------------------------------- |
| `helpers/reader5.py`         | 加载 sentence-transformer，新增排序函数，接入 load_raw |
| `train_exp_fc5_LIAR_RAW2.py` | 新增 `RETRIEVAL_TOP_K` 参数并透传                      |
| `eval_exp_fc5.py`            | `evaluate_model` 新增 `retrieval_top_k` 参数           |
| `model/model_exp_fc5.py`     | `TOP_N_DOC` 从 18 改为 15                              |
| `run_experiments.py`         | 新增实验启动脚本                                       |

------





## 目标

在已完成的语义排序基础上，引入论文启发的高效排序策略，分阶段优化 report 候选集的 relevance ranking。

------

## 阶段一：修复启动方式（已完成，尚未完成）

将 `run_experiments.py` 的逻辑内嵌到 `train_exp_fc5_LIAR_RAW2.py`，删除独立脚本。

### 改动

- `train_exp_fc5_LIAR_RAW2.py` 底部 `if __name__ == '__main__'` 改为 argparse，参数 `--retrieval_top_k`（默认 30）
- 删除 `run_experiments.py`

### 运行方式

```bash
python train_exp_fc5_LIAR_RAW2.py --retrieval_top_k 15
```

------

## 阶段二：Report 内容去噪（高优先级）

**问题**：当前直接把 `report['content'][:2000]` 送入 sentence-transformer，但 report 正文大部分内容可能与 claim 无关，引入噪声。

**优化方法**：先从 report 中提取与 claim 关键词重叠度高的句子，再对这些句子做 embedding。

### 改动

在 `rank_reports_by_similarity` 中新增 `_extract_claim_relevant_snippets` 辅助函数：

```python
def _extract_claim_relevant_snippets(report_content, claim, max_chars=1500):
    """
    从 report content 中提取与 claim 关键词重叠度高的句子片段，
    减少无关内容的干扰。
    """
    claim_keywords = set(claim.lower().split())
    sentences = report_content.split('.')
    scored = []
    for sent in sentences:
        sent_lower = sent.lower()
        overlap = sum(1 for kw in claim_keywords if kw in sent_lower and len(kw) > 3)
        scored.append((overlap, sent))
    # 取得分最高的句子（至多覆盖 max_chars 字符）
    scored.sort(reverse=True)
    selected = []
    total = 0
    for _, sent in scored:
        if total + len(sent) > max_chars:
            break
        selected.append(sent)
        total += len(sent)
    return ' '.join(selected) if selected else report_content[:max_chars]
```

然后在 `rank_reports_by_similarity` 中将：

```python
report_texts = [r['content'][:2000] for r in reports]
```

替换为：

```python
report_texts = [_extract_claim_relevant_snippets(r['content'], claim) for r in reports]
```

------

## 阶段三：实验对比

修复完阶段一后，执行以下实验（每次改 `retrieval_top_k`）：

| 实验  | retrieval_top_k | 说明                        |
| ----- | --------------- | --------------------------- |
| 对比1 | 20              | 去噪版排序取 top 20         |
| 对比2 | 15              | 去噪版排序取 top 15（推荐） |
| 对比3 | 10              | 去噪版排序取 top 10         |

记录每次的 `emaf1`（证据 F1）和 `maf1`（分类 F1），与论文基线对比。

------

## 阶段四：NLI-style 排序探索（可选）

如果阶段三效果不达预期，尝试 NLI-style 排序：

用 NLI 模型（`cross-encoder/nli-deberta-v3-small`）替代 cosine similarity，计算 `entailment_score - contradiction_score` 作为相关性分数：

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
nli_model = AutoModelForSequenceClassification.from_pretrained('cross-encoder/nli-deberta-v3-small')

def nli_score(claim, text):
    inputs = tokenizer(claim, text, return_tensors='pt', truncation=True, max_length=512)
    logits = nli_model(**inputs).logits
    entail_contradict = logits[:, [0, 2]]  # contradiction, entailment
    return (entail_contradict[:, 1] - entail_contradict[:, 0]).item()
```

> 注意：NLI 方案计算成本约为 cosine similarity 的 5-10 倍，适合候选集较小时使用（如 `retrieval_top_k=10`）。

------

## 关键文件清单

| 文件                         | 改动                                                         |
| ---------------------------- | ------------------------------------------------------------ |
| `helpers/reader5.py`         | `_extract_claim_relevant_snippets` 辅助函数 + `rank_reports_by_similarity` 中接入去噪 |
| `train_exp_fc5_LIAR_RAW2.py` | 底部加入 argparse，删除独立脚本依赖                          |
| `run_experiments.py`         | 删除                                                         |



## 改进总结

我们基于 COLING 2025 论文（Zero-shot/Few-shot Learning for Claim Matching）的核心思想——用语义相似度对候选集做 relevance ranking，过滤低相关性内容——对 CofCED 假新闻检测项目 的数据加载阶段做了优化。

### 原版的问题

模型拿到一条新闻（claim）后，直接按数据集中的原始顺序取前 30 篇相关报道（report）作为证据候选。问题是这些 report 和 claim 的相关程度参差不齐，大量低相关性的报道会引入噪声，干扰模型的证据筛选和分类判断。

### 我们的改进

### 改进一：语义排序预筛选

在数据送入模型之前，用 sentence-transformers 计算每篇 report 与 claim 的语义相关性得分，只保留最相关的前 k 篇，过滤掉低相关性的噪声报道。

### 改进二：Report 内容去噪

每篇 report 的内容很长，正文中大部分内容可能和 claim 无关。`_extract_claim_relevant_snippets()` 函数会提取 report 中与 claim 关键词重叠度高的句子，减少 report 自身内容的噪声。

python train_exp_fc5_LIAR_RAW2.py --retrieval_top_k 30   # 等价原版
python train_exp_fc5_LIAR_RAW2.py --retrieval_top_k 20   # 去噪 + 排序取 top20
python train_exp_fc5_LIAR_RAW2.py --retrieval_top_k 15   # 去噪 + 排序取 top15
python train_exp_fc5_LIAR_RAW2.py --retrieval_top_k 10   # 去噪 + 排序取 top10





## 1. 声明分类（Claim Classification）——最简单

标准：预测的类别 == 数据集中标注的真实类别

LIAR 数据集中，每条声明都有人工标注的真假标签（共6类）：

| 标签        | 含义         |
| :---------- | :----------- |
| pants-fire  | 完全是捏造的 |
| false       | 假的         |
| barely-true | 几乎假的     |
| half-true   | 半真半假     |
| mostly-true | 大部分是真的 |
| true        | 真的         |

模型输出一个 6 维概率向量，取最大值作为预测类别。只要预测的类别编号 == 数据集里标注的编号，就算对。

预测: half-true (id=3)

真实: half-true (id=3)  →  ✓ 算对

预测: false (id=1)

真实: half-true (id=3)  →  ✗ 算错

------

## 2. 证据抽取（Evidence Selection）——看挑出的句子对不对

标准：模型挑出的句子编号 == 数据集中预先标记好的证据句子编号

数据预处理时，每条声明对应的新闻文档中，已经人工标注好了哪些句子是"证据"（oracle sentences）。验证时：

真实证据句子编号: [2, 5, 8, 12]

模型预测证据句子编号: [2, 7, 8, 12]

​                        ↑      ↑

​                      错        对

精确匹配数 = 3（2, 8, 12 命中）

精确匹配准确率 eA = 3 / 4 = 0.75

> 注意这里是逐句完全匹配，不是部分匹配。句子内容差一个字都不算对。

------

## 3. 解释生成（Explanation Generation）——看生成文本的质量

标准：生成文本和参考答案的重叠程度，用 ROUGE 衡量

模型生成一段文本解释，数据集中也有参考文本（比如新闻中的原句）。两者对比：

参考答案: "The president signed the bill into law"

模型生成: "The president signed a law"

​                                    ↑      ↑

​                              重叠的词

ROUGE-1 统计重叠的单词数：

重叠 unigram: The, president, signed, law = 4个

参考答案总词数 = 6

ROUGE-1 Recall = 4/6 ≈ 67%

## 第一部分：Loss（损失值）

Loss: 2.1297 [1.06 : 2.33 : 46.67]

​              ↑     ↑     ↑

​           claim  evidence  doc

Loss 是"模型犯错的代价"，越大说明模型越差。训练的目的就是让这个数越来越小。

方括号里的三个数代表三个任务的 Loss 各占多少：

- cla loss (1.06)：判断声明真假时产生的错误
- evi loss (2.33)：挑选证据句子时产生的错误
- doc loss (46.67)：挑选文档时产生的错误

> 如果某个任务Loss特别大，说明模型在那块最头疼。可以看到 `doc loss` 经常是最大的，这是因为文档选择的样本最不平衡。

------

## 第二部分：Ac / p / r / maf1（声明分类）

### Ac（Accuracy，准确率）

模型预测对了几个？

假设 batch 里 8 个声明，预测对 3 个，Ac = 3/8 = 0.375。

### p（Precision，精确率）

模型说"这个声明是真的"，有多少次真的对了？

- 分子：模型预测对了的次数
- 分母：模型预测"是这个类别"的总次数

> 假设模型预测了 10 次"true"，其中只有 3 次真的是 true，p = 3/10 = 0.3

### r（Recall，召回率）

所有真的是"这个类别"的声明，模型找出了多少？

- 分子：模型预测对了的次数
- 分母：所有真的是这个类别的总数

> 假设有 20 个声明其实是"true"，模型只找出了 5 个，r = 5/20 = 0.25

### maf1（Macro F1，宏平均 F1）

Precision 和 Recall 的调和平均，综合衡量模型表现：

F1 = 2 × (p × r) / (p + r)

> 举例：p=0.3, r=0.25 → F1 = 2×0.3×0.25/(0.3+0.25) ≈ 0.27

Macro 的意思是：先分别算 6 个类别的 F1，再取平均值。每个类别一视同仁，不因为某个类别样本多就权重更大。

------

## 第三部分：eA / eP / eR / emaf1（证据抽取）

前面加上 `e`（evidence）表示这是证据句子抽取任务的指标，和声明分类的 Ac/p/r/maf1 计算逻辑完全一样，只是任务不同。

- eA：句子级别逐条比较，预测的证据句子和真实证据句子是否完全一致
- eP / eR / emaf1：证据句子是否被正确选出的精确率/召回率/F1

------

## 一个具体例子

Ac: 1.0000, p: 1.0000, r: 1.0000, maf1: 1.000000

eA: 0.6250, eP: 0.5000, eR: 0.6667, emaf1: 0.571429

- 声明分类：这个 batch 中模型预测全部正确（Ac=100%）
- 证据抽取：模型挑出了 62.5% 的句子完全匹配，证据的 F1 约 57%，说明证据选得还不够精准

------

## 训练时 vs 验证时

训练阶段（每 20 个 batch 打印一次）：

- 只看当前 batch 的指标，波动很大
- Loss 也在实时变化

验证阶段（每个 epoch 结束后，用整个验证集评估）：

- 用整个验证集算一次，指标更稳定可靠
- 输出 `classification_report`（每个类别的详细指标）
- 输出 ROUGE（解释生成质量）
- 最重要：`maximum of f1 value` 这一行告诉你目前最好的 macro F1 是多少

> 训练时 Ac=1.0 不代表模型真的好——它可能只是在这个小 batch 上碰巧对了。真正要看的是验证集上的 macro F1。