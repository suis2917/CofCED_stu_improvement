## 改进方案：Claim-aware Report Retrieval 前置筛选

### 核心改动思路

```
原始流程: claim -> 最多30篇 reports -> 全部 tokenize -> 模型内部选 doc -> 模型内部选 sentence
改进流程: claim -> 全部 reports -> 语义排序筛选 top_k -> tokenize -> 模型内部选 doc -> 模型内部选 sentence
```

------

### 任务拆解

#### 任务 1：环境确认与模型加载（`reader5.py` 初始化）

- **1.1** 确认 `sentence-transformers` 已安装，配置 `HF_ENDPOINT` 环境变量
- **1.2** 在 `myDataset.__init__` 中加载轻量级 sentence-transformer 模型（建议 `paraphrase-MiniLM-L6-v2`，速度最快，384维）
- **1.3** 配置设备（cuda/cpu）

> 注：模型仅加载一次（`myDataset` 初始化时），所有 batch 共享同一个实例。

#### 任务 2：实现 report 相似度排序逻辑（`reader5.py` 辅助函数）

- **2.1** 写一个新函数 `rank_reports_by_similarity(claim, reports, model, tokenizer, top_k)`：
  - 输入：一条 claim 文本 + 该 claim 对应的全部 reports 列表 + embedding 模型
  - 输出：按相似度排序后的 report indices（取 top_k）
  - 相似度计算：claim embedding 与每篇 report content embedding 做 cosine similarity，排序取 top_k
  - report 文本取 `s['content']`（完整文档内容）
- **2.2** 若 report 内容过长（如 > 512 tokens），截断或取前 N 个句子

#### 任务 3：将筛选逻辑接入 `myDataset.load_raw`（核心改动点）

- **3.1** 在 `load_raw` 中，遍历每条样本时：
  - 拿到 `reports` 列表（原本直接 `[:report_each_claim]` 截断）
  - 改为调用 `rank_reports_by_similarity(claim, reports, model, top_k=report_each_claim)`
  - 用返回的排序 indices 重排 `report_contents`、`report_domains`、`tok_sents`、`tok_sent_ids` 等所有相关字段
  - 保留重排后的前 `report_each_claim` 篇
- **3.2** 保持其余字段结构不变，下游 `my_collate` 和模型不需要任何改动

#### 任务 4：调试与对齐

- **4.1** 检查 `gold_doc_labels` 和 `gold_doc_masks` 是否因筛选而出现全零情况（某 claim 筛选后没有任何 report 包含证据），需要 fallback 逻辑
- **4.2** 对比实验设计：
  - **基线**：原始 CofCED（30篇 reports，模型内部选 doc）
  - **改进**：筛选后 top_k（如 10 或 15）篇 reports
  - 关键：改 `TOP_N_DOC` 使其与 `top_k` 匹配（如都选 10），否则改进版的 doc selection 仍然会从 30 篇里选，改进效果不明显
- **4.3** 可选：用 `domain + content` 拼接作为 report 表征，增强领域信号

------

### 关键文件清单

| 文件                         | 改动范围                                        |
| ---------------------------- | ----------------------------------------------- |
| `helpers/reader5.py`         | 核心改动：模型加载 + 排序函数 + `load_raw` 接入 |
| `model/model_exp_fc5.py`     | 可选：`TOP_N_DOC` 参数调整                      |
| `train_exp_fc5_LIAR_RAW2.py` | 可选：新增 `--top_k_retrieval` 命令行参数       |

------

### 注意事项

- Embedding 计算有一定开销，建议在 `load_raw` 中批量处理（如一次性 encode 多篇 reports），不要逐篇逐篇调用
- 如果 `sentence-transformers` 不可用，可降级为 TF-IDF + cosine similarity（`sklearn` 方案），但效果会弱一些
- 当前 `report_each_claim=30` 是数据加载阶段的截断，改进后建议设为 10~15（小于 30 才有筛选意义）



## 通俗来说，这个改进要做什么

现状：每条 claim 进来，模型要处理最多 30 篇 report 文档。但这 30 篇里有很多"凑数的"——跟 claim 主题有点关系但没什么用，白白增加模型的筛选负担。

改进思路：在这 30 篇 report 全部送进模型之前，先用一个轻量级的语义匹配工具（sentence-transformers）给它们排个序，把最可能相关的留下，噪声的扔掉。

------

### 打个比方

> 就像你要从 30 本书里找能回答问题的段落。

- 原来：30 本书全部翻开 → 模型自己边读边找
- 改进后：先问一句"哪几本书最可能有关内容" → 按相关性排序 → 只拿前 10 本去细读

------

### 改什么

主要改一个文件 `reader5.py`，里面负责把数据集读进来然后喂给模型。改动就是在"喂进去"之前，加一步"先排序、再截断"。

其他文件（模型结构、训练脚本）基本不用动。

------

### 能带来什么

- 减少噪声，模型注意力更集中 → 解释质量可能提升
- 候选空间变小 → 句子级证据筛选更精准
- 和你的 claim matching 论文思想一致，逻辑连贯



## 如何验证改进有效

核心思路是做对比实验，其他条件不变，只改这一个地方。

------

### 需要对比的两组实验

|                 | 基线（原版）           | 改进版             |
| :-------------- | :--------------------- | :----------------- |
| Report 筛选方式 | 直接取前 30 篇，无排序 | 语义排序后取 top_k |
| 其余设置        | 完全相同               | 完全相同           |

------

### 观察哪些指标

\1. 解释质量（核心指标）

- `F1_sent`（证据句子级别的 F1）——选出来的句子和真实证据的匹配程度
- ROUGE 分数——生成的解释文本和参考文本的重叠度

\2. 事实判断准确率

- `macrof` F1——claim 的分类准确率

\3. 消融实验

- 对比不同的 `top_k` 取值（30 / 20 / 15 / 10），看是不是越少越好、或者有个最优值

------

### 最简单验证方式

跑完训练后，直接对比：

改进前：F1_sent = X.XX,  ROUGE = X.XX

改进后：F1_sent = X.XX,  ROUGE = X.XX

如果改进版证据 F1 或 ROUGE 提升，且事实判断不下降，说明改进有效。

------

### 需要改的代码

对比实验只需要改 `reader5.py` 中的 `report_each_claim` 取值，以及是否启用排序逻辑。训练脚本 `train_exp_fc5_LIAR_RAW2.py` 和评估脚本 `eval_exp_fc5.py` 本身就能输出所有指标，不需要额外写代码。 



### 有价值的指标

| 指标    | 含义           | 当前读数    | 评价                   |
| :------ | :------------- | :---------- | :--------------------- |
| `eA`    | 证据句子准确率 | 0.71 ~ 0.85 | 稳步上升，好信号       |
| `eP`    | 证据精确率     | 0.48 ~ 0.51 | 稳定                   |
| `eR`    | 证据召回率     | 0.49 ~ 0.52 | 稳定                   |
| `emaf1` | 证据 F1        | 0.47 ~ 0.50 | 这是你最需要跟踪的指标 |



## 改进具体代码部位

在喂入模型之前，用 sentence-transformers 对每条 claim 的 report 候选集做语义相关性排序，截断低相关性的 report，减少噪声。

## 需要改动的文件

### 1. `Codes/data/reader5.py`（核心改动）

- 在 `report_each_claim` 的获取逻辑中，加入 sentence-transformers 语义排序
- 每次取 top_k 个最相关的 report 送入模型
- 保留原逻辑作为 fallback（排序失败时降级）

### 2. `Codes/data/reader5.py`（辅助改动）

- 在文件顶部增加 `top_k` 参数（默认取前 15 篇，后续可调）
- 可选：增加缓存机制避免重复计算同一条 claim 的 embedding

### 3. `Codes/train_exp_fc5_LIAR_RAW2.py`（小改动）

- 确认 reader5 的 top_k 参数能正确传入

## 验证方式

- 基线实验：top_k=30（原始逻辑，无排序）
- 对比实验：top_k=30/20/15/10（排序后截断）
- 对比指标：emaf1（证据 F1）、maf1（分类 F1）、sent_loss

## 预期收益

- 减少噪声 report → 证据句子 F1 提升
- 候选空间变小 → 句子级筛选更精准
- 与 claim matching 论文思想一致

------

### 建议的监控策略

| 轮次       | 关注点                                        |
| :--------- | :-------------------------------------------- |
| 1~3 轮     | 看 loss 是否在下降、eA 是否上升，确认训练没崩 |
| 5~10 轮    | 重点看 `emaf1` 和 `maf1` 是否稳定提升         |
| 10~15 轮   | 如果指标不再提升或开始下降，就可以停了        |
| 每轮结束后 | 看 val/test 上的指标，判断泛化能力            |

------

### 改动清单

① `reader5.py` — 核心改动

- 加 sentence-transformers 语义排序
- 对每条 claim 的 report 列表按相关性排序
- 截断取 top_k（可配置，默认 15）
- 保留原逻辑作 fallback

② `train_exp_fc5_LIAR_RAW2.py` — 传参改动

- 加 `top_k` 参数透传给 reader5

------

### 验证方案

| 实验 | 说明                             |
| :--- | :------------------------------- |
| 基线 | top_k=30（不改排序，走原始逻辑） |
| 对比 | top_k=20 / 15 / 10（排序后截断） |

对比指标：`emaf1`（证据 F1）、`maf1`（分类 F1）

------

### 乐观情况（最好的预期）

证据 F1（emaf1）提升 3~8 个点

原理：当前直接取前 30 篇 report，包含了大量和 claim 无关的噪声文档。排序后只取最相关的 15 篇，模型面对的噪声减少，证据筛选任务难度降低，学到的模式更干净。

sent_loss 下降

候选空间从 30 篇缩到 15 篇，模型不需要在大量无关句子中大海捞针，损失自然会降。

------

### 保守情况（更现实的预期）

指标变化不明显

原因：LIAR 数据集本身噪声不算特别大，原始取前 30 篇的效果可能已经足够好，排序带来的边际收益有限。这时候需要调参（换不同的 top_k）或者在其他数据集上验证。

------

### 可能存在的问题

截断过度会伤害召回

如果 top_k 设太小（比如 5~10），可能把真正有价值的 report 截掉了，召回率下降，emaf1 反而不升反降。所以 top_k 需要调参。

增加计算开销

sentence-transformers 每条 claim 要跑一次 embedding，计算时间会比原来长一些。