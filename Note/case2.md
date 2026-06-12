证据的语义对立关系建模（NLI 引入 + 因果/蕴含链）——这直接针对证据抽取 F1 停滞的问题，也是当前工作的核心痛点，而且审稿人对"为什么模型能判断一句话是支持还是反驳"会非常感兴趣。

## 当前模型的核心缺陷：只懂"相关"，不懂"立场"

当前证据选择打分机制：

total_weights = claim_scores + doc_scores + content_scores - red_scores

所有分数都在衡量：这句话和 claim 有多相关。

但**"相关"≠"支持或反驳"**。

------

## 一个具体的例子

Claim： "Obama was born in Kenya."（假的）

候选句子 A： "Fact-checkers have confirmed that Obama was born in Hawaii." 候选句子 B： "Some sources claim Obama was born in Kenya."

当前模型的打分逻辑：

| 句子            | claim 相关度                   | 模型评分 | 结果   |
| :-------------- | :----------------------------- | :------- | :----- |
| A（反驳证据）   | 高（都提到 Obama、birthplace） | 高       | 选中 ✓ |
| B（误导性句子） | 高（包含 claim 关键词）        | 高       | 选中 ✗ |

句子 B 包含了 claim 中所有关键词——"Obama"、"born"、"Kenya"——所以相关性打分极高。但实际上 B 是一个弱支持或中立的句子（"一些来源声称"），而 A 才是真正有力的反驳证据。

模型无法区分 A 和 B。 这就是核心问题所在。

------

## 本质：缺乏"立场感知"的语义建模

当前证据选择是在做 relevance ranking（相关性排序），但事实核查真正需要的是 stance-aware reasoning（立场感知推理）。

事实核查的本质不是：

  "哪些句子和 claim 最相关？"

  

而是：

  "哪些句子能证明 claim 是真的？哪些能证明是假的？"

这两个问题有本质区别。相关性只看词汇重叠，立场感知要看语义逻辑关系。

------

## NLI 引入后：三层语义关系的建模

NLI（Natural Language Inference）能输出三种关系：

| NLI 标签              | 含义                                  | 对证据选择的含义 |
| :-------------------- | :------------------------------------ | :--------------- |
| Entailment（蕴含）    | 句子 → claim（句子为真则 claim 为真） | 这是支持性证据   |
| Contradiction（矛盾） | 句子与 claim 语义对立                 | 这是反驳性证据   |
| Neutral（中立）       | 句子与 claim 独立                     | 这是弱相关证据   |

> 注意：这里的 label 顺序是 sentence → claim，不是 claim → sentence。也就是说：
>
> - "Obama was born in Hawaii" → "Obama was born in Kenya" = Contradiction（前者蕴含后者为假）
> - "Some sources claim Obama was born in Kenya" → "Obama was born in Kenya" = Neutral（"一些来源声称"削弱了断言强度）



### 改进模块一：NLI 立场打分（核心改进）

在模型中新增一个 NLI cross-encoder（或共享 DistilBERT 的分类头），对每个 (claim, sentence) 对计算：

nli_logits = NLI_model(claim, sentence)  # (3,) → [entail, contr, neutral]

nli_probs = softmax(nli_logits)

然后将 NLI 概率融入证据打分：

*# 改进后的证据打分*

claim_att_score    = 相关性得分

doc_att_score     = 文档级重要性得分

content_score     = 内容丰富度得分

redundancy_score  = 冗余惩罚

*# 新增：立场感知得分*

contradict_score = nli_probs[:, CONTRADICTION]   *# 矛盾概率*

support_score    = nli_probs[:, ENTAILMENT]     *# 蕴含概率*

*# 融合策略（两种可选）*

*# 策略 A：乘法调制（立场分数调制相关性）*

final_score = (claim_att_score + doc_att_score) * (1 + support_score - contradict_score)

*# 策略 B：加性偏置（立场分数作为偏移量）*

final_score = claim_att_score + doc_att_score - 2.0 * contradict_score + support_score

效果：

- 句子 A（反驳证据）：高相关 + entailment → 强支持选中
- 句子 B（误导性）：高相关 + neutral → 得分被压制
- 模型现在能区分"包含关键词但中立"和"直接反驳"的句子

------

### 模块二：证据间矛盾检测（跨句子立场冲突）

当前 novelty 机制只解决"重复"问题，不解决"矛盾"问题。

例子：

证据1: "The bill was signed into law on March 15, 2023."

证据2: "The bill was vetoed on March 20, 2023."

两条证据单独看相关性都很高，novelty 机制会保留第一条、惩罚第二条（因为有重叠词汇），但惩罚理由是"重复"而非"逻辑矛盾"——这是两种完全不同的语义关系。

引入证据间矛盾检测：

*# 对选中的证据两两做 NLI 判断*

for i, evi_i in enumerate(selected_evidences):

​    for j, evi_j in enumerate(selected_evidences):

​        if i >= j: continue

​        nli_ij = NLI_model(evi_i, evi_j)  *# evi_i → evi_j*

​        if nli_ij == CONTRADICTION:

​            contradiction_penalty += 1.0  *# 增加惩罚*

*# 最终证据质量分*

evidence_quality = base_score - λ * contradiction_penalty

这样矛盾检测就能区分"重复"和"冲突"——重复的信息只是冗余，矛盾的信息会影响结论的可信度。

------

### 模块三：立场聚合做声明分类

当前声明分类用的是：

rich_repr = [claim_repr, pool(evi_repr), pool(src_repr)]

ver = classifier(rich_repr)

证据的表示被直接平均池化，所有证据一视同仁。

改进后：

*# 每个证据的立场向量*

evi_stances = [nli_probs for each_evidence]

*# 按立场分类聚合*

support_pool = mean([evi_repr[i] for i, s in enumerate(evi_stances) if s.argmax() == ENTAILMENT])

contr_pool   = mean([evi_repr[i] for i, s in enumerate(evi_stances) if s.argmax() == CONTRADICTION])

neutral_pool = mean([evi_repr[i] for i, s in enumerate(evi_stances) if s.argmax() == NEUTRAL])

*# 立场感知的三路分类*

support_count = sum(1 for s in evi_stances if s.argmax() == ENTAILMENT)

contr_count   = sum(1 for s in evi_stances if s.argmax() == CONTRADICTION)

*# 强反驳 > 弱反驳 > 中立 > 弱支持 > 强支持（对应假新闻等级）*

stance_signal = support_count - contr_count  *# 正→真多，负→假多*

*# 多模态 verdict 预测*

ver = classifier([claim_repr, support_pool, contr_pool, stance_signal])

这样模型不只是"看证据说了什么"，而是"看证据整体倾向是支持还是反驳"，和人类 fact-checker 的思维过程一致。



## 模块一：NLI 立场打分

改动量：约 30 行新增代码

改动位置：model_exp_fc5.py 的 forward 函数

主要加两件事：

*# 1. 初始化时加载 NLI 模型（只做一次）*

self.nli_model = AutoModelForSequenceClassification.from_pretrained('cross-encoder/nli-deberta-v3-small')

*# 2. forward 里，对每个句子调用 NLI*

*# 原来：*

total_weights = claim_scores + doc_scores + content_scores - red_scores

*# 改后：*

for each_sentence:

​    nli_output = self.nli_model(claim, sentence)  *# → [entail, contr, neutral]*

​    stance_score = nli_output['contr'] - nli_output['entail']  *# 矛盾减分，蕴含加分*

​    total_weights = claim_scores + doc_scores + content_scores - red_scores + stance_score

就这么多，逻辑很直接。

------

## 模块二：证据间矛盾检测

改动量：约 20 行新增代码

改动位置：forward 函数里，选出证据之后

在证据选出之后、计算最终证据质量之前，插一段两两比较：

*# 证据选出后*

selected_evidences = [...]

*# 新增：两两检测矛盾*

contradiction_penalty = 0.0

for i, evi_i in enumerate(selected_evidences):

​    for j, evi_j in enumerate(selected_evidences):

​        if i >= j: continue

​        nli_result = self.nli_model(evi_i, evi_j)  *# evi_i → evi_j*

​        if nli_result == CONTRADICTION:

​            contradiction_penalty += 0.5  *# 矛盾惩罚*

*# 最终证据得分扣掉惩罚*

final_evidence_score -= lambda_ * contradiction_penalty

就是两层循环 + NLI 调用，没有新概念。

------

## 模块三：立场聚合做分类

改动量：约 20 行改动 + 一个小结构重组

改动位置：forward 函数末尾的 veracity prediction 部分

原来：

*# 所有证据一股脑池化*

doc_sent_repr = torch.vstack(selected_sent_repr) 

pool_sent_repr = torch.max(doc_sent_repr, dim=0, keepdim=True)[0]

rich_repr = torch.cat([claim_repr, pool_sent_repr, pool_src_repr], dim=-1)

ver = self.classifier3(rich_repr)

改后：

*# 按立场分桶池化*

support_pool = []    *# 强支持的证据*

contr_pool  = []    *# 反驳的证据*

neutral_pool = []   *# 中立的证据*

for evi_repr, stance in zip(selected_sent_repr, stance_labels):

​    if stance == ENTAILMENT: support_pool.append(evi_repr)

​    elif stance == CONTRADICTION: contr_pool.append(evi_repr)

​    else: neutral_pool.append(evi_repr)

*# 每个桶单独池化，再拼起来*

rich_repr = torch.cat([

​    claim_repr, 

​    torch.mean(support_pool, dim=0) if support_pool else zero,

​    torch.mean(contr_pool, dim=0) if contr_pool else zero,

​    torch.mean(neutral_pool, dim=0) if neutral_pool else zero,

], dim=-1)

ver = self.classifier3(rich_repr)

本质就是：原来一股脑平均 → 现在按立场分桶再分别平均。

------

## 总体评估

| 模块                 | 新增行数   | 改动难度 | 侵入性                    |
| :------------------- | :--------- | :------- | :------------------------ |
| 模块一：NLI 立场打分 | ~30 行     | 低       | 只需在 `forward` 里加调用 |
| 模块二：矛盾检测     | ~20 行     | 低       | 纯插入式，不改原有逻辑    |
| 模块三：立场聚合     | ~20 行改动 | 低       | 改池化逻辑，但接口不变    |

加起来约 70 行代码改动，而且都是 `forward` 函数内的插入式修改，不涉及训练循环、数据加载、loss 计算的任何改动。

最大的工程量其实是 NLI 模型的推理开销（每条 claim 要对多条候选句子跑 NLI），但这个可以用批量推理优化，不算代码复杂度。