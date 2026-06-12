# 《面向虚假新闻检测的立场感知证据检索改进》Pre 参考演讲稿

先说明一下，我自认为可能有很多隐藏的代码问题，改动可能只是我认为的完成了，可能有很多隐藏的代码问题没解决

| 项目阶段       | 是否有改动     | 对应改动                                                     |
| -------------- | -------------- | ------------------------------------------------------------ |
| 数据输入       | 有             | **Case1：Claim-aware Report Retrieval + Snippet Denoising**  |
| 编码           | 基本没有直接改 | 仍然主要用 DistilBERT 表示 claim 和句子                      |
| Coarse 阶段    | 有             | **Case1：对 reports 先做语义排序，筛出更相关的 top-k reports** |
| Fine 阶段      | 有             | **Case2：加入 NLI stance score，影响证据句打分**             |
| 最终真假分类   | 有             | **Case2：stance-aware pooling，把支持/反驳/中立证据分开聚合** |
| 多任务联合训练 | 基本没有直接改 | `cla_loss / doc_loss / evi_loss` 和 `get_dynamicWA()` 主体机制仍保留 |
| 验证与保存     | 没有改         | 仍然按 val macro-F1 保存最佳模型                             |

## 第 1 页：标题页

各位老师、同学大家好，我们小组汇报的题目是《面向虚假新闻检测的立场感知证据检索改进》。我们的工作主要围绕 CofCED 这篇可解释虚假新闻检测方法展开，一方面复现原始模型，另一方面从信息检索的角度对它的证据检索过程做改进。

简单来说，我们关注的不只是模型能不能判断一条新闻是真是假，还关注它判断时依赖的证据是否更合理、更可解释。

## 第 2 页：目录

本次汇报分为五个部分。第一部分介绍背景问题，说明为什么虚假新闻检测需要证据；第二部分介绍我们的两个改进方案；第三部分展示实验结果；第四部分分析这些结果背后的原因；最后简单说明小组分工。

## 第 4 页：Background Question

我先讲一下我对CofCED原始项目的理解吧

我们的问题起点是：虚假新闻检测为什么不能只做一个普通分类任务？

在实际事实核查场景中，如果模型只输出 true 或 false，其实很难让人信服。我们还需要知道模型依据了哪些报道、哪些句子。所以这个任务天然和信息检索有关，因为模型需要先检索证据，再基于证据做判断。

## 第 4 页：CofCED 的复现

这一页展示的是 CofCED 的基本流程。它不是直接把 claim 送进分类器，而是先构建一条证据链。

具体来说，每条样本包含 claim、六分类真假标签、人工解释，以及多篇 raw reports；每篇 report 内部还有句子级 evidence 标注，用来监督证据句选择。模型先用 DistilBERT 对 claim 和 report 句子编码，然后按 CofCED 的 coarse-to-fine 思路做证据蒸馏：coarse 阶段先对 reports 做文档级排序，选出 top 文档；fine 阶段再在这些文档内部对句子打分，综合 claim relevance、document salience、content score 和 redundancy 等因素筛出证据句。最后，模型把 claim 表示、证据句表示和粗筛后的文档表示拼接起来，给classifier模型，输出 LIAR-RAW 的六类真实性标签。

我们这次的改动主要插在两个位置。第一个改动对应 report selection 之前，也就是 raw reports 进入模型前：我们先做 claim-aware report retrieval 和 snippet denoising，让输入的候选报道更干净。第二个改动对应 sentence selection 和 evidence aggregation 阶段：我们加入 NLI 立场判断，让模型不只看句子和 claim 是否相关，还能区分它是在支持、反驳，还是中立。
这里我会在接下来的ppt把这两个改动说清楚

所以，CofCED 原本的流程是合理的，我们的工作是在这条证据链上做增强：前面减少噪声，后面增强立场理解。

## 第 5 页：针对 CofCED 两类问题分别改进

这一页是我们整个项目的核心问题定义。|
![image-20260612000413517](C:\Users\zyy\AppData\Roaming\Typora\typora-user-images\image-20260612000413517.png)

左边对应第一个瓶颈：候选 reports 噪声较大。我们从 docF1 观察到，模型在文档级证据选择上 precision 很低，说明它能捞到一些有用报道，但也会混入很多无关报道。所以我们提出 case1：先做 claim-aware report retrieval 和 snippet denoising，把输入端候选文档变干净。

右边对应第二个瓶颈：证据句缺少立场判断。原模型比较擅长找“相关句子”，但相关不等于能证明真假。所以我们提出 case2：引入 NLI stance scoring，让模型区分 support、contradict 和 neutral。具体什么意思，下面再给例子

## 第 6 页：Proposed Solution

接下来进入方法部分。我们的改进在它原有两阶段证据选择的基础上做增强。

整体思路可以概括为两句话：第一，先把候选 report 选得更干净；第二，再把候选 evidence sentence 的语义立场看得更清楚。

## 第 7 页：Case1 改进候选 report 输入质量

![image-20260612000413517](C:\Users\zyy\AppData\Roaming\Typora\typora-user-images\image-20260612000413517.png)

这一页介绍 case1，也就是改进 CofCED 的候选 report 输入质量。

三组实验的 docF1 基本都在 0.26 到 0.27 左右，说明文档级证据选择仍然是模型瓶颈。模型能召回一部分相关报道，但文档选择的整体准确性不高。

原始 CofCED 主要依赖模型内部去处理候选 reports，但如果输入一开始就很杂，后续 sentence selection 会受到影响。因此我们在数据加载阶段加入 sentence-transformers，对 claim 和每篇 report 计算语义相似度，然后按相似度重排并保留 top-k reports。

另外，我们还做了 snippet denoising。因为一篇 report 可能很长，里面很多背景内容和 claim 没有直接关系。如果直接用全文算相似度，真正有用的局部证据会被稀释。所以我们先根据 claim 的关键词，从 report 中抽取更相关的片段，再用这些片段代表 report 做 embedding。

这一步的预期作用是：减少低相关文档和长正文噪声，让后续模型读到的材料更聚焦。

## 第 8 页：Case2 改进证据句选择与聚合信号

![image-20260612140013299](C:\Users\zyy\AppData\Roaming\Typora\typora-user-images\image-20260612140013299.png)

这一页介绍 case2，也就是引入 NLI 立场感知。
原来:total_weights = claim_scores + doc_scores + content_scores - red_scores(其中 `red_scores` 更偏向处理重复信息，也就是 novelty/redundancy，不是判断两个证据在逻辑上是否互相矛盾。)

total_weights = total_weights + nli_stance_mod
pre_prob = sigmoid(total_weights)

nli_stance_mod = contr_prob - entail_prob
![image-20260612011620035](C:\Users\zyy\AppData\Roaming\Typora\typora-user-images\image-20260612011620035.png)

```
证据句分数 =
claim 相关性
+ document 显著性
+ content 内容分数
- redundancy 冗余惩罚
+ NLI 立场分数（加到原有的claim得分上）
```

当前实现中使用 contradiction 与 entailment 的差值作为立场调制信号，目的是让模型感知证据方向。但这个设计还比较初步，后续可以进一步改成“支持和反驳都视为强证据，中立视为弱证据”的形式。

原始证据句选择主要依赖 claim relevance、doc relevance、content score 和 redundancy score，本质上还是相关性排序。但事实核查不是只看“相关不相关”，还要看“支持还是反驳”。

所以我们引入 NLI 模型，对 claim 和候选句子判断 entailment、contradiction、neutral 三类关系。这个 NLI stance score 被加入到句子选择分数中，使模型更倾向于选择真正有验证价值的句子。

在证据聚合阶段，我们还把证据按照 support、contradict、neutral 分桶池化，并加入证据间矛盾惩罚。这样最终分类器不只是看到一堆证据表示，还能看到证据集合整体的立场结构。

未完成完全的功能(没有解决的很好)：
已选证据句数量是不固定的，取决于每篇文档内句子的得分和阈值。为了避免计算量过大，我在矛盾检测时只取最多前 20 个证据句，两两组合最多 190 对。虽然组合数量仍然是 O(n²)，但实现时不是逐对调用 NLI，而是把所有句子对打包成一个 batch，一次性进行 DeBERTa 推理，从而降低重复调用开销。
两两检测的是“已选证据”，但已选证据本身可能已经有噪声
证据之间矛盾不一定是坏事但本质上它仍然是两两组合。只是你用 batch 推理减少了调用次数，不代表计算量消失了。所以不能说“计算开销很小”，只能说：控制了额外开销

除了 claim-sentence 的 NLI 立场打分外，我们还尝试对已选证据之间做 NLI 检测，希望捕捉证据集合内部的冲突关系。不过这一部分目前更偏探索性：它虽然通过 max_sents 和 batch 推理控制了计算量，但对训练目标的约束还不够直接，而且证据冲突本身在事实核查中不一定总是负面。因此在本次汇报中，我们主要强调 NLI stance score 对证据句排序和立场聚合的作用，证据间 contradiction penalty 作为后续可改进方向。

原来更像是：

```
rich_repr = [
    claim_repr,
    pool_sent_repr,
    pool_src_repr
]
```

现在变成：

```
rich_repr = [
    claim_repr,
    pool_sent_repr,
    pool_src_repr,
    support_pool,
    contr_pool,
    neutral_pool,
    stance_signal（支持-反驳）
]
```

原因：为了配合分类改动如果直接统一池化，模型看到的是一个混合后的整体向量。这个向量里可能包含支持信号，也包含反驳信号，但这些信号被揉在一起，分类器不容易分辨
stance-aware pooling 理论上能让分类器更好地利用证据的支持/反驳结构；从实验结果看，完整改进确实提升了测试集分类表现，但还需要进一步消融实验才能单独证明这个模块的独立贡献。

## 第 9 页：方法创新点总结

之前讲的比较清楚了，时间问题这里不再赘述

## 第 10 页：Experiment Result

下面进入实验结果部分。我们主要对比三组实验：原始复现、完整改进和消融实验。

后面的结果会分成 baseline、full improved、ablation 三部分展示，然后再做横向分析。

## 第 11 页：实验结果概览

后面有图表更直观的分析，这里时间问题直接掠过

## 第 12 页：实验一 CofCED baseline 复现



## 第 13 页：实验二 Full Improved 完整改动

这一页展示完整改动与 baseline 的对比。

可以看到，完整改进后 Test Macro F1 从 0.2480 提升到 0.2646，Test Sent F1 从 0.2733 提升到 0.2992，Sent Recall 从 0.3742 提升到 0.4261。这说明完整改动确实让模型在测试集上找到了更多有效证据，并且带动最终真假分类提升。

但是它不是全面提升。Val Best Macro F1 从 0.2706 降到 0.2548，ROUGE-1 F 也从 16.31 略降到 16.17。此外训练时间从 8 小时 52 分增加到 10 小时 33 分，主要原因是 NLI 模块带来了额外推理开销。

所以这一页的结论是：完整改进在测试集分类和证据抽取上有效，但泛化稳定性和计算成本仍然是问题。

## 第 14 页：实验三 Ablation 消融实验

这一页是消融实验结果。

消融实验的 Val Best Macro F1 达到 0.2712，略高于 baseline 的 0.2706；Val F1_sent 达到 0.3918，比 baseline 的 0.3485 高 0.0433。这说明单独保留某个改动时，在验证集上反而更稳定，尤其对证据句抽取有明显帮助。

但是测试集表现没有完全同步。Ablation 的 Test Macro F1 是 0.2580，介于 baseline 和 full improved 之间；Test Sent F1 是 0.2717，甚至略低于 baseline。

所以消融实验告诉我们：单个模块可能有效，但它在验证集和测试集上的表现不完全一致，说明模块组合和泛化仍需要进一步分析。

## 第 15 页：Experiment Analysis

接下来进入实验分析部分。前面我们已经看到结果不是简单的全面提升，所以这一部分主要回答两个问题：为什么完整改进测试集更好？为什么验证集和 ROUGE 又没有同步提升？

我们的分析重点是证据检索质量、立场信号和模块交互。

## 第 16 页：验证集表现与训练趋势

这一页有三张图，主要看验证集上的变化。

第一张柱状图比较三组实验的最佳验证集 Macro F1。baseline 是 0.2706，full improved 是 0.2548，ablation 是 0.2712。读图可以看到，ablation 在验证集上最高，而 full improved 反而最低。这说明完整加入两个改动后，验证集表现不稳定。

第二张折线图展示不同 epoch 下验证集 Macro F1 的趋势。baseline 后期逐渐上升，在 epoch 7 左右达到最好；full improved 更早到达平台，但最高值较低；ablation 的曲线在中后期上升到 0.2712。这个趋势说明，单个改动可能更容易训练稳定，而完整改动引入了更多信号，优化难度更高。

消融实验在验证集上表现最好，可能说明单个改动更贴合验证集分布；但由于验证集规模有限，指标可能存在一定偶然性或偏高现象，不能直接等同于最终测试集泛化能力最强。

验证集上 ablation 看起来更好，但不能直接说明它最终泛化最好，因为后面测试集结果显示 full improved 的测试收益更高。

## 第 17 页：Baseline 与 Full Improved 测试集对比

这一页的图比较测试集上的分类、证据抽取和 ROUGE。

**在测试集上的规律就比较让人满意**

蓝色柱是 Test Macro F1，橙色柱是 Test Sent Macro F1，红色折线是 ROUGE-1 F。完整改进的 Test Macro F1 最高，为 0.2646；Test Sent Macro F1 也最高，为 0.2992。说明在最终测试集上，完整改进对分类和证据句抽取最有帮助。

但 ROUGE-1 没有同步提升。baseline 是 16.31，full improved 是 16.17，ablation 是 15.46。这说明模型更会找有用证据，不一定更会复现参考解释的字面表达。
`ROUGE-1` 是用来评价**模型生成/抽取出来的解释文本**和**人工参考解释**之间有多少词重合的指标。

![image-20260612153347386](C:\Users\zyy\AppData\Roaming\Typora\typora-user-images\image-20260612153347386.png)

但是这里又说回来了，**ROUGE-1 没有提升也正常** 

因为 ROUGE-1 只看词面重合，不一定能反映证据是否真的有用。有一定参考价值，但是不是说一定有效



## 第 19 页：其余指标分析

这一页表格进一步展示 Accuracy、Sent Precision、Sent Recall、ROUGE 等辅助指标。

| 指标                | 专业解释                                                     | 通俗解释                             |
| ------------------- | ------------------------------------------------------------ | ------------------------------------ |
| Accuracy / Micro F1 | 衡量整体六分类预测正确率；单标签多分类下 Micro F1 基本等价于 Accuracy | 模型整体猜对了多少条 claim           |
| Sent Precision      | 预测为证据句的句子中，有多少是真正证据                       | 模型挑出的证据句有多“干净”           |
| Sent Recall         | 真实证据句中，有多少被模型成功找回                           | 模型有没有漏掉关键证据               |
| Sent Macro F1       | 综合衡量证据句抽取的 Precision 和 Recall                     | 证据句选得准不准、找得全不全的综合分 |
| ROUGE-1 F           | 预测解释与参考解释的单词级重合度                             | 模型解释和人工解释有多少单个词相同   |
| ROUGE-2 F           | 预测解释与参考解释的连续双词片段重合度                       | 连续两个词有没有和参考答案对上       |
| ROUGE-L F           | 基于最长公共子序列，衡量整体表达顺序相似度                   | 模型解释和人工解释整体表达顺序像不像 |

| 指标         | 怎么算                                        | 更关注什么                       |
| ------------ | --------------------------------------------- | -------------------------------- |
| **Micro F1** | 把所有类别的 TP / FP / FN 合在一起算一个总 F1 | 整体预测对了多少，容易受大类影响 |
| **Macro F1** | 先分别算每个类别的 F1，再取平均               | 每个类别是否都表现好，更关注小类 |

这页重点看四类指标：第一是 Accuracy / Micro F1，说明完整改进确实提升了最终分类效果；第二是 Sent Recall，它提升最明显，说明模型找回了更多真实证据句；第三是 Sent Macro F1，说明完整改进在证据抽取综合表现上最好；第四是 ROUGE 指标，它没有同步提升，说明我们的改动主要改善证据选择和分类判断，而不是提升解释文本的字面重合度。

## 第 18 页：实验分析

这一页用表格总结三组实验的核心测试指标。**之前差不多讲完了。**

从分类效果看，full improved 的 Test Macro F1 最高，是 0.2646；ablation 是 0.2580，也比 baseline 的 0.2480 高。这说明改动整体上对真实性分类是有帮助的。

从证据抽取看，full improved 的 Test Sent F1 是 0.2992，明显高于 baseline 的 0.2733；但是 ablation 是 0.2717，没有超过 baseline。这说明完整组合对测试集证据抽取更有效，单独模块的测试集收益不稳定。

从解释生成看，ROUGE-1 F 反而 baseline 最高，full improved 略低，ablation 下降更多。这说明我们的改进更偏向提升分类和证据选择，而不是提升生成解释与参考文本的字面重合。

## 第 20 页：实验总结

这一页是实验总结。

总体来看，full improved 在最终测试集上取得了最好的综合表现。相比 baseline，Test Macro F1 从 0.2480 提升到 0.2646，Test Sent F1 从 0.2733 提升到 0.2992，说明 claim-aware retrieval 和 NLI stance-aware evidence selection 的组合是有效的。

消融实验说明，单个改动在验证集上可能更稳定，尤其 Val F1_sent 很高；但在测试集上，ablation 的分类和证据抽取都不如 full improved。因此，单个模块有价值，但完整组合对最终测试集更有帮助。

不过，我们也不能把结论说得过满。验证集和测试集表现不完全一致，说明两个模块之间可能存在交互影响，后续还需要更细粒度的模块级消融。

## 第 21 页：实验局限性

这两页说明局限性。

出乎意料的是，case1的改动并没有提升docF1

Case1 提升的是“候选文档的相关性”，但 DocF1 衡量的是“文档是否真的包含证据”。相关文档不一定是证据文档，所以指标没有明显提升。

| 可能原因                                            | 通俗解释                                                     |
| --------------------------------------------------- | ------------------------------------------------------------ |
| Case1 改的是“输入候选集”，不是直接改 doc classifier | 你只是先帮模型筛了一批更相关的 reports，但模型内部判断“哪个 report 含证据”的打分机制没有本质变化，所以 DocF1 不一定马上涨 |
| 语义相似度不等于证据性                              | 和 claim 很像的 report 不一定真的包含可验证证据，可能只是主题相关、转述 claim，甚至是噪声报道 |
| snippet 去噪可能误删有效上下文                      | 截取 claim 关键词重合高的片段，能减少长文噪声，但也可能把真正证据所在的上下文切掉 |

首先，目前实验主要是单次训练结果，还没有做多随机种子重复实验，所以结果可能受到随机初始化和训练顺序影响。

其次，消融实验还没有覆盖所有组合。我们现在能说明完整改动有效，也能看到单个模块的一些现象，但还不能精确判断 claim-aware retrieval、snippet denoising、NLI stance score 和 stance-aware pooling 各自贡献多少。

第三，NLI 模块带来了计算开销，训练时间增加。最后，ROUGE 没有明显提升，也说明我们的改进更偏向分类和证据选择能力，对解释文本字面重合度的改善有限。

| 实验           | Doc Micro F1 | Doc Macro F1 | 来源              |
| -------------- | ------------ | ------------ | ----------------- |
| 05-22 原始复现 | 0.2622       | 0.2621       | `case_1_2_res.md` |
| 06-02 完整改动 | 0.2601       | 0.2601       | `case_1_2_res.md` |
| 06-03 消融实验 | 0.2720       | 0.2720       | `消融实验结果.md` |

先说明一下，我自认为可能有很多隐藏的代码问题，改动可能只是我认为的完成了，可能有很多隐藏的代码问题没解决

## 第 22 页：Teamwork

最后进入小组分工部分。

这一部分主要说明每位成员在 idea、实验和材料整理中的贡献。

## 第 23 页：Team Roles

我们小组的分工如下。

## 第 24 页：Thank You

以上就是我们小组的汇报，谢谢老师和同学们的聆听，欢迎大家提问。


