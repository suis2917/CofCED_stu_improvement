# 面向虚假新闻检测的立场感知证据检索改进

本项目基于暨南大学杨志伟老师的 CofCED 项目进行复现与改进，原项目地址：[Nicozwy/CofCED.git](https://github.com/Nicozwy/CofCED.git)。感谢原作者提供的研究基础与开源实现。

本项目基于 CofCED（Coarse-to-fine Cascaded Evidence-Distillation Network）进行复现与改进，任务是：在给定待核查声明（claim）和相关新闻报道（reports）的情况下，选择证据并预测声明真实性标签。

本仓库重点记录两类改动：候选报道检索优化，以及基于 NLI 的证据句立场建模。

## 主要改动

### Case1: Claim-aware Report Retrieval + Snippet Denoising

原始流程中，每条 claim 会直接输入多篇 raw reports，候选文档中可能包含较多无关内容。Case1 在数据加载阶段加入前置筛选：

- 使用 `sentence-transformers` 计算 claim 与 report 的语义相似度；
- 对长 report 先做 snippet denoising，只抽取与 claim 关键词重合较高的片段；
- 按相似度重排 reports，并保留 top-k 候选文档。

相关代码：

- `CofCED-main/Codes/helpers/reader5.py`
  - `_extract_claim_relevant_snippets`
  - `rank_reports_by_similarity`
  - `precompute_ranking_cache`

### Case2: NLI Stance-aware Evidence Selection and Aggregation

原始证据句选择主要依赖 claim relevance、document salience、content score 和 redundancy。Case2 引入 NLI 立场信号，让模型区分证据句与 claim 之间的关系：

- entailment：支持 claim；
- contradiction：反驳 claim；
- neutral：中立或弱相关。

当前实现中，NLI stance score 会加入证据句选择分数，使模型更关注具有明确立场的证据。随后，在 evidence aggregation 阶段，将已选证据按 support / contradiction / neutral 分桶池化，再送入最终分类器。

相关代码：

- `CofCED-main/Codes/model/model_exp_fc5.py`
  - `_nli_stance_scores`
  - `_nli_contradiction_penalty`
  - stance-aware pooling

## 实验结果概览

三组实验分别为原始复现、完整改动和消融实验。测试集上的主要结果如下：

| 实验 | Test Macro F1 | Test Sent Macro F1 | ROUGE-1 F |
|---|---:|---:|---:|
| 05-22 原始复现 | 0.2480 | 0.2733 | 16.31 |
| 06-03 消融实验 | 0.2580 | 0.2717 | 15.46 |
| 06-02 完整改动 | 0.2646 | 0.2992 | 16.17 |

完整改动在测试集上提升了最终分类 Macro F1 和句子级证据抽取 F1，说明 NLI 立场信号和证据聚合改动对模型有一定帮助。

但结果也显示：

- 验证集表现不稳定，完整改动的验证集 Macro F1 低于原始复现；
- DocF1 基本仍在 0.26-0.27 左右，文档级证据选择仍是主要瓶颈；
- ROUGE 没有同步提升，说明证据选择和分类提升不一定带来解释文本字面重合度提升。

因此，本项目更适合作为一次阶段性改进：验证了立场感知证据建模的有效性，同时也暴露出文档检索和泛化稳定性仍需进一步优化。

## 主要资料

- `case1.md`：候选 report 检索与 snippet 去噪方案
- `case2.md`：NLI 立场建模方案
- `case_1_2_res.md`：原始复现与完整改动结果对比
- `消融实验结果.md`：消融实验结果
- `最终成果总结.md`：整体实验分析与结论
- `pre_参考演讲稿.md`：汇报演讲稿

## 说明

本项目是在课程/阶段性研究场景下完成的复现与改进。当前实验主要基于单次训练结果，后续还需要补充多随机种子实验、更细粒度消融实验，以及对文档级检索模块的进一步优化。
