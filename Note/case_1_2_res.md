Now I have a very comprehensive understanding of both runs. Let me compile the analysis.

The key differences between the two runs:

2026-05-23 run (modified):

- Val best: epoch #5, macro F1 = 0.254765
- Test: P=0.279776, R=0.279776, micF=0.279776, macF=0.264557
- Sent F1: P_sent=0.267452, R_sent=0.426091, macF_sent=0.299204
- ROUGE-F1: 16.17
- Training time: 10:33:00
- Model saved: epoch4

2026-05-22 run (original/reproduced):

- Val best: epoch #7, macro F1 = 0.270637
- Test: P=0.256595, R=0.256595, micF=0.256595, macF=0.248036
- Sent F1: P_sent=0.260887, R_sent=0.374235, macF_sent=0.273273
- ROUGE-F1: 16.31
- Training time: 8

:52:38

- Model saved: epoch6

Looking at the code changes, the modified version introduced NLI-based modules using DeBERTa models—one for stance-aware evidence selection that penalizes contradictions, and another for detecting inter-contradictions between selected evidence. The key modification appears to be in how stance scores are computed and applied during the forward pass.

The modifications changed the evidence selection mechanism from a straightforward attention-based approach to one that incorporates NLI stance signals and penalizes contradictions between selected evidence, which affected which sentences got selected as explanations.

Looking at the performance metrics, the modified version achieved higher micro F1 (0.2798 vs 0.2566) and macro F1 (0.2646 vs 0.2480) on test data, suggesting the NLI-based weighting helped the model better handle class imbalance across the six veracity labels. However, the training time increased significantly (10h33m vs 8h52m), likely due to the computational overhead of running NLI inference, and there's a slight drop in ROUGE scores, indicating the explanations themselves may have shifted in content or structure.

The sentence-level metrics reveal an interesting tradeoff: recall improved substantially (0.4261 vs 0.3742) but precision dropped (0.2675 vs 0.2609), suggesting the model is now retrieving more relevant sentences but with lower selectivity. The training progression also changed—the original converged at epoch 7, while the modified version peaked earlier at epoch 5 with less improvement overall, which could indicate the NLI weighting accelerated early learning but might be causing some instability later. Looking at the doc-level performance, there's a slight improvement in micro F1 from 0.2622 to 0.2601, though macro F1 remained stable at 0.2621. The changes to the code introduce NLI-based reasoning through stance scoring and contradiction detection, which shifts how evidence gets selected and aggregated—boosting recall on sentence-level metrics but somewhat degrading precision and overall explanation quality, suggesting the model is picking up more noise alongside the genuine signals.

Now I have a comprehensive picture of both runs. Here is a detailed analysis of the differences.

------

## 改动前后对比分析

### 一、代码层面的核心改动

通过阅读 `model_exp_fc5.py`，你的修改为模型引入了 三个 NLI（自然语言推理）模块，使用 `nli-deberta-v3-small` 作为冻结的推理引擎：

| 模块                                     | 方法                           | 作用                                                         |
| :--------------------------------------- | :----------------------------- | :----------------------------------------------------------- |
| NLI Stance Scoring                       | `_nli_stance_scores()`         | 对每个候选句子计算与 claim 的 NLI 立场：entailment / contradiction / neutral |
| 证据间矛盾检测                           | `_nli_contradiction_penalty()` | 在选中证据之间批量计算两两矛盾概率，对矛盾证据施加 0.3 倍惩罚 |
| 立场感知聚合（Stance-aware Aggregation） | 前向传播中的 bucket pooling    | 将证据按 entail/contr/neutral 分桶，分别做 max-pooling 后拼接，并在最终表示中加入 `(n_support - n_contr)` 立场信号向量 |

原始代码仅使用 claim 相关性（claim-att）、文档相关性（doc-att）和内容分数（content-att）来选择证据。修改后在 `total_weights` 中加入了 NLI 立场分数：

model_exp_fc5.pyLines 642-665

nli_stance_mod = nli_stance_mod_all[_doc_offset[_doc_idx] : ...]

...

total_weights = total_weights + nli_stance_mod

并在最终预测时将证据按立场分桶：

model_exp_fc5.pyLines 760-784

for idx, (rep, label) in enumerate(zip(selected_sent_repr, claim_stance_labels)):

​    if label == 0:       *# entailment*

​        support_pool = torch.max(support_pool, rep.unsqueeze(0))

​    elif label == 1:     *# contradiction*

​        contr_pool = torch.max(contr_pool, rep.unsqueeze(0))

​    else:

​        neutral_pool = torch.max(neutral_pool, rep.unsqueeze(0))

stance_signal = torch.tensor([[n_support - n_contr]], ...)

rich_repr = torch.cat([..., stance_signal], dim=-1)

------

### 二、训练过程对比

| 指标                | 原始（5/22 复现）    | 修改后（5/23）       | 变化             |
| :------------------ | :------------------- | :------------------- | :--------------- |
| 总训练时长          | 8h 52m 38s           | 10h 33m 00s          | +1h 40m（+19%）  |
| Val 最佳 Macro F1   | 0.270637（epoch #7） | 0.254765（epoch #5） | -0.0159（-5.9%） |
| Val 最佳 epoch      | 7                    | 5                    | 提前收敛         |
| Epoch 1 时的 Val F1 | 0.174963             | 0.190393             | +0.0154          |

NLI 模块带来了显著的计算开销 —— 每一步前向传播中，每次循环（batch 中每个 claim × TOP_N_DOC=15 个候选文档 × 每文档句子）都需要调用 DeBERTa 做 NLI 推理，导致每个 epoch 的时间大幅增加（从约 1h/epoch 增加到约 1.3h/epoch）。

------

### 三、最终测试集结果对比

| 指标              | 原始（5/22） | 修改后（5/23） | 变化              |
| :---------------- | :----------- | :------------- | :---------------- |
| Veracity Accuracy | 25.66%       | 27.98%         | +2.32%            |
| Veracity Micro F1 | 0.2566       | 0.2798         | +0.0232（+9.0%）  |
| Veracity Macro F1 | 0.2480       | 0.2646         | +0.0166（+6.7%）  |
| ROUGE-1 F         | 16.31        | 16.17          | -0.14             |
| ROUGE-2 F         | 3.41         | 3.33           | -0.08             |
| ROUGE-L F         | 12.42        | 12.31          | -0.11             |
| Sent Precision    | 0.2609       | 0.2675         | +0.0066           |
| Sent Recall       | 0.3742       | 0.4261         | +0.0519（+13.9%） |
| Sent Macro F1     | 0.2733       | 0.2992         | +0.0259（+9.5%）  |
| Doc Micro F1      | 0.2622       | 0.2601         | -0.0021           |
| Doc Macro F1      | 0.2621       | 0.2601         | -0.0020           |

------

### 四、关键发现与结论

#### 1. 立场感知机制有效提升了真实性判断能力

修改后在 准确性（+2.3%）、Micro F1（+9%）、Macro F1（+6.7%） 上全面提升。这说明让模型感知"哪些证据支持 claim、哪些与 claim 矛盾"对分类任务有帮助。将 entailment 和 contradiction 的池化表示分开、加入立场差信号 `(n_support - n_contr)`，让分类器能更好地区分不同类型的证据组合。

#### 2. 句子召回率大幅提升，但精确率牺牲有限

Sent Recall 从 0.374 提升到 0.426（+13.9%），Sent Macro F1 从 0.273 提升到 0.299（+9.5%）。这说明 NLI stance 信号帮助模型找到了更多相关证据句子（recall↑），虽然 Precision 基本持平，但整体句子选择质量提升。

#### 3. ROUGE 分数轻微下降

所有 ROUGE 指标（R-1/R-2/R-L 的 F/P/R）均略有下降。这说明虽然选到了更多相关句子，但选出的句子生成的解释文本与参考答案的字面重叠略有降低。可能原因：加入了矛盾的证据句子后，生成或选择的解释内容略有变化，与参考答案的字面匹配度受影响。

#### 4. 文档选择几乎不受影响

Doc Micro/Macro F1 基本不变（-0.002），说明 NLI 模块主要影响句子级别的选择，对 TOP_N_DOC 的文档排序选择几乎没有改变。

#### 5. 训练不稳定增加，过拟合风险上升

原始运行在 epoch 7 才达到最佳（持续改进），修改后在 epoch 5 就触顶，之后两个 epoch 无法超越，导致最终保存的是 epoch 4 的模型（而非 epoch 5）。NLI 信号的引入可能增加了优化曲面的复杂性，导致更早陷入局部最优。Val Macro F1 从 0.270 下降到 0.255，说明在当前超参数（learning_rate=1e-5, temperature=8, K=2 等）下，NLI 模块的引入反而让验证集表现变差。

#### 6. 矛盾惩罚机制的实际效果存疑

代码中 `contradiction_penalty * 0.3` 作用于的是 "doc-level 的 rich_repr"，而非直接作用于句子选择的损失函数中，因此其对训练梯度的实际影响有限，可能需要将矛盾惩罚更直接地融入 `evi_loss` 或 `total_weights` 中。

------

### 五、改进建议

1. 调低学习率或减少 warmup：NLI 模块增加了模型复杂度，可以尝试将学习率降到 5e-6 或增加 warmup steps，让模型更平稳地适应 NLI 信号。
2. 增大矛盾惩罚系数：当前 `* 0.3` 可能过小，建议尝试 0.5~1.0，或将矛盾惩罚直接加到 `total_weights` 上。
3. 延迟 NLI 模块接入：前 2-3 个 epoch 先用原始注意力训练，再用 NLI 信号微调，避免早期被噪声误导。
4. 平衡 Precision 与 Recall：当前 Recall 大幅提升但 Precision 持平，建议增加对 Precision 的惩罚（如在 `sent_criterion` 中调整正负样本权重）。