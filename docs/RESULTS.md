# UniMoFlow: results and evaluation protocols

Updated December 3, 2026. These results supplement the [paper](https://arxiv.org/abs/2608.09143). Download links remain available through [Hugging Face and Baidu](../PRETRAINED_MODELS.md).

All shared-space evaluations use the **official frozen [SnapMoGen evaluator](https://github.com/snap-research/SnapMoGen)**. This is not a separately trained UniMoFlow evaluator.

## Reading the metrics

- **TR@k / Match:** target-caption retrieval (32 candidates, Euclidean distance) / cosine text–motion similarity.
- **PosRatio:** fraction of edits whose target-caption cosine similarity improves over the source.
- **Struct:** global source similarity over the first 148 motion channels. Higher values can also result from under-editing.
- **Region:** instruction alignment of the most changed temporal interval; not body-part localization accuracy.
- **Cycle-Con:** reverse-edit recovery gated by forward semantic improvement and nontrivial change.
- **GT / Source R@1 and FID:** reference-based retrieval and embedding-distribution metrics. Source copying can score well, so these are not sufficient tests of editing success.

## Omni-MoEdit editing

The benchmark has 46,911 / 2,895 / 5,835 training / validation / test pairs. Main inference uses ten steps, CFG 4.5, and SAFE drift strength 1. The [project page](https://yilei-hua.github.io/UniMoFlow/#results) reports the full baseline tables.

| Mode | TR@1 | Match | Struct | Region | PosRatio | FID ↓ |
|---|---:|---:|---:|---:|---:|---:|
| SAFE | .6347 | .5861 | .7927 | .3384 | 72.8% | 13.44 |
| Native | .5492 | .5263 | .3725 | .3886 | 54.2% | 13.37 |

The previously displayed SAFE FID 12.45 was from CFG 5. It is replaced with 13.44 to match the CFG-4.5 row; this correction does not describe a new model.

## Reduced capacity

The frozen text encoder is reduced from uMT5-XXL to T5-base (110M). The motion backbone is reduced from nine blocks to eight (125M), retaining its width and FFN configuration; the VAE is counted separately.

| Model | TR@1 | Struct | Region | FID ↓ |
|---|---:|---:|---:|---:|
| Original SAFE | .6351 | .7933 | .3390 | 13.48 |
| Reduced SAFE | .6228 | .9001 | .3235 | 20.16 |
| MotionLab | .4839 | .7000 | .2749 | 26.06 |

This original SAFE row is an independent rerun, and MotionLab is the original benchmark baseline. The reduced model retains a semantic advantage in this comparison, while its high Struct and lower Region suggest conservative edits. Early stopping may also contribute to worse FID; capacity and convergence are not isolated.

## MotionFix adaptation

UniMoFlow is fine-tuned on MotionFix training data and selected by validation loss. Official TMED and MotionLab outputs are sampled in their native representations and converted to SnapMoGen's representation for evaluation on 1,013 test pairs.

| Method | GT R@1 | Source R@1 | FID ↓ |
|---|---:|---:|---:|
| Official TMED | .3771 | .4729 | 11.73 |
| Official MotionLab | .4116 | .5035 | 24.83 |
| UniMoFlow Native | .4600 | .4521 | 37.84 |
| UniMoFlow SAFE | .5005 | .8529 | 37.63 |

Conversion and pretraining differences remain. Copying the source already gives GT R@1 .4561 and FID 6.75. FID differences alone do not establish overfitting. MotionFix lacks the full target captions and reverse instructions needed for our target-text and cycle protocols.

## Blinded human evaluation

Fourteen human raters evaluated 29 cases randomly selected from saved visualization comparisons, ten per rater (140 evaluations). Mean scores use a 1–5 scale.

| Method | Instruction adherence | Naturalness | Unrelated-content preservation | Preference votes |
|---|---:|---:|---:|---:|
| UniMoFlow | 4.21 | 4.14 | 3.96 | 101 |
| MotionLab | 2.96 | 3.06 | 3.25 | 28 |
| TMED | 1.99 | 2.73 | 3.18 | 4 |

There were six ties and one unjudgeable response. UniMoFlow received 101/139 preferences (72.7%, ties included); the participant-cluster bootstrap 95% interval is 59.3–84.9%. Repeated judgments are not independent participants. The study supports the sampled outputs, not the semantic validity of every synthetic training pair.
