# Checkpoints, Pretrained Models, and Data Assets

Weights and datasets are deliberately excluded from the code repository. They are distributed through the Hugging Face mirrors and original Baidu Netdisk links below.

## Release Links

| Asset | Status | Link |
|---|---|---|
| UniMoFlow checkpoint | released | [Hugging Face](https://huggingface.co/YLpanda/UniMoFlow/tree/main/checkpoints/unimoflow) / [Baidu bundle](https://pan.baidu.com/s/1FT7uGIhXzmHsaVIkc8-TuQ) (code: `wpun`) |
| HRVAE / causal VAE checkpoint | released | [Hugging Face](https://huggingface.co/YLpanda/UniMoFlow/tree/main/checkpoints/vae) / [Baidu bundle](https://pan.baidu.com/s/1FT7uGIhXzmHsaVIkc8-TuQ) (code: `wpun`) |
| Text-motion evaluator checkpoint | external | [official SnapMoGen evaluator](https://github.com/snap-research/SnapMoGen#12-models-and-dependencies) ([download script](https://github.com/snap-research/SnapMoGen/blob/main/prepare/download_evaluators.sh)) |
| Omni-MoEdit synthetic edit data | released | [Hugging Face](https://huggingface.co/datasets/YLpanda/Omni-MoEdit) / [Baidu archive](https://pan.baidu.com/s/1U7aOf-z9cjHXogDayprQyA) (code: `uupk`) |
| Base text-to-motion DiT for data synthesis | released | [Hugging Face](https://huggingface.co/YLpanda/UniMoFlow/tree/main/checkpoints/base_dit) / [Baidu bundle](https://pan.baidu.com/s/1FT7uGIhXzmHsaVIkc8-TuQ) (code: `wpun`) |
| SnapMoGen base dataset | external | [official data](https://huggingface.co/datasets/Ericguo5513/SnapMoGen) |
| uMT5 text encoder assets | external | [google/umt5-xxl](https://huggingface.co/google/umt5-xxl) |
| Qwen3-8B for edit-text generation | external | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) |
| Evaluator T5 tokenizer/encoder | external | [google/t5-v1_1-base](https://huggingface.co/google/t5-v1_1-base) |

## Expected Local Layout

All models trained specifically for this project live under `checkpoints/`.
The `pretrained/` directory is reserved for external model dependencies.

Create or edit the following paths before running training, inference, or data synthesis:

| Component | Expected path | Approx. size | Notes |
|---|---|---:|---|
| UniMoFlow checkpoint | `checkpoints/unimoflow/net_best_fid.tar` | 546 MiB | Project-trained checkpoint |
| HRVAE / causal VAE checkpoint | `checkpoints/vae/net_best_mpjpe.tar` | 163 MiB | Encodes motions into 32-D latent tokens |
| Base motion DiT | `checkpoints/base_dit/net_best_fid.tar` | 1.41 GiB | Project-trained model used by Omni-MoEdit synthesis |
| uMT5-XXL BF16 encoder | `pretrained/umt5-xxl/models_t5_umt5-xxl-enc-bf16.pth` | 10.6 GiB | Text encoder artifact used by UniMoFlow |
| uMT5-XXL tokenizer | `pretrained/umt5-xxl/tokenizer/` | varies | `google/umt5-xxl` tokenizer files |
| Text-motion evaluator | `pretrained/evaluator/net_best_top1.tar` | 37.6 MiB | Official SnapMoGen evaluation/filtering checkpoint |
| Evaluator text encoder | `pretrained/t5-v1_1-base/` | varies | `google/t5-v1_1-base` |
| Qwen3-8B | `pretrained/Qwen3-8B/` | varies | Used to generate edit commands, target captions, reverse instructions, and auxiliary annotations |

Download the project-trained checkpoints from [Hugging Face](https://huggingface.co/YLpanda/UniMoFlow), or obtain the original bundle from [Baidu Netdisk](https://pan.baidu.com/s/1FT7uGIhXzmHsaVIkc8-TuQ) using access code `wpun`. After downloading or extracting, the repository should contain:

```text
checkpoints/
  unimoflow/net_best_fid.tar
  vae/net_best_mpjpe.tar
  base_dit/net_best_fid.tar
```

## Hugging Face Downloads

The public mirrors do not require a Baidu account. Run from the UniMoFlow code repository root:

```bash
pip install -U huggingface_hub
hf download YLpanda/UniMoFlow --include "checkpoints/**" --local-dir .
hf download YLpanda/Omni-MoEdit --repo-type dataset --local-dir data/Omni-MoEdit-download
```

For generation/editing only, the UniMoFlow and VAE checkpoints suffice; Base DiT is needed for the synthesis pipeline. Native and SAFE share the same UniMoFlow checkpoint.

SHA-256 manifests are available for the [checkpoints](https://huggingface.co/YLpanda/UniMoFlow/blob/main/SHA256SUMS.txt) and [data archive](https://huggingface.co/datasets/YLpanda/Omni-MoEdit/blob/main/SHA256SUMS.txt). The data ZIP expands to `omni_moedit_final_and_filtered/` with `datasets/`, `edit_latents_refilter/`, and `decoded_motions/` subfolders. Configure the extracted paths and appropriate accepted-record split indices for your local setup; archived absolute paths may need adjustment. The archive also retains candidate/rejected records, which should not be treated as accepted training examples.

## Example External Downloads

```bash
pip install -U "huggingface_hub[cli]"

hf download Qwen/Qwen3-8B --local-dir pretrained/Qwen3-8B
hf download google/t5-v1_1-base --local-dir pretrained/t5-v1_1-base
hf download google/umt5-xxl \
  --include "tokenizer*" "spiece.model" "special_tokens_map.json" \
  --local-dir pretrained/umt5-xxl/tokenizer
hf download Ericguo5513/SnapMoGen \
  --repo-type dataset \
  --local-dir data/SnapMoGen
```

The UniMoFlow checkpoint, VAE checkpoint, and Base DiT are project-trained weights distributed through the mirrors above and belong under `checkpoints/`. The evaluator and language encoders are dependencies under `pretrained/`. Download Omni-MoEdit from [Hugging Face](https://huggingface.co/datasets/YLpanda/Omni-MoEdit) or [Baidu Netdisk](https://pan.baidu.com/s/1U7aOf-z9cjHXogDayprQyA) using access code `uupk`, then place the extracted data under `data/` and update your configured paths.

## Official SnapMoGen Evaluator

UniMoFlow uses the **official SnapMoGen text-motion evaluator** for evaluation and automatic filtering. This is an upstream dependency, not an additional evaluator trained or awaiting release by UniMoFlow.

- Official repository: [snap-research/SnapMoGen](https://github.com/snap-research/SnapMoGen).
- Official instructions: [Models and Dependencies](https://github.com/snap-research/SnapMoGen#12-models-and-dependencies).
- Official download script: [`prepare/download_evaluators.sh`](https://github.com/snap-research/SnapMoGen/blob/main/prepare/download_evaluators.sh).
- SnapMoGen evaluator archive linked by that script: [Google Drive](https://drive.google.com/file/d/1PfK_X_LuWz5rEZ__SXdUrZr-gxUbgUqc/view).

Download the **SnapMoGen** evaluator archive, rather than the HumanML3D evaluator archive. Extract it and place the matching `net_best_top1.tar` checkpoint at `pretrained/evaluator/net_best_top1.tar`, or update the evaluator checkpoint path in your configuration. Use the supplied `configs/evaluator.yaml` and obtain its T5 v1.1 Base dependency from the official Google release linked above. Upstream license terms and notices continue to apply.

## SnapMoGen Base Data

Omni-MoEdit is synthesized from the SnapMoGen split structure, captions, and motions. Download SnapMoGen from its [official Hugging Face dataset](https://huggingface.co/datasets/Ericguo5513/SnapMoGen) and follow the preprocessing instructions in the [official SnapMoGen repository](https://github.com/snap-research/SnapMoGen). The project page is available at <https://snap-research.github.io/SnapMoGen/>.

The released Omni-MoEdit files do not transfer ownership of SnapMoGen. Users must obtain and use the base dataset under its own terms.
