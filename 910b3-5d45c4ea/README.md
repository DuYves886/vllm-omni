# Qwen-Image-2.1 packed gate/up LoRA on Ascend 910B3

The December 1, 2026 image-editing run tested [vLLM-Omni commit 5d45c4ea](https://github.com/vllm-project/vllm-omni/commit/5d45c4eae7c82d83ea1d82bbcbf81d6e060899e4) on one 910B3 for TP1 and two 910B3s for TP2. Within each backend and topology, packed and split LoRA produced identical 512 × 512 RGBA output. The recorded TP2 projection digests also matched the corresponding TP1 row intervals. These results apply to that tested revision.

The run used Qwen-Image-2.1 Base, the [doodle LoRA at cd3fe4d2](https://huggingface.co/ML-Intern-lab/Qwen-Image-2.1-doodle-in-LoRA/tree/cd3fe4d2d568d7224e18d06a732c3b49e55defad), a [synthetic RGB input](reference.png) and the prompt `<doodle> Turn the magenta scribble into a brown leather armchair.` Settings were BF16, eager execution, TORCH_SDPA, 20 steps, true CFG 1 and seed 42.

## Browse the images and results

| Backend and topology | Packed output | Split output | Pixel statistics | All arms and rank records |
| --- | --- | --- | --- | --- |
| Distill TP1 | [PNG](distill-tp1/packed/edit.png) | [PNG](distill-tp1/split/edit.png) | [JSON](distill-tp1/results.json) | [TP1 files](distill-tp1/) |
| Distill TP2 | [PNG](distill-tp2/packed/edit.png) | [PNG](distill-tp2/split/edit.png) | [JSON](distill-tp2/results.json) | [TP2 files](distill-tp2/) |
| PEFT TP1 | [PNG](peft-tp1/tp1/packed/edit.png) | [PNG](peft-tp1/tp1/split/edit.png) | [JSON](peft-tp1/results.json) | [TP1 files](peft-tp1/tp1/) |
| PEFT TP2 | [PNG](peft-tp2/tp2/packed/edit.png) | [PNG](peft-tp2/tp2/split/edit.png) | [JSON](peft-tp2/results.json) | [TP2 files](peft-tp2/tp2/) |

Each PEFT topology includes its base, base after disabling the adapter, and a second activation of each adapter format. The verifier recomputes all six archived pixel comparisons per PEFT topology and the packed/split comparison per Distill topology. Every pixel comparison uses all four RGBA channels. TP1 and TP2 output images are compared within their respective topologies.

## Recheck the weight shards

The 12 rank JSON files retain selected fields from the worker captures for packed and split runs on TP1 rank 0 and TP2 ranks 0 and 1. Each capture covers the gate and up projections in 32 image MLP blocks, named `gate_layer` and `proj` respectively. The rank files contain recorded SHA-256 digests. An independent calculation of those digests from tensor bytes requires the original tensors or another instrumented run.

- **Distill.** The observer hashed the contiguous BF16 bytes of each 6,144-row segment of a projection weight before and after adapter application. A TP1 projection has 12,288 rows and 4,096 columns. Rank 0 owns rows [0, 6144) and rank 1 owns rows [6144, 12288) at TP2. For one key such as `0.gate_layer`, compare each entry in the [TP1 split capture](distill-tp1/split/rank-0.json) with the single digest in the corresponding [TP2 packed rank 0](distill-tp2/packed/rank-0.json) or [rank 1](distill-tp2/packed/rank-1.json) capture. The [original cross-format summary](distill-cross.json) covers 2 ranks × 2 phases × 64 projections = 256 comparisons. The verifier also checks each format against itself across TP sizes, yielding 512 additional comparisons of the same captures.
- **PEFT.** For each projection, LoRA A has shape [32, 4096] on all ranks. B has shape [12288, 32] at TP1 and [6144, 32] at TP2. Compare `a` across TP sizes, then compare `b_segments[rank]` from the [TP1 packed capture](peft-tp1/tp1/packed/rank-0.json) with `b` in the corresponding [TP2 packed rank 0](peft-tp2/tp2/packed/rank-0.json) or [rank 1](peft-tp2/tp2/packed/rank-1.json) capture. Repeating this for both formats reproduces the [original 256 combinations](peft-cross.json) of 2 formats × 2 ranks × 64 projections.

The verifier additionally checks packed/split agreement within a topology, Distill changes after adapter application, and PEFT factor shapes and reference digests. The archived summaries retain loader and wrapper counts from the wider run. The per-rank subset covers the 64 image MLP projections.

## Run locally

With Python 3 and Pillow installed, run [the verifier](verify.py) from this directory. It reads the evidence directly and requires no accelerator or model download.

```sh
python3 verify.py
```

The 17 PNGs and six result JSON files are byte copies from the archived image bundle. The rank JSON files are field extracts from the same run's worker captures.
