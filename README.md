# Qwen-Image-2.1 six-reference edit, seed 0

This panel shows model-generated output from a prototype on vLLM-Omni base
`4a11d2ad952be4e8fded10ae2449cb17b2bd524d`. The left image used explicit
TORCH_SDPA. The right image used the same setting with Ascend FIA for eligible
cached steps. Both ran on one Atlas A2 with two 64 GiB 910B3 NPUs, strict
Ulysses SP2, TP1, BF16 eager, standard Qwen-Image-2.1, batch one, 1024×1024,
40 steps, seed 0 and true CFG scale 1.0.

Prompt: Arrange the main subjects in the reference images into one
illustration on a warm cream background. Keep their distinctive shapes and colors.

Input PNGs from the base revision, in order, under `tests/assets/`:

1. `qwen_image_edit/qwen_image_edit_2511_test2.png`
2. `qwen_image_edit/qwen_image_edit_2511_test1.png`
3. `hunyuan/hunyuan_image_ref.png`
4. `hidream_o1/hidream_o1_baseline.png`
5. `hunyuan/hunyuan_baseline.png`
6. `hunyuan_image3/hunyuan_image_instruct_ref.png`

![Native SDPA and cached FIA over black](six-reference-edit-seed-0.png)

The black and white composite MAEs in [metrics.json](metrics.json) were
computed on the original PNG pair before annotating the panel. The case
illustrates a visible difference on this input. The candidate branch requires
its own hardware validation.
