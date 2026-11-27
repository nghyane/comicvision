# Models

Everything here was verified by loading each graph and running it on a 1351×1920 manga page
(macOS, Core ML). Shapes are from `MLModelDescription` plus the observed tensors. The bundles and charsets live in `models/` (161 MB total,
largest file 62 MB), so the pipeline and its integration test run without extra setup.

## Inventory

| ID | File | Inputs | Outputs |
|----|------|--------|---------|
| m1 | `m1.mlmodelc` | `pixel_values` `[1,3,224,224]` f32 | `encoder_hidden_states` `[1,197,768]` |
| m2 | `m2.mlmodelc` | `encoder_hidden_states` `[1,197,768]` | `cross_k`, `cross_v` `[2,12,197,64]` |
| m3 | `m3.mlmodelc` | `token_id` `[1,1]` i32, `position` `[1]` i32, `cross_k`/`cross_v` `[2,12,197,64]`, four `k/v_cache_*_in` `[1,12,128,64]` f16 | `next_token` i32, `next_token_probability` f16, four cache outputs |
| m5 | `m5.mlmodelc` | `images` `[1,3,640,640]` + `orig_target_sizes` `[1,2]` i32 | `scores` `[1,300,3]`, `boxes` `[1,300,4]` |
| m6 | `m6.mlmodelc` | `images` `[1,3,1024,1024]` | `seg` `[1,1,1024,1024]` |
| m7 | `m7.mlmodelc` | `image` `[1,3,512,512]` f16 RGB, `mask` `[1,1,512,512]` f16 | `output` `[1,3,512,512]` |
| m8 | `m8.mlmodelc` | `x` `[1,3,H,W]` f32, H/W multiples of 32, 32…2048 | `prob_map` `[1,1,H,W]` |
| m9 | `m9.mlmodelc` | `x` `[1,3,48,640]` | `logits` `[1,80,18710]` |
| m11 | `m11.mlmodelc` | `x` `[1,1,64,100]` grayscale | `logits` `[1,100,2589]` |

Charsets:

| File | Lines | Used by | Layout |
|------|-------|---------|--------|
| `m4.txt` | 6 144 | m3 | BPE vocabulary; `[PAD]`=0, `[UNK]`=1, `[CLS]`=2, `[SEP]`=3, `[MASK]`=4 |
| `m10.txt` | 18 708 | m9 | no blank line: class 0 is CTC blank, class `i` → line `i-1` |
| `m12.txt` | 2 588 | m11 | line 0 is `[blank]`; class index equals vocabulary index |

## Per-model notes

### m1 + m2 + m3 — Japanese / CJK autoregressive OCR

- Images are **stretched**, not letterboxed, to 224×224, which is what the exports expect.
  `Tensor.nchw` mirrors that.
- `cross_k` / `cross_v` are stacked for both decoder layers (`[2,12,197,64]`), which is
  why m3 takes them directly instead of two separate tensors.
- Decode: start with `[CLS]=2`, feed the previous token and a 0-based `position`, carry
  the KV cache, stop at `[SEP]=3` or after 128 steps.
- Position 0 predicts the start token again and is skipped; keep `next_token_probability`
  of the emitted steps as the confidence.
- The whole text block (a bubble, several vertical columns included) is one request:
  this is the only engine that reads vertical Japanese.
- This decoder runs in float16 on ANE/GPU. Greedy decoding can pick a different glyph at
  low-probability positions depending on compute units; pin the units if you need
  reproducible output.

### m5 — block detector

- RT-DETR, end-to-end: 300 queries, sigmoid scores per class, no NMS required.
- `orig_target_sizes` must be `[width, height]`; swapping them shifts every box.
- `boxes` are absolute `xy1, xy2` in page pixels.
- Class order verified visually: 0 = speech bubble outline, 1 = text inside a bubble,
  2 = free text (narration, SFX, watermarks).
- The graph occasionally detects page watermarks as free text with scores around 0.5;
  raise `detectionThreshold` if that matters for you.

### m6 — glyph mask

- 1024×1024 binary-ish probability of text strokes (not bubbles, not lines).
- Used for tight OCR crops and as the base of the erase mask (dilate before inpainting).

### m7 — inpainting

- AOT-GAN; metadata names `ogkalu/aot-inpainting`.
- The graph returns a composite: `image * (1 - mask) + generated * mask`, so only pixels
  under the mask change.
- Process in 512×512 tiles with 64-px overlap. `mask > 0.35` is erased; the tile is
  padded with edge pixels at the page borders.

### m8 — line / column mask

- Flexible input, full-resolution output, one vertical bar per vertical text column and
  one horizontal bar per horizontal line. It is **not** a glyph mask.
- **Must run on CPU.** Loading/predicting with `.all` aborts MPSGraph on macOS
  (`expand_dims` with a dynamic axis / "shape for TensorData is not static"). `ModelStore`
  pins it to `.cpuOnly`; a retry is impossible because the failure traps the process.
- In the pipeline it splits CTC lines inside a detected block; the Japanese decoder gets
  the whole block.

### m9 — wide CTC OCR

- SVTR/PP-OCR-style CNN + CTC, 80 timesteps, 18 710 classes.
- Input is 48×640, stretched; prediction is a horizontal line, so vertical Japanese
  columns should not be sent here.
- The output tensor is **already softmaxed**: every timestep row lies in `[0, 1]` and sums
  to 1.0, verified with `.cpuOnly`. `applySoftmax` therefore defaults to `false`; a second
  softmax flattens the argmax probability to ~1e-4 and the confidence filter drops every
  line.
- **Must run on CPU.** With `.all`, the same crop returns a class-index ramp (the argmax
  climbs by one class per timestep) instead of text, and can trap the process. `ModelStore`
  pins it to `.cpuOnly`.

### m11 — Korean CTC OCR

- CRNN (2 BiLSTM layers), 100 timesteps, 2 589 classes, input 64×100 grayscale.
- The charset already contains `[blank]` at index 0, so no offset.
- Like m9, the output is already softmaxed (rows sum to 1.0), so `applySoftmax` is off.
- **Must run on CPU** for the same reason as m9: `.all` returns a class-index ramp.
- Width 100 truncates long lines; split them first with m8 if needed.
