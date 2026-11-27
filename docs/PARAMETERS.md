# Parameters and heuristics

Every value here is tunable through `ComicVisionConfiguration` or the relevant component
configuration. These are this project's own defaults, validated against the bundled fixture
and real manga pages. Treat them as starting points, not fixed rules.

Defaults:

| Setting | Default | Code |
|---|---|---|
| block score threshold | 0.35 | `ComicVisionConfiguration.detectionThreshold` |
| contained-text filter | 0.8 | `ComicVisionConfiguration.containmentThreshold` |
| detector NMS | off | `TextBlockDetector.Configuration.nmsIoU = 0` |
| glyph mask threshold | 0.35 | `ComicVisionConfiguration.glyphThreshold` |
| line mask threshold | 0.5 | `ComicVisionConfiguration.lineThreshold` |
| erase-mask dilation | 2 px | `ComicVisionConfiguration.maskDilation` |
| minimum OCR confidence | 0.2 | `ComicVisionConfiguration.minimumConfidence` |
| OCR strategy | `.balanced` | `ComicVisionConfiguration.ocrStrategy` |
| reading direction | inferred | `configuration.readingDirection` |

## 1. Block scores and NMS

`m5` emits 300 queries × 3 classes with sigmoid scores. Classes are 0 = bubble,
1 = text inside a bubble, 2 = free text.

- A query/class pair is kept when `score >= detectionThreshold`; boxes are clamped to the
  page and need both sides > 2 px.
- **No class-agnostic NMS by default.** Suppressing a bubble against the text inside it
  would delete real content. `nmsIoU` exists only as a safety valve for a future/regressed
  export; when set between 0 and 1 it suppresses duplicates **of the same class only**.
- Before OCR, text blocks (classes 1 and 2) are deduplicated by **containment**: the blocks
  are visited largest-area first and a block is dropped when ≥
  `containmentThreshold` (0.8) of its area sits inside a block already kept. RT-DETR can
  return the whole bubble text plus one box per column for the same lettering; without the
  filter the same words are OCR'd and drawn several times. Bubbles (class 0) are never
  filtered, so each text block can still attach to its container. Set the threshold to 0
  to keep every box.
- Results are sorted by score.

Tuning: 0.35 keeps most lettering and occasionally passes watermarks (the test page's
bottom "DL-Raw.Se" line scored ≈0.5). 0.5–0.6 removes most watermarks but starts dropping
small SFX. The detector is the cheapest stage; raise the threshold before anything else.

## 2. Lines → bubbles

`m5` class 0 boxes are containers; class 1 and 2 boxes are the text that gets OCR'd.

1. For each non-bubble block, find the **smallest-area bubble whose rect contains the
   block's centre point**. That bubble becomes the block's `container`.
2. If no bubble contains the centre, `container = nil` and the block stands alone.
3. The m8 line mask only splits CTC input inside a block (3 % crop padding, components
   filtered to ≥ 8×8 px, threshold 0.5). The Japanese m1–m3 decoder receives the whole
   block, because it expects several vertical columns at once.
4. During rendering, recognized lines are grouped by `container`. A group's target is
   the bubble rect inset by `max(2, 3% of its smaller side)`. Without a container the
   target is the union of the line rects plus 3 px.

This is deliberately simpler than clustering by IoU: m5 already returns the bubble and
its text as separate, prompt-aligned boxes, so a centre test is enough. Multi-line CTC
blocks are kept as separate `RecognizedLine`s and each is drawn inside its own line box
when the group has more than one member.

## 3. Reading order

`ReadingOrder.sorted` orders line rects; it is also the order translations come back in.

- **Direction**: `configuration.readingDirection` wins. Otherwise Japanese/automatic →
  right-to-left, Korean/Chinese → left-to-right. Use `.topToBottom` for webtoon strips
  (CLI: `--vertical`).
- **Bands**: rects are visited top-to-bottom; a rect joins the current band when its
  `minY` is above the band's `maxY` (any vertical overlap). A band is therefore a panel
  row, including several panels side by side.
- **Columns**: inside a band, rects are sorted by horizontal centre in the reading
  direction. Two rects merge into one column when their x ranges overlap by more than 35 %
  of the narrower rect; a column is then read top-to-bottom. Vertical Japanese columns
  become separate columns right-to-left, while stacked horizontal lines share a column.
- **Fallback for strips**: `.topToBottom` sorts by y, then x, with an 8 px / 50 %-height
  tolerance so two bubbles on the same visual line keep a stable left-to-right order.

Band-first order matters: with whole-page column grouping, one tall bubble can bridge two
panels and drag an entire side out of order. On the test page the old order was
`right-top, right-middle, right-bottom, right-next, left-panel-top, left-middle, left-bottom`;
banding produces `top-right → top-left column → middle-right → middle-left → bottom-right →
bottom bubble → bottom-left`.

Known limit: a sidebar box spanning the whole page merges every band. There is no panel
detector in this library, so pathological layouts need an explicit direction/order or a
panel pass from the caller.

## 4. Auto font size

`TextRenderer.draw`:

1. Inset the target by `TextStyle.padding` (2 px) and require > 4 px sides.
2. Binary search 14 times between `minimumFontSize` (6) and
   `min(maximumFontSize, available.height)` (96 default). A size fits when
   `CTFrameGetVisibleStringRange` covers the whole attributed string.
3. Round the result to 0.5 pt; lay out once more, measure with
   `CTFramesetterSuggestFrameSizeWithConstraints`, centre vertically in the box, flip y
   (the buffer is top-down, Core Text is bottom-left) and `CTFrameDraw`.
4. Paragraph style: alignment `.center`, line spacing 0. Font comes from
   `TextStyle.fontName` (`CTFontCreateWithName`) or the system UI font.

If the text cannot fit even at 6 pt it is clipped (no ellipsis, no overflow outside the
bubble). Lower `minimumFontSize`, enlarge the target, or shorten the translation. An empty
translation falls back to drawing the source text.

Callers can also import a `.ttf`/`.otf` and choose it per language; that maps directly to
`TextStyle.fontName` (`CTFontManagerRegisterFontsForURL` first).

## 5. "Standard" background colour

For each render group:

1. Target = bubble inset (or line union), as in section 2.
2. Sample every pixel in the target **whose dilated glyph-mask value is ≤ 0.15**.
3. Take the per-channel **median** of those samples (robust against anti-aliasing and
   screentones). No samples → white.
4. Fill the whole target rectangle with that colour, then draw text. Free-text blocks are
   filled too, so SFX get a rectangle over the art: Standard mode favours speed over a
   perfect finish.
5. Text colour is automatic by default: luminance (`0.299R + 0.587G + 0.114B`) above 0.55
   → black, otherwise white. Set `automaticTextColor = false` to pin
   `TextStyle.color`.
6. `Advanced` replaces the fill with m7 inpainting: the erase mask is the dilated glyph
   mask restricted to the target, tiled 512×512 with 64 px overlap. Contrast is sampled
   from the reconstructed pixels the same way.

## 6. Splitting long webtoon pages

`WebtoonSplitter` is model-free and works in page pixels:

| Setting | Default | Meaning |
|---|---|---|
| `whiteThreshold` | 245 | RGB value counted as white |
| `blankRowFraction` | 0.995 | share of a row that must be white to be a gutter |
| `minimumGap` | 64 | blank rows required before a cut |
| `minimumStripHeight` | 256 | never emit a shorter strip |
| `maximumStripHeight` | 0 | hard cut; 0 disables it |

A cut is placed in the **middle** of a qualifying blank run, leading/trailing margins are
trimmed, and the original rects are returned in top-left page coordinates. A page with no
gutter is returned whole. `ComicVisionPipeline.analyzeLongPage` does the loop for you:
it analyzes each strip and merges blocks, lines and both masks back into page coordinates,
so `render`/`erase` take the result unchanged. If you call the splitter yourself, add
`strip.minY`/`strip.minX` to every rect and blit each mask at the same offset.

Why not m8: its input caps at 2048 px, so a 30 000-px strip would be downscaled ~15× and
64-px gutters would disappear. Raw whitespace scanning has no such limit.

## 7. OCR choice, retry and empty results

Engines: m1+m2+m3 (Japanese, also vertical), m9 (Chinese/Japanese horizontal CTC), m11
(Korean CTC). `sourceLanguage` decides:

- `.japanese` — m1–m3 on the whole block. When it returns nothing (stylised SFX, tiny
  lettering) and the block is **horizontal** (`w/h >= 0.85`), the m8 lines go through m9 as
  a fallback. Vertical columns are not retried: m9 stretches a line into 48×640 and would
  invent text. Results below `minimumConfidence` are still dropped.
- `.chinese` — m8 lines → m9 per line.
- `.korean` — m8 lines → m11 per line.
- `.automatic` (`OCRStrategy`), all modes first run m1–m3 on the whole block unless the
  strategy is `.fast`:
  - `.quality`: accept the decoder whenever it returns text.
  - `.balanced` (default): accept the decoder at confidence ≥ 0.6. Below that, run m9 on
    the largest m8 line to probe the script:
    - Hangul → m11 on all lines.
    - Kana → keep the decoder result (m9 cannot read kana) or use m9 if it was empty.
    - Other → m9 on all lines; if empty or every line < 0.45, fall back to the decoder
      result.
  - `.fast`: CTC only; m1–m3 never runs (Hangul → m11, everything else → m9).

Why the decoder runs first even on horizontal blocks: m9 is a Chinese model. On kana it
returns Han characters with high confidence (e.g. `3m` for `それじゃないですか`), so using
its output to detect the script picks the wrong engine.

Per-line CTC results are dropped when the text is empty or confidence < 0.2; they are not
individually retried with another engine.

Confidence scales, measured rather than assumed:

- m9 and m11 graphs already end in softmax — every timestep row sums to 1.0 and lies in
  `[0, 1]`, so no second softmax is applied. m9 reports the geometric mean of the argmax
  probability over emitted characters; m11 reports the same from its max class value.
- m1–m3 reports the arithmetic mean of the emitted-token probabilities.
- Both CTC graphs are pinned to CPU (`ModelStore.cpuOnlyModels`): with `.all` they return
  a class-index ramp instead of text.

The scales are close enough for the default thresholds but are not calibrated against each
other; compare them per engine, not across engines.

To run the CTC fallback on vertical Japanese too, use `.automatic`/`.fast` or call the
recognizers directly and implement your own cascade. The CLI exposes
`--strategy fast|balanced|quality` and `--source` for A/B tests.
