# ComicVision

Personal project: an on-device comic / manga / webtoon translation stack for Apple
platforms. It detects the lettering, reads it, orders it, erases it and typesets the
translation — using Core ML only. This is a personal project: the code and the model
exports are the author's own, not affiliated with any company or app.

The model bundles and charsets are included under `models/`, so every command below runs
out of the box. See [docs/MODELS.md](docs/MODELS.md) for the inventory and
[docs/PARAMETERS.md](docs/PARAMETERS.md) for every threshold.

```
page ─ m5 block detector ──► bubble / bubble-text / free-text blocks
     ─ m6 glyph mask ─────► text pixels (crops, erase mask)
     ─ m8 line mask ──────► line & column boxes
     ─ OCR ───────────────► m1+m2+m3 (Japanese), m9 (Chinese/Japanese CTC), m11 (Korean)
     ─ grouping + order ──► lines attached to bubbles, read RTL / LTR / top-to-bottom
     ─ render ────────────► standard (median fill) or advanced (m7 AOT-GAN inpaint)
     ─ typeset ───────────► binary-search auto font size, centred
```

## Requirements

- Swift 6, macOS 15+ / iOS 18+. The CLI target is intended for macOS; the library is not.
- The bundled `models/` directory (161 MB: nine `.mlmodelc` bundles plus `m4.txt`,
  `m10.txt`, `m12.txt`). `ModelStore` resolves the directory in this order:
  `$COMICVISION_MODELS`, `./models`, `~/Library/Application Support/ComicVision/models`.

## Models

| ID | Role | Notes |
|----|------|-------|
| m1 | vision encoder | ViT-B/16, 224² → 197×768 tokens |
| m2 | cross-attention KV | 2 layers × 12 heads × 197 × 64 |
| m3 | text decoder | 2-layer transformer, 128-token KV cache, vocab 6144 (m4) |
| m5 | block detector | RT-DETR, 640², 3 classes: bubble / bubble text / free text |
| m6 | glyph mask | 1024² text probability |
| m7 | inpainter | AOT-GAN, 512² tiles, mask-conditioned |
| m8 | line mask | flexible H×W (32-px multiples), text line / column probability |
| m9 | wide OCR | CTC, 48×640, 18 708-char Chinese/Japanese charset (m10) |
| m11 | Korean OCR | CRNN + CTC, 64×100 grayscale, 2 588-char charset (m12) |

`m8`, `m9` and `m11` are forced to CPU: m8's flexible-shape graph aborts MPSGraph on
macOS, and the two CTC recognisers return a class-index ramp instead of text when run on
the GPU/ANE path. All other models default to `.all` compute units.

## Models

`models/` contains every bundle and charset (161 MB total, largest file 62 MB), which is why
`swift test` can exercise the full pipeline. `Scripts/install-models.sh` copies a compatible
set of exports into the package:

```bash
Scripts/install-models.sh /path/to/model-exports
```

The architectures follow manga-ocr, PP-OCR, AOT-GAN, RT-DETR and a DBNet-style line mask;
keep their authors' credit if you republish the weights.

## Library

```swift
import ComicVisionKit

let store = ModelStore(
    root: URL(fileURLWithPath: "models"),
    computeUnits: .all)
let pipeline = try ComicVisionPipeline(store: store, configuration: .init())

let page = try ImageFile.load("page.jpg")          // or any CGImage
let analysis = try pipeline.analyze(page)          // TextBlock[] + RecognizedLine[]
let translated = try pipeline.render(page, analysis: analysis)   // keeps source text
try ImageFile.write(translated, to: "out.png")
```

`PageAnalysis.lines` are in reading order, in page pixels, with a **top-left origin**
(matching `CGImage.cropping`). Text rendering is centred; set
`configuration.textStyle` for font, size limits, spacing and alignment, or
`automaticTextColor = false` to pin a colour.

Translation is a separate hook. Apple's on-device Translation needs an installed
language pair: use `SessionTranslator` with a session from SwiftUI's
`.translationTask` on iOS 18 / macOS 15, or `AppleTranslator` headlessly on
iOS 26 / macOS 26. `PassthroughTranslator` keeps the source text.

## Webtoon strips

```swift
let analysis = try pipeline.analyzeLongPage(page)   // cuts, analyzes, merges offsets
let output = try pipeline.render(page, analysis: analysis)
```

`analyzeLongPage` splits at near-white gutters, runs the normal analysis on each strip and
stitches blocks, lines and both masks back into page coordinates, so render/erase take the
result unchanged. Lines come back in whole-page top-to-bottom order. The splitter is
model-free and never slices through artwork; `maximumStripHeight` adds a hard cut for pages
without gutters.

## CLI

```bash
swift build -c release
.build/release/comicvision analyze page.jpg --models models -v
.build/release/comicvision render  page.jpg out.png --models models --no-translate
.build/release/comicvision render  page.jpg out.png --models models --source japanese --target vi
.build/release/comicvision render  page.jpg out.png --models models --advanced
comicvision render  long-strip.png out.png --models models --long
```

`render` falls back to the source text (with a warning) when the Apple Translation
pair is not installed. `--cpu` is available for troubleshooting; `m8` always runs on
CPU regardless.

## Tests

```bash
swift test
```

`PipelineIntegrationTests` runs the whole stack on `Fixtures/sample-page.png` (a synthetic
page generated by `Scripts/make-fixture.py`, no third-party art) and skips itself when the
model directory is absent.

## Known limits

- No panel detector: reading order is a band/column heuristic (see PARAMETERS).
- Advanced inpainting can reconstruct a dark background where a white speech bubble
  used to be; the automatic text colour keeps the result readable, the bubble shape not.
- m9/m11 are line recognisers; Japanese vertical text should go through m1–m3.
- No Thai OCR.

## Licence

MIT — see [LICENSE](LICENSE). That covers the source and the exports bundled in `models/`.
The model architectures derive from public projects (manga-ocr, PP-OCR, AOT-GAN, RT-DETR,
DBNet); keep their credit if you republish the weights.
