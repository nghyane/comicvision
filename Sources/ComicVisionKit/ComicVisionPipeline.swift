import CoreGraphics
import CoreML
import Foundation

public enum RenderMode: String, Sendable, CaseIterable {
    /// Solid fill sampled from the background: fast, keeps the artwork untouched outside the box.
    case standard
    /// Inpainting with the AOT-GAN model: removes the text and rebuilds the background.
    case advanced
}

public enum OCRStrategy: String, Sendable, CaseIterable {
    /// CTC recognizers only (m9/m11). Cheapest, good for clean horizontal lines.
    case fast
    /// Autoregressive decoder first when it scores ≥ 0.6, then a script-aware CTC
    /// fallback. The default for mixed pages.
    case balanced
    /// Trust the decoder whenever it returns text, even below 0.6. Slowest, best for
    /// Japanese pages where the CTC models misread kana.
    case quality
}

public enum SourceLanguage: String, Sendable, CaseIterable {
    case automatic, japanese, korean, chinese
}

public struct ComicVisionConfiguration: Sendable {
    public var computeUnits: MLComputeUnits = .all
    public var detectionThreshold: Float = 0.35
    /// Drop a text block when at least this fraction of its area sits inside a larger
    /// text block. RT-DETR sometimes returns the whole bubble text plus one box per
    /// column, which would otherwise be OCR'd and rendered as duplicates. `0` disables.
    public var containmentThreshold: Float = 0.8
    public var glyphThreshold: Float = 0.35
    public var lineThreshold: Float = 0.5
    public var maskDilation: Int = 2
    public var renderMode: RenderMode = .standard
    public var sourceLanguage: SourceLanguage = .automatic
    public var ocrStrategy: OCRStrategy = .balanced
    public var readingDirection: ReadingDirection?
    public var textStyle = TextStyle()
    /// Pick black or white text from the fill / reconstructed background luminance.
    /// Turn off to always use `textStyle.color`.
    public var automaticTextColor = true
    /// Lines below this confidence are dropped instead of rendered as garbage.
    public var minimumConfidence: Float = 0.2

    public init() {}
}

public struct RecognizedLine: Sendable {
    public let rect: CGRect
    public let text: String
    public let confidence: Float
    public let kind: TextBlockKind
    public let container: CGRect?
}

public struct PageAnalysis: Sendable {
    public let imageSize: CGSize
    public let blocks: [TextBlock]
    public let lines: [RecognizedLine]
    public let glyphMask: Mask
    public let lineMask: Mask
}

public struct PageRender {
    public let analysis: PageAnalysis
    public let sourceText: [String]
    public let translatedText: [String]
    public let image: CGImage
}

public final class ComicVisionPipeline {
    public let configuration: ComicVisionConfiguration

    private let store: ModelStore
    private let detector: TextBlockDetector
    private let glyphMasker: GlyphMasker
    private let lineMasker: LineMasker
    private let inpainter: Inpainter
    private let manga: MangaOCRRecognizer
    private let wide: WideOCRRecognizer
    private let korean: KoreanOCRRecognizer

    public init(
        store: ModelStore = ModelStore(),
        configuration: ComicVisionConfiguration = ComicVisionConfiguration()
    ) throws {
        self.store = store
        self.configuration = configuration
        let units = configuration.computeUnits
        self.detector = TextBlockDetector(store: store, computeUnits: units)
        self.glyphMasker = GlyphMasker(store: store, computeUnits: units)
        self.lineMasker = LineMasker(store: store, computeUnits: units)
        self.inpainter = Inpainter(store: store, computeUnits: units)
        self.manga = try MangaOCRRecognizer(store: store, computeUnits: units)
        self.wide = try WideOCRRecognizer(store: store, computeUnits: units)
        self.korean = try KoreanOCRRecognizer(store: store, computeUnits: units)
    }

    // MARK: - Analysis

    public func analyze(_ image: CGImage) throws -> PageAnalysis {
        let page = PixelBuffer(cgImage: image)
        let canvas = CGSize(width: page.width, height: page.height)

        var detectorConfiguration = TextBlockDetector.Configuration()
        detectorConfiguration.scoreThreshold = configuration.detectionThreshold
        var blocks = try detector.detect(in: image, configuration: detectorConfiguration)
        blocks = Self.suppressContainedText(blocks, threshold: configuration.containmentThreshold)

        var glyphConfiguration = GlyphMasker.Configuration()
        glyphConfiguration.threshold = configuration.glyphThreshold
        let glyph = try glyphMasker.mask(in: image, configuration: glyphConfiguration)

        var lineConfiguration = LineMasker.Configuration()
        lineConfiguration.threshold = configuration.lineThreshold
        let lineMask = try lineMasker.mask(in: image, configuration: lineConfiguration)

        let bubbles = blocks.filter { $0.kind == .bubble }
        var lines: [RecognizedLine] = []
        for block in blocks where block.kind != .bubble {
            let container = bubbleContainer(for: block, among: bubbles)
            lines.append(contentsOf: try recognize(
                block: block, container: container, page: page, canvas: canvas, glyph: glyph, lineMask: lineMask))
        }

        let direction = configuration.readingDirection
            ?? ReadingDirection.inferred(from: configuration.sourceLanguage)
        let order = ReadingOrder.sorted(lines.map(\.rect), direction: direction)
        let sorted = order.map { lines[$0] }

        return PageAnalysis(
            imageSize: canvas, blocks: blocks, lines: sorted, glyphMask: glyph, lineMask: lineMask)
    }

    /// Analyzes a very tall webtoon page by cutting it at whitespace gutters, running
    /// `analyze` on each strip and merging the results back into page coordinates.
    ///
    /// Masks are stitched into page-sized maps, so `render` and `erase` accept the result
    /// directly. Line order is whole-page top-to-bottom (each strip already orders its own
    /// lines; `readingDirection` overrides that).
    public func analyzeLongPage(
        _ image: CGImage,
        splitter: WebtoonSplitter.Configuration = WebtoonSplitter.Configuration()
    ) throws -> PageAnalysis {
        let page = PixelBuffer(cgImage: image)
        let strips = WebtoonSplitter.strips(of: page, configuration: splitter)
        guard strips.count > 1 else { return try analyze(image) }

        var blocks: [TextBlock] = []
        var lines: [RecognizedLine] = []
        var glyph = Mask(width: page.width, height: page.height)
        var lineMask = Mask(width: page.width, height: page.height)

        for strip in strips {
            guard let crop = page.cropped(to: strip).makeCGImage() else { continue }
            let analysis = try analyze(crop)
            let dx = strip.minX
            let dy = strip.minY
            blocks.append(contentsOf: analysis.blocks.map {
                TextBlock(rect: $0.rect.offsetBy(dx: dx, dy: dy), kind: $0.kind, score: $0.score)
            })
            lines.append(contentsOf: analysis.lines.map {
                RecognizedLine(
                    rect: $0.rect.offsetBy(dx: dx, dy: dy), text: $0.text,
                    confidence: $0.confidence, kind: $0.kind,
                    container: $0.container?.offsetBy(dx: dx, dy: dy))
            })
            glyph.blit(analysis.glyphMask, at: CGPoint(x: dx, y: dy))
            lineMask.blit(analysis.lineMask, at: CGPoint(x: dx, y: dy))
        }

        let direction = configuration.readingDirection ?? .topToBottom
        let order = ReadingOrder.sorted(lines.map(\.rect), direction: direction)
        return PageAnalysis(
            imageSize: CGSize(width: page.width, height: page.height),
            blocks: blocks,
            lines: order.map { lines[$0] },
            glyphMask: glyph,
            lineMask: lineMask)
    }

    /// Keeps the largest text box and drops the boxes nested inside it. Bubble boxes
    /// are left untouched so a text block can still attach to its container.
    static func suppressContainedText(_ blocks: [TextBlock], threshold: Float) -> [TextBlock] {
        guard threshold > 0 else { return blocks }
        let textIndices = blocks.indices
            .filter { blocks[$0].kind != .bubble }
            .sorted { blocks[$0].rect.width * blocks[$0].rect.height
                > blocks[$1].rect.width * blocks[$1].rect.height }
        var keep = Set<Int>()
        var kept: [CGRect] = []
        for index in textIndices {
            let rect = blocks[index].rect
            let area = max(1, rect.width * rect.height)
            let nested = kept.contains { outer in
                let intersection = outer.intersection(rect)
                guard !intersection.isNull else { return false }
                return intersection.width * intersection.height >= area * CGFloat(threshold)
            }
            if !nested {
                keep.insert(index)
                kept.append(rect)
            }
        }
        return blocks.indices.compactMap {
            blocks[$0].kind == .bubble || keep.contains($0) ? blocks[$0] : nil
        }
    }

    private func bubbleContainer(for block: TextBlock, among bubbles: [TextBlock]) -> CGRect? {
        let center = CGPoint(x: block.rect.midX, y: block.rect.midY)
        return bubbles
            .filter { $0.rect.contains(center) }
            .min { $0.rect.width * $0.rect.height < $1.rect.width * $1.rect.height }?
            .rect
    }

    private func recognize(
        block: TextBlock, container: CGRect?, page: PixelBuffer, canvas: CGSize,
        glyph: Mask, lineMask: Mask
    ) throws -> [RecognizedLine] {
        let tight = (glyph.boundingBox(in: block.rect, threshold: configuration.glyphThreshold) ?? block.rect)
            .intersection(block.rect)
        guard tight.width > 4, tight.height > 4 else { return [] }

        switch configuration.sourceLanguage {
        case .japanese:
            let quality = try mangaResults(
                rect: block.rect, kind: block.kind, container: container, page: page, canvas: canvas)
            guard quality.isEmpty else { return quality }
            // The decoder can emit nothing on stylised or tiny lettering. The CTC model
            // still reads horizontal lines; a vertical column stretched into 48×640 is
            // noise, so leave those alone instead of inventing text.
            let aspect = block.rect.width / max(1, block.rect.height)
            guard aspect >= 0.85 else { return [] }
            let rects = lineRects(for: tight, lineMask: lineMask)
            return try ctcResults(
                rects: rects, engine: .wide, kind: block.kind, container: container,
                page: page, canvas: canvas)
        case .korean:
            let rects = lineRects(for: tight, lineMask: lineMask)
            return try ctcResults(
                rects: rects, engine: .korean, kind: block.kind, container: container,
                page: page, canvas: canvas)
        case .chinese:
            let rects = lineRects(for: tight, lineMask: lineMask)
            return try ctcResults(
                rects: rects, engine: .wide, kind: block.kind, container: container,
                page: page, canvas: canvas)
        case .automatic:
            return try automaticResults(
                blockRect: block.rect, tight: tight, kind: block.kind, container: container,
                page: page, canvas: canvas, lineMask: lineMask)
        }
    }

    private func lineRects(for rect: CGRect, lineMask: Mask) -> [CGRect] {
        let components = lineMask
            .components(in: rect, threshold: configuration.lineThreshold, minimumPixels: 24)
            .map(\.boundingBox)
            .filter { $0.width >= 8 && $0.height >= 8 }
        guard !components.isEmpty else { return [rect] }
        return components
    }

    private enum Engine { case wide, korean }

    private func ctcResults(
        rects: [CGRect], engine: Engine, kind: TextBlockKind, container: CGRect?,
        page: PixelBuffer, canvas: CGSize
    ) throws -> [RecognizedLine] {
        var output: [RecognizedLine] = []
        for rect in rects {
            let pad = max(1, min(rect.width, rect.height) * 0.03)
            guard let crop = cropImage(expanded(rect, by: pad, within: canvas), page: page) else { continue }
            let recognition: Recognition = switch engine {
            case .wide: try wide.recognize(crop)
            case .korean: try korean.recognize(crop)
            }
            guard !recognition.text.isEmpty, recognition.confidence >= configuration.minimumConfidence else { continue }
            output.append(RecognizedLine(
                rect: rect, text: recognition.text, confidence: recognition.confidence,
                kind: kind, container: container))
        }
        return output
    }

    private func mangaResults(
        rect: CGRect, kind: TextBlockKind, container: CGRect?, page: PixelBuffer, canvas: CGSize
    ) throws -> [RecognizedLine] {
        let pad = max(2, min(rect.width, rect.height) * 0.02)
        guard let crop = cropImage(expanded(rect, by: pad, within: canvas), page: page) else { return [] }
        let recognition = try manga.recognize(crop)
        guard !recognition.text.isEmpty, recognition.confidence >= configuration.minimumConfidence else { return [] }
        return [RecognizedLine(
            rect: rect, text: recognition.text, confidence: recognition.confidence,
            kind: kind, container: container)]
    }

    private func automaticResults(
        blockRect: CGRect, tight: CGRect, kind: TextBlockKind, container: CGRect?,
        page: PixelBuffer, canvas: CGSize, lineMask: Mask
    ) throws -> [RecognizedLine] {
        let strategy = configuration.ocrStrategy
        let rects = lineRects(for: tight, lineMask: lineMask)

        // The autoregressive decoder is the only engine that reads vertical Japanese and
        // the only one trained on kana at all; m9 misreads kana as Han characters with
        // high confidence. Try it first on every block unless the caller asked for the
        // cheap CTC path.
        var decoded: [RecognizedLine] = []
        if strategy != .fast {
            decoded = try mangaResults(
                rect: blockRect, kind: kind, container: container, page: page, canvas: canvas)
            if !decoded.isEmpty,
               strategy == .quality || (decoded.first?.confidence ?? 0) >= 0.6 {
                return decoded
            }
        }

        let probeRect = rects.max { $0.width * $0.height < $1.width * $1.height } ?? blockRect
        guard let probeCrop = cropImage(expanded(probeRect, by: 2, within: canvas), page: page) else {
            return decoded
        }
        let probe = try wide.recognize(probeCrop)

        switch ScriptDetector.dominant(of: probe.text) {
        case .hangul:
            return try ctcResults(
                rects: rects, engine: .korean, kind: kind, container: container, page: page, canvas: canvas)
        case .kana:
            // m9 cannot read kana; keep the decoder's attempt even when it scored low.
            if !decoded.isEmpty { return decoded }
            return try ctcResults(
                rects: rects, engine: .wide, kind: kind, container: container, page: page, canvas: canvas)
        default:
            let results = try ctcResults(
                rects: rects, engine: .wide, kind: kind, container: container, page: page, canvas: canvas)
            let weak = results.isEmpty || results.allSatisfy { $0.confidence < 0.45 }
            if weak, !decoded.isEmpty { return decoded }
            return results
        }
    }

    private func cropImage(_ rect: CGRect, page: PixelBuffer) -> CGImage? {
        let buffer = page.cropped(to: rect)
        guard buffer.width > 4, buffer.height > 4 else { return nil }
        return buffer.makeCGImage()
    }

    // MARK: - Rendering

    public func render(
        _ image: CGImage, analysis: PageAnalysis, translations: [String]? = nil, mode: RenderMode? = nil
    ) throws -> CGImage {
        try compose(image, analysis: analysis, translations: translations, mode: mode, drawText: true)
    }

    /// Removes the detected text without drawing anything (used for previews and tests).
    public func erase(_ image: CGImage, analysis: PageAnalysis, mode: RenderMode? = nil) throws -> CGImage {
        try compose(image, analysis: analysis, translations: nil, mode: mode, drawText: false)
    }

    private func compose(
        _ image: CGImage, analysis: PageAnalysis, translations: [String]?, mode: RenderMode?, drawText: Bool
    ) throws -> CGImage {
        let renderMode = mode ?? configuration.renderMode
        let page = PixelBuffer(cgImage: image)
        var buffer = page
        let canvas = CGSize(width: buffer.width, height: buffer.height)
        let mask = analysis.glyphMask.dilated(radius: max(0, configuration.maskDilation))

        struct Group {
            let key: CGRect
            var members: [Int]
        }
        var groups: [Group] = []
        for (index, line) in analysis.lines.enumerated() {
            let key = line.container ?? line.rect
            if let position = groups.firstIndex(where: { $0.key == key }) {
                groups[position].members.append(index)
            } else {
                groups.append(Group(key: key, members: [index]))
            }
        }

        for group in groups {
            var target: CGRect
            if let container = analysis.lines[group.members[0]].container {
                let inset = max(2, min(container.width, container.height) * 0.03)
                target = container.insetBy(dx: inset, dy: inset).intersection(
                    CGRect(origin: .zero, size: canvas))
            } else {
                var union = analysis.lines[group.members[0]].rect
                for index in group.members.dropFirst() {
                    union = union.union(analysis.lines[index].rect)
                }
                target = expanded(union, by: 3, within: canvas)
            }
            guard target.width > 2, target.height > 2 else { continue }

            var style = configuration.textStyle
            switch renderMode {
            case .standard:
                let color = page.medianColor(in: target, excludingMask: mask, threshold: 0.15) ?? .white
                fill(target, with: color, in: &buffer)
                if configuration.automaticTextColor {
                    style.color = color.luminance > 0.55 ? .black : .white
                }
            case .advanced:
                guard let current = buffer.makeCGImage() else { continue }
                let cleaned = try inpainter.removeText(from: current, region: target, mask: mask)
                buffer = PixelBuffer(cgImage: cleaned)
                if configuration.automaticTextColor,
                   let background = buffer.medianColor(in: target, excludingMask: mask, threshold: 0.15) {
                    style.color = background.luminance > 0.55 ? .black : .white
                }
            }

            for index in group.members where drawText {
                let line = analysis.lines[index]
                let translated = translations.flatMap { index < $0.count ? $0[index] : nil } ?? line.text
                let text = translated.isEmpty ? line.text : translated
                let box = group.members.count == 1
                    ? target
                    : line.rect.insetBy(dx: -2, dy: -2).intersection(target)
                TextRenderer.draw(text, in: box, style: style, onto: &buffer)
            }
        }

        guard let output = buffer.makeCGImage() else {
            throw ComicVisionError.invalidOutput("cannot rebuild the page")
        }
        return output
    }

    private func fill(_ rect: CGRect, with color: RGBColor, in buffer: inout PixelBuffer) {
        let x0 = max(0, Int(rect.minX.rounded(.down)))
        let y0 = max(0, Int(rect.minY.rounded(.down)))
        let x1 = min(buffer.width, Int(rect.maxX.rounded(.up)))
        let y1 = min(buffer.height, Int(rect.maxY.rounded(.up)))
        guard x1 > x0, y1 > y0 else { return }
        let red = UInt8(min(255, max(0, color.red * 255)))
        let green = UInt8(min(255, max(0, color.green * 255)))
        let blue = UInt8(min(255, max(0, color.blue * 255)))
        for y in y0..<y1 {
            for x in x0..<x1 {
                let offset = (y * buffer.width + x) * 4
                buffer.rgba[offset] = red
                buffer.rgba[offset + 1] = green
                buffer.rgba[offset + 2] = blue
                buffer.rgba[offset + 3] = 255
            }
        }
    }

    // MARK: - Translation

    public func translate(
        _ image: CGImage,
        to target: Locale.Language,
        from source: Locale.Language? = nil,
        using translator: any TextTranslator,
        mode: RenderMode? = nil
    ) async throws -> PageRender {
        let analysis = try analyze(image)
        var translated = analysis.lines.map(\.text)
        let indices = analysis.lines.indices.filter { !analysis.lines[$0].text.isEmpty }
        if !indices.isEmpty {
            let texts = indices.map { analysis.lines[$0].text }
            let results = try await translator.translate(texts, from: source, to: target)
            for (position, index) in indices.enumerated() where position < results.count {
                translated[index] = results[position]
            }
        }
        let rendered = try render(image, analysis: analysis, translations: translated, mode: mode)
        return PageRender(
            analysis: analysis,
            sourceText: analysis.lines.map(\.text),
            translatedText: translated,
            image: rendered)
    }
}
