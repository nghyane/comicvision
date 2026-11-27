import CoreGraphics
import CoreText
import Foundation

public enum ReadingDirection: String, Sendable, CaseIterable {
    /// Japanese manga: columns are read right to left, top to bottom inside a column.
    case rightToLeft
    case leftToRight
    /// Webtoons and vertical strips: a single column, top to bottom.
    case topToBottom

    public static func inferred(from language: SourceLanguage) -> ReadingDirection {
        switch language {
        case .japanese, .automatic: .rightToLeft
        case .korean, .chinese: .leftToRight
        }
    }
}

public enum ReadingOrder {
    /// Returns indices into `rects` ordered for reading. Rects use page coordinates.
    public static func sorted(_ rects: [CGRect], direction: ReadingDirection) -> [Int] {
        guard !rects.isEmpty else { return [] }
        switch direction {
        case .topToBottom:
            return rects.indices.sorted {
                let a = rects[$0], b = rects[$1]
                if abs(a.minY - b.minY) > max(8, min(a.height, b.height) * 0.5) { return a.minY < b.minY }
                return a.minX < b.minX
            }
        case .rightToLeft, .leftToRight:
            // Panels stack in horizontal bands; grouping columns across the whole page
            // lets one tall bubble bridge two panels and drag its whole side out of order.
            // Band first (any vertical overlap starts/joins a band), then read each band
            // as right-to-left / left-to-right columns.
            var ordered: [Int] = []
            for band in bands(rects) {
                ordered.append(contentsOf: columns(rects, band: band, descending: direction == .rightToLeft))
            }
            return ordered
        }
    }

    private static func bands(_ rects: [CGRect]) -> [[Int]] {
        let seeds = rects.indices.sorted { rects[$0].minY < rects[$1].minY }
        var bands: [[Int]] = []
        var bounds: CGRect = .null
        for index in seeds {
            let rect = rects[index]
            if !bounds.isNull, rect.minY <= bounds.maxY {
                bands[bands.count - 1].append(index)
                bounds = bounds.union(rect)
            } else {
                bands.append([index])
                bounds = rect
            }
        }
        return bands
    }

    private static func columns(_ rects: [CGRect], band: [Int], descending: Bool) -> [Int] {
        let seeds = band.sorted {
            descending ? rects[$0].midX > rects[$1].midX : rects[$0].midX < rects[$1].midX
        }
        var columns: [[Int]] = []
        var columnBounds: [CGRect] = []
        for index in seeds {
            let rect = rects[index]
            if let last = columns.indices.last {
                let bounds = columnBounds[last]
                let overlap = min(bounds.maxX, rect.maxX) - max(bounds.minX, rect.minX)
                let reference = min(bounds.width, rect.width)
                if reference > 0, overlap > reference * 0.35 {
                    columns[last].append(index)
                    columnBounds[last] = bounds.union(rect)
                    continue
                }
            }
            columns.append([index])
            columnBounds.append(rect)
        }
        var ordered: [Int] = []
        for column in columns {
            ordered.append(contentsOf: column.sorted { rects[$0].minY < rects[$1].minY })
        }
        return ordered
    }
}

public enum TextAlignment: Sendable {
    case leading, center, trailing
}

public struct TextStyle: Sendable {
    public var fontName: String?
    public var minimumFontSize: CGFloat = 6
    public var maximumFontSize: CGFloat = 96
    public var padding: CGFloat = 2
    public var lineSpacing: CGFloat = 0
    public var color: RGBColor = .black
    public var alignment: TextAlignment = .center

    public init() {}
}

/// Fits translated text into a region: binary search on the font size until the whole
/// string lays out inside the box, then draws it. This is the "auto font size" step.
public enum TextRenderer {
    @discardableResult
    public static func draw(_ text: String, in rect: CGRect, style: TextStyle, onto buffer: inout PixelBuffer) -> CGFloat {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return 0 }
        let available = rect.insetBy(dx: style.padding, dy: style.padding)
        guard available.width > 4, available.height > 4 else { return 0 }

        let fontSize = fittedFontSize(trimmed, in: available, style: style)
        let attributed = attributedString(trimmed, fontSize: fontSize, style: style)
        let framesetter = CTFramesetterCreateWithAttributedString(attributed)
        let measured = CTFramesetterSuggestFrameSizeWithConstraints(
            framesetter, CFRange(location: 0, length: 0), nil,
            CGSize(width: available.width, height: .greatestFiniteMagnitude), nil)

        let box = CGRect(
            x: available.minX,
            y: available.midY - measured.height / 2,
            width: available.width,
            height: min(available.height, ceil(measured.height)))
        // Core Graphics uses a bottom-left origin; the buffer is stored top-down.
        let flipped = CGRect(
            x: box.minX,
            y: CGFloat(buffer.height) - box.maxY,
            width: box.width,
            height: box.height)

        var bytes = buffer.rgba
        bytes.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress,
                  let context = CGContext(
                      data: base, width: buffer.width, height: buffer.height, bitsPerComponent: 8,
                      bytesPerRow: buffer.width * 4, space: CGColorSpaceCreateDeviceRGB(),
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
            else { return }
            let path = CGPath(rect: flipped, transform: nil)
            let frame = CTFramesetterCreateFrame(framesetter, CFRange(location: 0, length: 0), path, nil)
            context.textMatrix = .identity
            CTFrameDraw(frame, context)
        }
        buffer.rgba = bytes
        return fontSize
    }

    public static func fittedFontSize(_ text: String, in available: CGRect, style: TextStyle) -> CGFloat {
        var low = style.minimumFontSize
        var high = max(style.minimumFontSize, min(style.maximumFontSize, available.height))
        var best = style.minimumFontSize
        for _ in 0..<14 {
            let mid = (low + high) / 2
            if fits(text, fontSize: mid, in: available, style: style) {
                best = mid
                low = mid
            } else {
                high = mid
            }
        }
        return (best * 2).rounded() / 2
    }

    static func fits(_ text: String, fontSize: CGFloat, in available: CGRect, style: TextStyle) -> Bool {
        let attributed = attributedString(text, fontSize: fontSize, style: style)
        let framesetter = CTFramesetterCreateWithAttributedString(attributed)
        let path = CGPath(rect: CGRect(origin: .zero, size: available.size), transform: nil)
        let frame = CTFramesetterCreateFrame(framesetter, CFRange(location: 0, length: 0), path, nil)
        let visible = CTFrameGetVisibleStringRange(frame)
        return visible.length >= attributed.length
    }

    static func attributedString(_ text: String, fontSize: CGFloat, style: TextStyle) -> NSAttributedString {
        let font: CTFont = {
            if let name = style.fontName {
                return CTFontCreateWithName(name as CFString, fontSize, nil)
            }
            return CTFontCreateUIFontForLanguage(.system, fontSize, nil)
                ?? CTFontCreateWithName("Helvetica" as CFString, fontSize, nil)
        }()

        let alignment: CTTextAlignment = switch style.alignment {
        case .leading: .left
        case .center: .center
        case .trailing: .right
        }
        var mutableAlignment = alignment
        var lineSpacing = style.lineSpacing
        // CTParagraphStyleSetting keeps raw pointers: build the settings while both
        // values are guaranteed to be alive, inside the pointer scopes.
        return withUnsafePointer(to: &mutableAlignment) { alignmentPointer in
            withUnsafePointer(to: &lineSpacing) { spacingPointer in
                let settings: [CTParagraphStyleSetting] = [
                    CTParagraphStyleSetting(
                        spec: .alignment, valueSize: MemoryLayout<CTTextAlignment>.size,
                        value: alignmentPointer),
                    CTParagraphStyleSetting(
                        spec: .lineSpacingAdjustment, valueSize: MemoryLayout<CGFloat>.size,
                        value: spacingPointer),
                ]
                let paragraph = CTParagraphStyleCreate(settings, settings.count)

                return NSAttributedString(string: text, attributes: [
                    NSAttributedString.Key(kCTFontAttributeName as String): font,
                    NSAttributedString.Key(kCTForegroundColorAttributeName as String): style.color.cgColor(),
                    NSAttributedString.Key(kCTParagraphStyleAttributeName as String): paragraph,
                ])
            }
        }
    }
}
