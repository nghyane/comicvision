import CoreGraphics
import Foundation

/// Splits a long webtoon page at whitespace gutters so the rest of the pipeline can
/// run on page-sized chunks. Model-free: a row is blank when almost every pixel is
/// near-white, and a strip is cut in the middle of a sufficiently tall blank run.
public enum WebtoonSplitter {
    public struct Configuration: Sendable {
        /// A channel value at or above this counts as white.
        public var whiteThreshold: UInt8 = 245
        /// Fraction of a row that must be white for the row to count as a gutter.
        public var blankRowFraction: Float = 0.995
        /// Blank rows needed before the splitter is allowed to cut.
        public var minimumGap: Int = 64
        /// Do not cut closer than this to the previous cut (or the page top).
        public var minimumStripHeight: Int = 256
        /// Hard limit for pages that never show a clean gutter. `0` disables it.
        public var maximumStripHeight: Int = 0

        public init() {}
    }

    public static func strips(
        of image: CGImage, configuration: Configuration = Configuration()
    ) -> [CGRect] {
        strips(of: PixelBuffer(cgImage: image), configuration: configuration)
    }

    static func strips(of page: PixelBuffer, configuration: Configuration) -> [CGRect] {
        let width = page.width
        let height = page.height
        guard width > 0, height > 0 else { return [] }
        let full = CGRect(x: 0, y: 0, width: width, height: height)

        let needed = Int((Float(width) * min(1, max(0, configuration.blankRowFraction))).rounded(.up))
        var blank = [Bool](repeating: true, count: height)
        for y in 0..<height {
            var white = 0
            var offset = y * width * 4
            for _ in 0..<width {
                if page.rgba[offset] >= configuration.whiteThreshold,
                   page.rgba[offset + 1] >= configuration.whiteThreshold,
                   page.rgba[offset + 2] >= configuration.whiteThreshold {
                    white += 1
                }
                offset += 4
            }
            blank[y] = white >= needed
        }

        var strips: [CGRect] = []
        var start = 0
        var hasContent = false
        var lastContent = -1
        var y = 0

        func append(_ end: Int) {
            guard end > start else { return }
            strips.append(CGRect(x: 0, y: start, width: width, height: end - start))
        }

        while y < height {
            if blank[y] {
                var end = y
                while end < height, blank[end] { end += 1 }
                let run = end - y
                if !hasContent {
                    // Leading or post-cut margin: skip it instead of emitting a blank strip.
                    start = end
                } else if run >= configuration.minimumGap,
                          y + run / 2 - start >= configuration.minimumStripHeight {
                    let cut = y + run / 2
                    append(cut)
                    start = cut
                    hasContent = false
                }
                y = end
            } else {
                hasContent = true
                lastContent = y
                y += 1
                if configuration.maximumStripHeight > 0,
                   y - start >= configuration.maximumStripHeight {
                    append(y)
                    start = y
                    hasContent = false
                }
            }
        }
        if hasContent {
            append(lastContent + 1)
        }
        return strips.isEmpty ? [full] : strips
    }
}
