import CoreGraphics
import CoreML
import Foundation

public enum TextBlockKind: Int, CaseIterable, Sendable {
    case bubble = 0
    case bubbleText = 1
    case freeText = 2
}

/// A detected text region. `rect` is in page pixels with a top-left origin.
public struct TextBlock: Sendable {
    public let rect: CGRect
    public let kind: TextBlockKind
    public let score: Float

    public init(rect: CGRect, kind: TextBlockKind, score: Float) {
        self.rect = rect
        self.kind = kind
        self.score = score
    }
}

/// RT-DETR text-block detector: 300 queries, three classes, no NMS needed.
public final class TextBlockDetector {
    public struct Configuration: Sendable {
        public var inputSize = 640
        public var scoreThreshold: Float = 0.35
        /// RT-DETR is end-to-end and does not need NMS. Set below 1 to merge duplicate
        /// queries of the same class if a future export regresses.
        public var nmsIoU: Float = 0

        public init() {}
    }

    private let store: ModelStore
    private let computeUnits: MLComputeUnits

    public init(store: ModelStore, computeUnits: MLComputeUnits = .all) {
        self.store = store
        self.computeUnits = computeUnits
    }

    public func detect(in image: CGImage, configuration: Configuration = Configuration()) throws -> [TextBlock] {
        let page = PixelBuffer(cgImage: image)
        let size = configuration.inputSize
        let input = try Tensor.nchw(from: page, width: size, height: size, channels: 3)

        // The exported graph consumes (width, height); every other ordering shifts the boxes.
        let sizes = try MLMultiArray(shape: [1, 2], dataType: .int32)
        sizes[0] = NSNumber(value: page.width)
        sizes[1] = NSNumber(value: page.height)

        let output = try store.run(
            .blockDetector,
            inputs: ["images": input, "orig_target_sizes": sizes],
            computeUnits: computeUnits)
        guard let scores = output.featureValue(for: "scores")?.multiArrayValue,
              let boxes = output.featureValue(for: "boxes")?.multiArrayValue
        else { throw ComicVisionError.invalidOutput("block detector returned no scores/boxes") }

        let scoreValues = Tensor.floats(scores)
        let boxValues = Tensor.floats(boxes)
        let queries = scoreValues.count / TextBlockKind.allCases.count
        guard queries * 4 <= boxValues.count else {
            throw ComicVisionError.invalidOutput("box tensor holds \(boxValues.count) values for \(queries) queries")
        }

        var results: [TextBlock] = []
        for query in 0..<queries {
            for kind in TextBlockKind.allCases {
                let score = scoreValues[query * TextBlockKind.allCases.count + kind.rawValue]
                guard score >= configuration.scoreThreshold else { continue }
                let x1 = CGFloat(boxValues[query * 4])
                let y1 = CGFloat(boxValues[query * 4 + 1])
                let x2 = CGFloat(boxValues[query * 4 + 2])
                let y2 = CGFloat(boxValues[query * 4 + 3])
                var rect = CGRect(
                    x: min(x1, x2), y: min(y1, y2),
                    width: abs(x2 - x1), height: abs(y2 - y1))
                if rect.maxX <= 1.01, rect.maxY <= 1.01 {
                    rect = CGRect(
                        x: rect.minX * CGFloat(page.width), y: rect.minY * CGFloat(page.height),
                        width: rect.width * CGFloat(page.width), height: rect.height * CGFloat(page.height))
                }
                rect = rect.intersection(CGRect(x: 0, y: 0, width: page.width, height: page.height))
                guard rect.width > 2, rect.height > 2 else { continue }
                results.append(TextBlock(rect: rect, kind: kind, score: score))
            }
        }

        if configuration.nmsIoU > 0, configuration.nmsIoU < 1 {
            results = Self.nms(results, iouThreshold: configuration.nmsIoU)
        }
        return results.sorted { $0.score > $1.score }
    }

    static func nms(_ blocks: [TextBlock], iouThreshold: Float) -> [TextBlock] {
        var kept: [TextBlock] = []
        for block in blocks.sorted(by: { $0.score > $1.score }) {
            let overlaps = kept.contains { other in
                other.kind == block.kind && iou(other.rect, block.rect) > iouThreshold
            }
            if !overlaps { kept.append(block) }
        }
        return kept
    }

    static func iou(_ a: CGRect, _ b: CGRect) -> Float {
        let intersection = a.intersection(b)
        guard !intersection.isNull else { return 0 }
        let interArea = intersection.width * intersection.height
        let union = a.width * a.height + b.width * b.height - interArea
        return union > 0 ? Float(interArea / union) : 0
    }
}
