import CoreGraphics
import CoreML
import Foundation

/// Glyph-level text mask (1024² network). Returns a page-resolution mask.
public final class GlyphMasker {
    public struct Configuration: Sendable {
        public var inputSize = 1024
        public var threshold: Float = 0.35

        public init() {}
    }

    private let store: ModelStore
    private let computeUnits: MLComputeUnits

    public init(store: ModelStore, computeUnits: MLComputeUnits = .all) {
        self.store = store
        self.computeUnits = computeUnits
    }

    public func mask(in image: CGImage, configuration: Configuration = Configuration()) throws -> Mask {
        let page = PixelBuffer(cgImage: image)
        return try mask(in: page, origin: .zero, configuration: configuration)
    }

    func mask(in page: PixelBuffer, origin: CGPoint, configuration: Configuration) throws -> Mask {
        let size = configuration.inputSize
        let input = try Tensor.nchw(from: page, width: size, height: size, channels: 3)
        let output = try store.run(.glyphMask, inputs: ["images": input], computeUnits: computeUnits)
        guard let seg = output.featureValue(for: "seg")?.multiArrayValue else {
            throw ComicVisionError.invalidOutput("glyph masker returned no seg tensor")
        }
        let raw = try Mask(seg, width: size, height: size)
        return raw.resized(toWidth: page.width, height: page.height)
    }
}

/// Line / column grouping mask (flexible input size, 32-pixel multiples, max 2048).
public final class LineMasker {
    public struct Configuration: Sendable {
        public var threshold: Float = 0.5
        public var maximumDimension = 2048

        public init() {}
    }

    private let store: ModelStore
    private let computeUnits: MLComputeUnits

    public init(store: ModelStore, computeUnits: MLComputeUnits = .all) {
        self.store = store
        self.computeUnits = computeUnits
    }

    public func mask(in image: CGImage, configuration: Configuration = Configuration()) throws -> Mask {
        let page = PixelBuffer(cgImage: image)
        let stride = 32
        var width = min(configuration.maximumDimension, max(stride, page.width / stride * stride))
        var height = min(configuration.maximumDimension, max(stride, page.height / stride * stride))
        if page.width < stride { width = stride }
        if page.height < stride { height = stride }

        let input = try Tensor.nchw(from: page, width: width, height: height, channels: 3)
        let output = try store.run(.lineMask, inputs: ["x": input], computeUnits: computeUnits)
        guard let probMap = output.featureValue(for: "prob_map")?.multiArrayValue else {
            throw ComicVisionError.invalidOutput("line masker returned no prob_map tensor")
        }
        let raw = try Mask(probMap, width: width, height: height)
        return raw.resized(toWidth: page.width, height: page.height)
    }
}
