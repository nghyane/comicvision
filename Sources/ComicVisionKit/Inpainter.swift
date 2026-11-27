import CoreGraphics
import CoreML
import Foundation

/// AOT-GAN inpainting (model `m7`): 512×512 tile, RGB + binary mask → repainted RGB.
/// The model returns a composite (`image * (1 - mask) + generated * mask`), so the
/// library copies back only the pixels that the mask asked to erase.
public final class Inpainter {
    public struct Configuration: Sendable {
        public var tileSize = 512
        public var overlap = 64
        /// Mask values above this are erased.
        public var maskThreshold: Float = 0.35
        public init() {}
    }

    private let store: ModelStore
    private let computeUnits: MLComputeUnits

    public init(store: ModelStore, computeUnits: MLComputeUnits = .all) {
        self.store = store
        self.computeUnits = computeUnits
    }

    public func removeText(from image: CGImage, region: CGRect,
                           mask: Mask, configuration: Configuration = Configuration()) throws -> CGImage {
        var page = PixelBuffer(cgImage: image)
        let canvas = CGRect(x: 0, y: 0, width: page.width, height: page.height)
        let tileSize = configuration.tileSize
        let step = max(1, tileSize - configuration.overlap)
        let area = region.intersection(canvas).insetBy(dx: -CGFloat(configuration.overlap),
                                                      dy: -CGFloat(configuration.overlap))
        let bounds = area.intersection(canvas)
        guard bounds.width > 1, bounds.height > 1 else { return image }

        var y = Int(bounds.minY)
        while y < Int(bounds.maxY) {
            var x = Int(bounds.minX)
            while x < Int(bounds.maxX) {
                let tileRect = CGRect(x: x, y: y, width: tileSize, height: tileSize)
                if let cleaned = try cleanTile(page, rect: tileRect, mask: mask, configuration: configuration) {
                    page = cleaned
                }
                x += step
            }
            y += step
        }
        guard let output = page.makeCGImage() else {
            throw ComicVisionError.invalidOutput("inpainter could not rebuild the page")
        }
        return output
    }

    private func cleanTile(_ page: PixelBuffer, rect: CGRect, mask: Mask,
                           configuration: Configuration) throws -> PixelBuffer? {
        let tileSize = configuration.tileSize
        var tile = [UInt8](repeating: 255, count: tileSize * tileSize * 4)
        var localMask = Mask(width: tileSize, height: tileSize, values: [Float](repeating: 0, count: tileSize * tileSize))
        var hits = 0

        for ty in 0..<tileSize {
            let sy = Int(rect.minY) + ty
            guard sy >= 0, sy < page.height else { continue }
            for tx in 0..<tileSize {
                let sx = Int(rect.minX) + tx
                guard sx >= 0, sx < page.width else { continue }
                let src = (sy * page.width + sx) * 4
                let dst = (ty * tileSize + tx) * 4
                tile[dst] = page.rgba[src]
                tile[dst + 1] = page.rgba[src + 1]
                tile[dst + 2] = page.rgba[src + 2]
                tile[dst + 3] = 255
                let value = mask.sampleNormalized(x: sx, y: sy, width: page.width, height: page.height)
                if value > configuration.maskThreshold {
                    localMask.values[ty * tileSize + tx] = 1
                    hits += 1
                }
            }
        }
        guard hits > 0 else { return nil }

        let tileBuffer = PixelBuffer(width: tileSize, height: tileSize, rgba: tile)
        let image = try Tensor.nchw(from: tileBuffer, width: tileSize, height: tileSize,
                                    channels: 3, dataType: .float16)
        let maskArray = try MLMultiArray(shape: [1, 1, NSNumber(value: tileSize), NSNumber(value: tileSize)],
                                         dataType: .float16)
        for i in 0..<(tileSize * tileSize) {
            Tensor.write(Float(localMask.values[i]), to: maskArray.dataPointer, at: i, dataType: .float16)
        }

        let output = try store.run(.inpainter,
                                   inputs: ["image": image, "mask": maskArray],
                                   computeUnits: computeUnits)
        guard let painted = output.featureValue(for: "output")?.multiArrayValue else {
            throw ComicVisionError.invalidOutput("inpainter returned no output")
        }
        let values = Tensor.floats(painted)
        let plane = tileSize * tileSize
        var result = page
        for ty in 0..<tileSize {
            let sy = Int(rect.minY) + ty
            guard sy >= 0, sy < result.height else { continue }
            for tx in 0..<tileSize {
                let sx = Int(rect.minX) + tx
                guard sx >= 0, sx < result.width else { continue }
                let index = ty * tileSize + tx
                guard localMask.values[index] > 0 else { continue }
                let dst = (sy * result.width + sx) * 4
                let r = values[index] * 255
                let g = values[plane + index] * 255
                let b = values[2 * plane + index] * 255
                result.rgba[dst] = UInt8(min(255, max(0, r)))
                result.rgba[dst + 1] = UInt8(min(255, max(0, g)))
                result.rgba[dst + 2] = UInt8(min(255, max(0, b)))
                result.rgba[dst + 3] = 255
            }
        }
        return result
    }
}
