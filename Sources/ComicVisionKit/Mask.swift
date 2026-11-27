import CoreGraphics
import CoreML
import Foundation

/// A single-channel float map in `[0, 1]` in page pixel coordinates (top-left origin).
public struct Mask: Sendable {
    public let width: Int
    public let height: Int
    public var values: [Float]

    public init(width: Int, height: Int, values: [Float]? = nil) {
        self.width = width
        self.height = height
        self.values = values ?? [Float](repeating: 0, count: width * height)
    }

    /// Wraps a Core ML mask. `width`/`height` default to the tensor's last two dimensions.
    public init(_ array: MLMultiArray, width: Int? = nil, height: Int? = nil) throws {
        let shape = array.shape.map(\.intValue)
        let w = width ?? (shape.count >= 2 ? shape[shape.count - 1] : 0)
        let h = height ?? (shape.count >= 2 ? shape[shape.count - 2] : 0)
        guard w > 0, h > 0, array.count >= w * h else {
            throw ComicVisionError.invalidOutput("mask shape \(shape) cannot hold \(w)x\(h)")
        }
        let flat = Tensor.floats(array)
        self.init(width: w, height: h, values: Array(flat[0..<(w * h)]))
    }

    public var count: Int { width * height }

    public var maximum: Float { values.max() ?? 0 }

    public func value(x: Int, y: Int) -> Float {
        guard x >= 0, y >= 0, x < width, y < height else { return 0 }
        return values[y * width + x]
    }

    /// Nearest-neighbour sample of the mask for `(x, y)` expressed in another resolution.
    public func sampleNormalized(x: Int, y: Int, width otherWidth: Int, height otherHeight: Int) -> Float {
        let sx = min(width - 1, max(0, x * width / max(1, otherWidth)))
        let sy = min(height - 1, max(0, y * height / max(1, otherHeight)))
        return value(x: sx, y: sy)
    }

    /// Samples the mask at a page pixel, with bilinear interpolation.
    public func sample(x: Int, y: Int) -> Float {
        value(x: x, y: y)
    }

    public func resized(toWidth newWidth: Int, height newHeight: Int) -> Mask {
        guard newWidth != width || newHeight != height, newWidth > 0, newHeight > 0 else { return self }
        var out = [Float](repeating: 0, count: newWidth * newHeight)
        let xScale = Float(width) / Float(newWidth)
        let yScale = Float(height) / Float(newHeight)
        for y in 0..<newHeight {
            let sy = (Float(y) + 0.5) * yScale - 0.5
            let y0 = max(0, min(height - 1, Int(sy.rounded(.down))))
            let y1 = min(height - 1, y0 + 1)
            let wy = min(1, max(0, sy - Float(y0)))
            for x in 0..<newWidth {
                let sx = (Float(x) + 0.5) * xScale - 0.5
                let x0 = max(0, min(width - 1, Int(sx.rounded(.down))))
                let x1 = min(width - 1, x0 + 1)
                let wx = min(1, max(0, sx - Float(x0)))
                let a = value(x: x0, y: y0) * (1 - wx) + value(x: x1, y: y0) * wx
                let b = value(x: x0, y: y1) * (1 - wx) + value(x: x1, y: y1) * wx
                out[y * newWidth + x] = a * (1 - wy) + b * wy
            }
        }
        return Mask(width: newWidth, height: newHeight, values: out)
    }

    public func binarized(threshold: Float) -> Mask {
        Mask(width: width, height: height, values: values.map { $0 >= threshold ? 1 : 0 })
    }

    /// Separable max filter: grows the mask by `radius` pixels.
    public func dilated(radius: Int) -> Mask {
        guard radius > 0 else { return self }
        var horizontal = [Float](repeating: 0, count: count)
        for y in 0..<height {
            let row = y * width
            for x in 0..<width {
                var best: Float = 0
                let lower = max(0, x - radius)
                let upper = min(width - 1, x + radius)
                for k in lower...upper where values[row + k] > best { best = values[row + k] }
                horizontal[row + x] = best
            }
        }
        var out = [Float](repeating: 0, count: count)
        for x in 0..<width {
            for y in 0..<height {
                var best: Float = 0
                let lower = max(0, y - radius)
                let upper = min(height - 1, y + radius)
                for k in lower...upper {
                    let v = horizontal[k * width + x]
                    if v > best { best = v }
                }
                out[y * width + x] = best
            }
        }
        return Mask(width: width, height: height, values: out)
    }

    /// Copies `other` into this mask with its top-left corner at `origin`, clipping at
    /// this mask's edges. Pixels already present are overwritten, not blended.
    public mutating func blit(_ other: Mask, at origin: CGPoint) {
        let x0 = Int(origin.x.rounded())
        let y0 = Int(origin.y.rounded())
        let startX = max(0, -x0)
        let startY = max(0, -y0)
        let endX = min(other.width, width - x0)
        let endY = min(other.height, height - y0)
        guard endX > startX, endY > startY else { return }
        for y in startY..<endY {
            let source = y * other.width
            let destination = (y + y0) * width + x0
            for x in startX..<endX {
                values[destination + x] = other.values[source + x]
            }
        }
    }

    public func cropped(to rect: CGRect) -> Mask {
        let area = integerBounds(rect)
        let x0 = Int(area.minX), y0 = Int(area.minY)
        let w = Int(area.width), h = Int(area.height)
        var out = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                out[y * w + x] = values[(y + y0) * width + (x + x0)]
            }
        }
        return Mask(width: w, height: h, values: out)
    }

    /// Union of every pixel above `threshold`, in page coordinates.
    public func boundingBox(threshold: Float) -> CGRect? {
        boundingBox(in: CGRect(x: 0, y: 0, width: width, height: height), threshold: threshold)
    }

    /// Union of every pixel above `threshold` inside `rect`, in page coordinates.
    public func boundingBox(in rect: CGRect, threshold: Float) -> CGRect? {
        let area = integerBounds(rect)
        var minX = Int(area.maxX), minY = Int(area.maxY), maxX = -1, maxY = -1
        for y in Int(area.minY)..<Int(area.maxY) {
            let row = y * width
            for x in Int(area.minX)..<Int(area.maxX) where values[row + x] >= threshold {
                if x < minX { minX = x }
                if x > maxX { maxX = x }
                if y < minY { minY = y }
                if y > maxY { maxY = y }
            }
        }
        guard maxX >= minX, maxY >= minY else { return nil }
        return CGRect(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1)
    }

    /// Pixel-aligned bounds used by every crop operation.
    public func integerBounds(_ rect: CGRect) -> CGRect {
        let x0 = max(0, min(width - 1, Int(rect.minX.rounded(.down))))
        let y0 = max(0, min(height - 1, Int(rect.minY.rounded(.down))))
        let x1 = max(x0 + 1, min(width, Int(rect.maxX.rounded(.up))))
        let y1 = max(y0 + 1, min(height, Int(rect.maxY.rounded(.up))))
        return CGRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0)
    }

    /// 8-connected components inside `rect`, returned in page coordinates.
    public func components(in rect: CGRect, threshold: Float, minimumPixels: Int = 12) -> [MaskComponent] {
        let area = integerBounds(rect)
        return cropped(to: area).components(threshold: threshold, minimumPixels: minimumPixels).map {
            MaskComponent(
                boundingBox: $0.boundingBox.offsetBy(dx: area.minX, dy: area.minY),
                pixelCount: $0.pixelCount)
        }
    }

    /// 8-connected components above `threshold`, sorted by reading-independent area.
    public func components(threshold: Float, minimumPixels: Int = 12) -> [MaskComponent] {
        var visited = [Bool](repeating: false, count: count)
        var results: [MaskComponent] = []
        var stack: [Int] = []
        stack.reserveCapacity(1024)

        for start in 0..<count where !visited[start] && values[start] >= threshold {
            stack.removeAll(keepingCapacity: true)
            stack.append(start)
            visited[start] = true
            var minX = width, minY = height, maxX = -1, maxY = -1
            var pixels = 0
            while let index = stack.popLast() {
                let x = index % width
                let y = index / width
                pixels += 1
                if x < minX { minX = x }
                if x > maxX { maxX = x }
                if y < minY { minY = y }
                if y > maxY { maxY = y }
                for dy in -1...1 {
                    let ny = y + dy
                    guard ny >= 0, ny < height else { continue }
                    for dx in -1...1 where !(dx == 0 && dy == 0) {
                        let nx = x + dx
                        guard nx >= 0, nx < width else { continue }
                        let next = ny * width + nx
                        if !visited[next], values[next] >= threshold {
                            visited[next] = true
                            stack.append(next)
                        }
                    }
                }
            }
            guard pixels >= minimumPixels else { continue }
            results.append(MaskComponent(
                boundingBox: CGRect(x: minX, y: minY, width: maxX - minX + 1, height: maxY - minY + 1),
                pixelCount: pixels))
        }
        return results.sorted {
            if $0.boundingBox.minY != $1.boundingBox.minY { return $0.boundingBox.minY < $1.boundingBox.minY }
            return $0.boundingBox.minX < $1.boundingBox.minX
        }
    }

    public func makeCGImage() -> CGImage? {
        var buffer = PixelBuffer(width: width, height: height)
        for i in 0..<count {
            let v = UInt8(min(255, max(0, values[i] * 255)))
            buffer.rgba[i * 4] = v
            buffer.rgba[i * 4 + 1] = v
            buffer.rgba[i * 4 + 2] = v
            buffer.rgba[i * 4 + 3] = 255
        }
        return buffer.makeCGImage()
    }
}

public struct MaskComponent: Sendable {
    public let boundingBox: CGRect
    public let pixelCount: Int
}

public func expanded(_ rect: CGRect, by amount: CGFloat, within size: CGSize? = nil) -> CGRect {
    var out = rect.insetBy(dx: -amount, dy: -amount)
    if let size {
        out.origin.x = max(0, out.origin.x)
        out.origin.y = max(0, out.origin.y)
        out.size.width = min(size.width - out.origin.x, out.size.width)
        out.size.height = min(size.height - out.origin.y, out.size.height)
    }
    return out
}
