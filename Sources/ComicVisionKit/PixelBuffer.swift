import CoreGraphics
import CoreML
import Foundation
import ImageIO
import UniformTypeIdentifiers

public enum ComicVisionError: LocalizedError {
    case missingAsset(String, URL)
    case unreadableImage(String)
    case modelFailure(String)
    case invalidOutput(String)
    case invalidArgument(String)

    public var errorDescription: String? {
        switch self {
        case let .missingAsset(name, root):
            return "Missing asset '\(name)' in \(root.path). Run Scripts/install-models.sh <source-directory>."
        case let .unreadableImage(path):
            return "Cannot decode an image at \(path)."
        case let .modelFailure(message):
            return "Core ML failed: \(message)"
        case let .invalidOutput(message):
            return "Unexpected model output: \(message)"
        case let .invalidArgument(message):
            return "Invalid argument: \(message)"
        }
    }
}

/// A decoded RGBA8 image with **top-left origin**, matching the coordinate space
/// used by `CGImage.cropping(to:)` and by every model in this package.
public struct PixelBuffer: Sendable {
    public let width: Int
    public let height: Int
    public var rgba: [UInt8]

    public init(width: Int, height: Int, rgba: [UInt8]? = nil) {
        self.width = width
        self.height = height
        self.rgba = rgba ?? [UInt8](repeating: 255, count: width * height * 4)
    }

    public init(cgImage: CGImage) {
        let w = cgImage.width
        let h = cgImage.height
        var bytes = [UInt8](repeating: 255, count: w * h * 4)
        bytes.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress,
                  let context = CGContext(
                      data: base, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                      space: CGColorSpaceCreateDeviceRGB(),
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
            else { return }
            context.interpolationQuality = .high
            context.draw(cgImage, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        self.init(width: w, height: h, rgba: bytes)
    }

    public func makeCGImage() -> CGImage? {
        var bytes = rgba
        return bytes.withUnsafeMutableBytes { raw -> CGImage? in
            guard let base = raw.baseAddress,
                  let context = CGContext(
                      data: base, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                      space: CGColorSpaceCreateDeviceRGB(),
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
            else { return nil }
            return context.makeImage()
        }
    }

    public func resized(toWidth newWidth: Int, height newHeight: Int) -> PixelBuffer {
        guard newWidth != width || newHeight != height else { return self }
        guard let source = makeCGImage() else { return self }
        var target = PixelBuffer(width: newWidth, height: newHeight)
        target.rgba.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress,
                  let context = CGContext(
                      data: base, width: newWidth, height: newHeight, bitsPerComponent: 8, bytesPerRow: newWidth * 4,
                      space: CGColorSpaceCreateDeviceRGB(),
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
            else { return }
            context.interpolationQuality = .high
            context.draw(source, in: CGRect(x: 0, y: 0, width: newWidth, height: newHeight))
        }
        return target
    }

    /// Letterboxes the image into an exact canvas, preserving aspect ratio.
    /// Used by the CTC recognizers, which only accept a fixed input size.
    public func fitted(toWidth targetWidth: Int, height targetHeight: Int, background: RGBColor = .white) -> PixelBuffer {
        guard targetWidth > 0, targetHeight > 0 else { return self }
        var canvas = PixelBuffer(width: targetWidth, height: targetHeight)
        let r = UInt8(min(255, max(0, background.red * 255)))
        let g = UInt8(min(255, max(0, background.green * 255)))
        let b = UInt8(min(255, max(0, background.blue * 255)))
        for index in stride(from: 0, to: canvas.rgba.count, by: 4) {
            canvas.rgba[index] = r
            canvas.rgba[index + 1] = g
            canvas.rgba[index + 2] = b
            canvas.rgba[index + 3] = 255
        }
        guard let source = makeCGImage() else { return canvas }
        let scale = min(CGFloat(targetWidth) / CGFloat(width), CGFloat(targetHeight) / CGFloat(height))
        let drawWidth = CGFloat(width) * scale
        let drawHeight = CGFloat(height) * scale
        let rect = CGRect(
            x: (CGFloat(targetWidth) - drawWidth) / 2,
            y: (CGFloat(targetHeight) - drawHeight) / 2,
            width: drawWidth, height: drawHeight)
        canvas.rgba.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress,
                  let context = CGContext(
                      data: base, width: targetWidth, height: targetHeight, bitsPerComponent: 8,
                      bytesPerRow: targetWidth * 4, space: CGColorSpaceCreateDeviceRGB(),
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
            else { return }
            context.interpolationQuality = .high
            context.draw(source, in: rect)
        }
        return canvas
    }

    /// Crops using a top-left-origin rect, clamped to the image bounds.
    public func cropped(to rect: CGRect) -> PixelBuffer {
        let x0 = max(0, min(width - 1, Int(rect.minX.rounded(.down))))
        let y0 = max(0, min(height - 1, Int(rect.minY.rounded(.down))))
        let x1 = max(x0 + 1, min(width, Int(rect.maxX.rounded(.up))))
        let y1 = max(y0 + 1, min(height, Int(rect.maxY.rounded(.up))))
        let w = x1 - x0
        let h = y1 - y0
        var out = [UInt8](repeating: 255, count: w * h * 4)
        for y in 0..<h {
            let src = ((y + y0) * width + x0) * 4
            let dst = y * w * 4
            out.replaceSubrange(dst..<(dst + w * 4), with: rgba[src..<(src + w * 4)])
        }
        return PixelBuffer(width: w, height: h, rgba: out)
    }

    public func color(atX x: Int, y: Int) -> RGBColor {
        let cx = max(0, min(width - 1, x))
        let cy = max(0, min(height - 1, y))
        let o = (cy * width + cx) * 4
        return RGBColor(
            red: Float(rgba[o]) / 255,
            green: Float(rgba[o + 1]) / 255,
            blue: Float(rgba[o + 2]) / 255)
    }

    /// Median colour of the pixels inside `rect` whose mask value is below `maskThreshold`.
    /// This is how ComicVision picks the fill colour for `.standard` rendering.
    public func medianColor(in rect: CGRect, excludingMask mask: Mask?, threshold maskThreshold: Float) -> RGBColor? {
        let x0 = max(0, Int(rect.minX.rounded(.down)))
        let y0 = max(0, Int(rect.minY.rounded(.down)))
        let x1 = min(width, Int(rect.maxX.rounded(.up)))
        let y1 = min(height, Int(rect.maxY.rounded(.up)))
        guard x1 > x0, y1 > y0 else { return nil }

        var reds: [Float] = []
        var greens: [Float] = []
        var blues: [Float] = []
        reds.reserveCapacity((x1 - x0) * (y1 - y0) / 4)
        greens.reserveCapacity(reds.capacity)
        blues.reserveCapacity(reds.capacity)

        for y in y0..<y1 {
            for x in x0..<x1 {
                if let mask, mask.sampleNormalized(x: x, y: y, width: width, height: height) > maskThreshold {
                    continue
                }
                let o = (y * width + x) * 4
                reds.append(Float(rgba[o]))
                greens.append(Float(rgba[o + 1]))
                blues.append(Float(rgba[o + 2]))
            }
        }
        guard !reds.isEmpty else { return nil }
        reds.sort()
        greens.sort()
        blues.sort()
        let mid = reds.count / 2
        return RGBColor(
            red: reds[mid] / 255,
            green: greens[mid] / 255,
            blue: blues[mid] / 255)
    }

    public func composited(_ other: PixelBuffer, alpha: Mask) -> PixelBuffer {
        guard other.width == width, other.height == height else { return self }
        var out = self
        for y in 0..<height {
            for x in 0..<width {
                let a = min(1, max(0, alpha.sample(x: x, y: y)))
                guard a > 0 else { continue }
                let o = (y * width + x) * 4
                for c in 0..<3 {
                    out.rgba[o + c] = UInt8(
                        min(255, max(0, Float(rgba[o + c]) * (1 - a) + Float(other.rgba[o + c]) * a)))
                }
                out.rgba[o + 3] = 255
            }
        }
        return out
    }
}

public struct RGBColor: Equatable, Sendable {
    public var red: Float
    public var green: Float
    public var blue: Float

    public init(red: Float, green: Float, blue: Float) {
        self.red = red
        self.green = green
        self.blue = blue
    }

    /// Perceptual luminance in `[0, 1]`; use it to choose a contrasting text colour.
    public var luminance: Float { 0.299 * red + 0.587 * green + 0.114 * blue }

    public static let white = RGBColor(red: 1, green: 1, blue: 1)
    public static let black = RGBColor(red: 0, green: 0, blue: 0)

    public func cgColor(alpha: CGFloat = 1) -> CGColor {
        CGColor(
            colorSpace: CGColorSpaceCreateDeviceRGB(),
            components: [CGFloat(red), CGFloat(green), CGFloat(blue), alpha]) ?? CGColor(gray: 0, alpha: 1)
    }
}

public enum Tensor {
    /// Converts a `PixelBuffer` into a `[1, channels, height, width]` array in `[0, 1]`.
    /// Images are letterbox-stretched, which is what the shipped models were traced with.
    public static func nchw(
        from buffer: PixelBuffer,
        width: Int,
        height: Int,
        channels: Int = 3,
        grayscale: Bool = false,
        dataType: MLMultiArrayDataType = .float32
    ) throws -> MLMultiArray {
        let source = buffer.width == width && buffer.height == height
            ? buffer
            : buffer.resized(toWidth: width, height: height)
        let shape = [1, channels, height, width].map { NSNumber(value: $0) }
        let array = try MLMultiArray(shape: shape, dataType: dataType)
        let strideC = array.strides[1].intValue
        let strideH = array.strides[2].intValue
        let strideW = array.strides[3].intValue
        let pointer = array.dataPointer
        let pixelCount = width * height

        for y in 0..<height {
            let row = y * source.width * 4
            for x in 0..<width {
                let o = row + x * 4
                let r = Float(source.rgba[o]) / 255
                let g = Float(source.rgba[o + 1]) / 255
                let b = Float(source.rgba[o + 2]) / 255
                let values: [Float] = grayscale ? [0.299 * r + 0.587 * g + 0.114 * b] : [r, g, b]
                for channel in 0..<channels {
                    let index = channel * strideC + y * strideH + x * strideW
                    write(values[channel], to: pointer, at: index, dataType: dataType)
                }
            }
        }
        _ = pixelCount
        return array
    }

    public static func write(_ value: Float, to pointer: UnsafeMutableRawPointer, at index: Int, dataType: MLMultiArrayDataType) {
        switch dataType {
        case .float16:
            pointer.assumingMemoryBound(to: Float16.self)[index] = Float16(value)
        case .double:
            pointer.assumingMemoryBound(to: Double.self)[index] = Double(value)
        case .int32:
            pointer.assumingMemoryBound(to: Int32.self)[index] = Int32(value)
        default:
            pointer.assumingMemoryBound(to: Float.self)[index] = value
        }
    }

    public static func floats(_ array: MLMultiArray) -> [Float] {
        let count = array.count
        var out = [Float](repeating: 0, count: count)
        switch array.dataType {
        case .float16:
            let pointer = array.dataPointer.assumingMemoryBound(to: Float16.self)
            for i in 0..<count { out[i] = Float(pointer[i]) }
        case .double:
            let pointer = array.dataPointer.assumingMemoryBound(to: Double.self)
            for i in 0..<count { out[i] = Float(pointer[i]) }
        case .int32:
            let pointer = array.dataPointer.assumingMemoryBound(to: Int32.self)
            for i in 0..<count { out[i] = Float(pointer[i]) }
        default:
            let pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<count { out[i] = pointer[i] }
        }
        return out
    }

    public static func int32(_ array: MLMultiArray) -> [Int32] {
        let count = array.count
        var out = [Int32](repeating: 0, count: count)
        let pointer = array.dataPointer.assumingMemoryBound(to: Int32.self)
        for i in 0..<count { out[i] = pointer[i] }
        return out
    }
}

public enum ImageFile {
    public static func load(_ path: String) throws -> CGImage {
        guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil)
        else { throw ComicVisionError.unreadableImage(path) }
        return image
    }

    public static func write(_ image: CGImage, to path: String) throws {
        let url = URL(fileURLWithPath: path)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        guard let destination = CGImageDestinationCreateWithURL(
            url as CFURL, UTType.png.identifier as CFString, 1, nil)
        else { throw ComicVisionError.invalidArgument("cannot write \(path)") }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else {
            throw ComicVisionError.invalidArgument("cannot finalize \(path)")
        }
    }
}
