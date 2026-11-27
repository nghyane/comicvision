import CoreGraphics
import CoreML
import Foundation

public struct Recognition: Sendable {
    public let text: String
    /// Mean (or geometric-mean) probability of the emitted characters, in `[0, 1]`.
    public let confidence: Float

    public init(text: String, confidence: Float) {
        self.text = text
        self.confidence = confidence
    }

    public static let empty = Recognition(text: "", confidence: 0)
}

public enum Script: Sendable {
    case none, kana, hangul, han, latin

    public var isCJK: Bool { self != .latin && self != .none }
}

public enum ScriptDetector {
    public static func dominant(of text: String) -> Script {
        var kana = 0, hangul = 0, han = 0, latin = 0
        for scalar in text.unicodeScalars {
            switch scalar.value {
            case 0x3040...0x30FF, 0x31F0...0x31FF: kana += 1
            case 0xAC00...0xD7AF, 0x1100...0x11FF, 0x3130...0x318F: hangul += 1
            case 0x4E00...0x9FFF, 0x3400...0x4DBF, 0xF900...0xFAFF: han += 1
            case 0x0041...0x007A, 0x00C0...0x024F: latin += 1
            default: continue
            }
        }
        let total = kana + hangul + han + latin
        guard total > 0 else { return .none }
        if hangul * 2 >= total { return .hangul }
        if kana * 4 >= total { return .kana }
        if han * 2 >= total { return .han }
        return .latin
    }
}

/// Visual encoder + cross-attention KV + autoregressive decoder (manga-ocr architecture).
/// Runs per text block: a full bubble, several vertical columns at once.
public final class MangaOCRRecognizer {
    public struct Configuration: Sendable {
        public var maxTokens = 128
        public var startToken = 2
        public var endToken = 3
        public var imageSize = 224
        public var cacheLength = 128

        public init() {}
    }

    private let store: ModelStore
    private let computeUnits: MLComputeUnits
    private let vocabulary: [String]

    public init(store: ModelStore, computeUnits: MLComputeUnits = .all) throws {
        self.store = store
        self.computeUnits = computeUnits
        self.vocabulary = try store.vocabulary(.mangaVocabulary)
    }

    public func recognize(_ crop: CGImage, configuration: Configuration = Configuration()) throws -> Recognition {
        let size = configuration.imageSize
        let page = PixelBuffer(cgImage: crop)
        let pixels = try Tensor.nchw(from: page, width: size, height: size, channels: 3)

        let encoded = try store.run(
            .visionEncoder, inputs: ["pixel_values": pixels], computeUnits: computeUnits)
        guard let hidden = encoded.featureValue(for: "encoder_hidden_states")?.multiArrayValue else {
            throw ComicVisionError.invalidOutput("vision encoder returned no hidden states")
        }
        let projected = try store.run(
            .crossKV, inputs: ["encoder_hidden_states": hidden], computeUnits: computeUnits)
        guard let crossK = projected.featureValue(for: "cross_k")?.multiArrayValue,
              let crossV = projected.featureValue(for: "cross_v")?.multiArrayValue
        else { throw ComicVisionError.invalidOutput("cross-KV projection returned no tensors") }

        var state = CacheState(
            k0: try Self.emptyCache(length: configuration.cacheLength),
            v0: try Self.emptyCache(length: configuration.cacheLength),
            k1: try Self.emptyCache(length: configuration.cacheLength),
            v1: try Self.emptyCache(length: configuration.cacheLength))

        var token = Int32(configuration.startToken)
        var text = ""
        var probabilities: [Float] = []

        for position in 0..<configuration.maxTokens {
            let tokenArray = try MLMultiArray(shape: [1, 1], dataType: .int32)
            tokenArray[0] = NSNumber(value: token)
            let positionArray = try MLMultiArray(shape: [1], dataType: .int32)
            positionArray[0] = NSNumber(value: position)

            let output = try store.run(.textDecoder, inputs: [
                "token_id": tokenArray,
                "position": positionArray,
                "cross_k": crossK,
                "cross_v": crossV,
                "k_cache_0_in": state.k0,
                "v_cache_0_in": state.v0,
                "k_cache_1_in": state.k1,
                "v_cache_1_in": state.v1,
            ], computeUnits: computeUnits)

            guard let nextToken = output.featureValue(for: "next_token")?.multiArrayValue,
                  let probability = output.featureValue(for: "next_token_probability")?.multiArrayValue,
                  let k0 = output.featureValue(for: "k_cache_0_out")?.multiArrayValue,
                  let v0 = output.featureValue(for: "v_cache_0_out")?.multiArrayValue,
                  let k1 = output.featureValue(for: "k_cache_1_out")?.multiArrayValue,
                  let v1 = output.featureValue(for: "v_cache_1_out")?.multiArrayValue
            else { throw ComicVisionError.invalidOutput("decoder returned an incomplete step") }

            token = nextToken[0].int32Value
            state = CacheState(k0: k0, v0: v0, k1: k1, v1: v1)

            // Position 0 always echoes the start token; it is not part of the answer.
            if position > 0 {
                if Int(token) == configuration.endToken { break }
                let index = Int(token)
                if index >= 0, index < vocabulary.count, !vocabulary[index].isEmpty {
                    text += vocabulary[index]
                }
                probabilities.append(probability[0].floatValue)
            } else if Int(token) == configuration.endToken {
                break
            }
        }

        let confidence = probabilities.isEmpty
            ? 0
            : min(1, max(0, probabilities.reduce(0, +) / Float(probabilities.count)))
        return Recognition(text: text, confidence: confidence)
    }

    private struct CacheState {
        var k0: MLMultiArray
        var v0: MLMultiArray
        var k1: MLMultiArray
        var v1: MLMultiArray
    }

    private static func emptyCache(length: Int) throws -> MLMultiArray {
        let array = try MLMultiArray(
            shape: [1, 12, NSNumber(value: length), 64], dataType: .float16)
        let count = array.count
        let pointer = array.dataPointer.assumingMemoryBound(to: Float16.self)
        for index in 0..<count { pointer[index] = 0 }
        return array
    }
}

/// CTC recognizer for a horizontal text line (Chinese + Japanese, PP-OCR style).
public final class WideOCRRecognizer {
    public struct Configuration: Sendable {
        public var height = 48
        public var width = 640
        public var blankIndex = 0
        /// class index -> vocabulary index (the blank occupies slot 0 on top of the charset).
        public var vocabularyOffset = -1
        public var padColor = RGBColor.white
        /// The exported graph already ends in softmax: every timestep row sums to 1 and
        /// lies in `[0, 1]`. Applying softmax again flattens confidence to ~1e-4 and makes
        /// the pipeline discard otherwise good lines.
        public var applySoftmax = false

        public init() {}
    }

    private let store: ModelStore
    private let computeUnits: MLComputeUnits
    private let vocabulary: [String]

    public init(store: ModelStore, computeUnits: MLComputeUnits = .all) throws {
        self.store = store
        self.computeUnits = computeUnits
        self.vocabulary = try store.vocabulary(.wideVocabulary)
    }

    public func recognize(_ crop: CGImage, configuration: Configuration = Configuration()) throws -> Recognition {
        let page = PixelBuffer(cgImage: crop)
        let fitted = page.fitted(
            toWidth: configuration.width, height: configuration.height, background: configuration.padColor)
        let input = try Tensor.nchw(
            from: fitted, width: configuration.width, height: configuration.height, channels: 3)
        let output = try store.run(.wideOCR, inputs: ["x": input], computeUnits: computeUnits)
        guard let logits = output.featureValue(for: "logits")?.multiArrayValue else {
            throw ComicVisionError.invalidOutput("wide recognizer returned no logits")
        }
        return CTC.decode(
            Tensor.floats(logits),
            timeSteps: 80,
            classes: 18710,
            vocabulary: vocabulary,
            blankIndex: configuration.blankIndex,
            vocabularyOffset: configuration.vocabularyOffset,
            applySoftmax: configuration.applySoftmax)
    }
}

/// CRNN + CTC recognizer for a horizontal Korean line (64×100 grayscale).
public final class KoreanOCRRecognizer {
    public struct Configuration: Sendable {
        public var height = 64
        public var width = 100
        public var blankIndex = 0
        public var vocabularyOffset = 0
        public var padColor = RGBColor.white
        public var applySoftmax = false

        public init() {}
    }

    private let store: ModelStore
    private let computeUnits: MLComputeUnits
    private let vocabulary: [String]

    public init(store: ModelStore, computeUnits: MLComputeUnits = .all) throws {
        self.store = store
        self.computeUnits = computeUnits
        self.vocabulary = try store.vocabulary(.koreanVocabulary)
    }

    public func recognize(_ crop: CGImage, configuration: Configuration = Configuration()) throws -> Recognition {
        let page = PixelBuffer(cgImage: crop)
        let fitted = page.fitted(
            toWidth: configuration.width, height: configuration.height, background: configuration.padColor)
        let input = try Tensor.nchw(
            from: fitted,
            width: configuration.width, height: configuration.height,
            channels: 1, grayscale: true)
        let output = try store.run(.koreanOCR, inputs: ["x": input], computeUnits: computeUnits)
        guard let logits = output.featureValue(for: "logits")?.multiArrayValue else {
            throw ComicVisionError.invalidOutput("Korean recognizer returned no logits")
        }
        return CTC.decode(
            Tensor.floats(logits),
            timeSteps: 100,
            classes: 2589,
            vocabulary: vocabulary,
            blankIndex: configuration.blankIndex,
            vocabularyOffset: configuration.vocabularyOffset,
            applySoftmax: configuration.applySoftmax)
    }
}

enum CTC {
    static func decode(
        _ values: [Float],
        timeSteps: Int,
        classes: Int,
        vocabulary: [String],
        blankIndex: Int,
        vocabularyOffset: Int,
        applySoftmax: Bool
    ) -> Recognition {
        guard values.count >= timeSteps * classes else { return .empty }
        var text = ""
        var logProbabilities: [Float] = []
        var previous = -1

        for step in 0..<timeSteps {
            let base = step * classes
            var best = 0
            var bestValue = -Float.greatestFiniteMagnitude
            for index in 0..<classes {
                let value = values[base + index]
                if value > bestValue {
                    bestValue = value
                    best = index
                }
            }

            let probability: Float
            if applySoftmax {
                var sum: Float = 0
                for index in 0..<classes { sum += exp(values[base + index] - bestValue) }
                probability = sum > 0 ? 1 / sum : 0
            } else {
                probability = max(0, min(1, bestValue))
            }

            defer { previous = best }
            guard best != previous else { continue }
            guard best != blankIndex else { continue }
            let index = best + vocabularyOffset
            guard index >= 0, index < vocabulary.count else { continue }
            text += vocabulary[index]
            logProbabilities.append(probability > 1e-6 ? log(probability) : log(1e-6))
        }

        let confidence: Float
        if logProbabilities.isEmpty {
            confidence = 0
        } else {
            confidence = exp(logProbabilities.reduce(0, +) / Float(logProbabilities.count))
        }
        return Recognition(text: text, confidence: confidence)
    }
}
