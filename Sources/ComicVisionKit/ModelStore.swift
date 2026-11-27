import CoreML
import Foundation

/// Core ML packages the pipeline can run. The bundles live in `models/` by default;
/// point `ModelStore(root:)` at another directory containing `m1.mlmodelc` …
/// `m11.mlmodelc` plus `m4.txt`, `m10.txt`, `m12.txt`. See docs/MODELS.md.
public enum Model: String, CaseIterable, Sendable {
    case visionEncoder = "m1"
    case crossKV = "m2"
    case textDecoder = "m3"
    case blockDetector = "m5"
    case glyphMask = "m6"
    case inpainter = "m7"
    case lineMask = "m8"
    case wideOCR = "m9"
    case koreanOCR = "m11"

    /// Graphs whose exported GPU/ANE path is broken: they must run on CPU.
    /// `ModelStore` enforces this so callers cannot load them with `.all`.
    public static let cpuOnlyModels: Set<Model> = [.lineMask, .wideOCR, .koreanOCR]
}

public enum Vocabulary: String, CaseIterable, Sendable {
    case mangaVocabulary = "m4.txt"
    case wideVocabulary = "m10.txt"
    case koreanVocabulary = "m12.txt"

    public var charsetOffset: Int {
        switch self {
        case .wideVocabulary: 1  // charset has no blank line: class 0 is CTC blank
        case .mangaVocabulary, .koreanVocabulary: 0
        }
    }
}

public final class ModelStore {
    public let root: URL
    public let computeUnits: MLComputeUnits
    private struct CacheKey: Hashable {
        let model: Model
        let units: MLComputeUnits
    }
    private var cache: [CacheKey: MLModel] = [:]
    private let lock = NSLock()

    public init(root: URL? = nil, computeUnits: MLComputeUnits = .all) {
        self.root = root ?? Self.defaultRoot()
        self.computeUnits = computeUnits
    }

    public static func defaultRoot() -> URL {
        if let path = ProcessInfo.processInfo.environment["COMICVISION_MODELS"], !path.isEmpty {
            return URL(fileURLWithPath: path)
        }
        let local = URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent("models")
        if FileManager.default.fileExists(atPath: local.path) { return local }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/ComicVision/models")
    }

    public func url(for model: Model) -> URL {
        root.appendingPathComponent("\(model.rawValue).mlmodelc")
    }

    public func model(_ model: Model, computeUnits: MLComputeUnits? = nil) throws -> MLModel {
        // Three graphs misbehave on Apple's GPU/ANE path with these exports:
        // - m8 takes a flexible page size; its `expand_dims` graph trips MPSGraph on the
        //   first prediction ("shape for TensorData is not static"), which is a process
        //   trap rather than a thrown error.
        // - m9 and m11 are CTC recognisers. With `.all` they return a class-index ramp
        //   (argmax climbing 1 per timestep) instead of text, and can trap the process.
        //   On CPU the same crops decode normally. Pin them instead of retrying, since a
        //   trap cannot be caught.
        let units = Model.cpuOnlyModels.contains(model) ? .cpuOnly : (computeUnits ?? self.computeUnits)
        let key = CacheKey(model: model, units: units)
        lock.lock()
        defer { lock.unlock() }
        if let cached = cache[key] { return cached }
        let url = self.url(for: model)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw ComicVisionError.missingAsset(model.rawValue, root)
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units
        let loaded = try MLModel(contentsOf: url, configuration: configuration)
        cache[key] = loaded
        return loaded
    }

    public func run(_ model: Model, inputs: [String: Any],
                    computeUnits: MLComputeUnits? = nil) throws -> MLFeatureProvider {
        let provider = try MLDictionaryFeatureProvider(dictionary: inputs)
        return try self.model(model, computeUnits: computeUnits).prediction(from: provider)
    }

    public func vocabulary(_ vocabulary: Vocabulary) throws -> [String] {
        let url = root.appendingPathComponent(vocabulary.rawValue)
        guard let text = try? String(contentsOf: url, encoding: .utf8) else {
            throw ComicVisionError.missingAsset(vocabulary.rawValue, root)
        }
        return text.components(separatedBy: "\n")
    }
}
