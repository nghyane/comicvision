import ComicVisionKit
import CoreML
import Foundation

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("error: \(message)\n".utf8))
    exit(1)
}

let usage = """
comicvision — on-device comic translation vision stack (CoreML)

USAGE
  comicvision analyze <page.jpg> [--json out.json]
  comicvision erase   <page.jpg> <out.png> [--advanced]
  comicvision render  <page.jpg> <out.png> [--advanced] [--source japanese]

OPTIONS
  --models <dir>     model directory (default: $COMICVISION_MODELS, ./models,
                     ~/Library/Application Support/ComicVision/models)
  --source <lang>    automatic | japanese | korean | chinese      (default automatic)
  --target <lang>    BCP-47 tag for Apple Translation            (default vi)
  --strategy <s>     fast | balanced | quality                   (default balanced)
  --advanced         AOT-GAN inpainting instead of solid fill
  --vertical         force vertical (column) reading order
  --long             split a webtoon page at whitespace gutters before analysing
  --no-translate     keep the recognised source text
  --cpu              run Core ML on CPU only (some exported graphs trip MPSGraph)
  -v, --verbose      print per-line OCR output
"""

struct Arguments {
    var positional: [String] = []
    var values: [String: String] = [:]
    var flags: Set<String> = []

    init(_ raw: [String]) {
        var index = 0
        while index < raw.count {
            let argument = raw[index]
            if argument.hasPrefix("--") {
                let name = String(argument.dropFirst(2))
                if index + 1 < raw.count, !raw[index + 1].hasPrefix("-") {
                    values[name] = raw[index + 1]
                    index += 2
                } else {
                    flags.insert(name)
                    index += 1
                }
            } else if argument.hasPrefix("-") {
                flags.insert(String(argument.dropFirst()))
                index += 1
            } else {
                positional.append(argument)
                index += 1
            }
        }
    }
}

let arguments = Arguments(Array(CommandLine.arguments.dropFirst()))
guard let command = arguments.positional.first else {
    print(usage)
    exit(2)
}

var configuration = ComicVisionConfiguration()
configuration.computeUnits = arguments.flags.contains("cpu") ? .cpuOnly : .all
if let source = arguments.values["source"], let language = SourceLanguage(rawValue: source) {
    configuration.sourceLanguage = language
}
if let strategy = arguments.values["strategy"], let ocr = OCRStrategy(rawValue: strategy) {
    configuration.ocrStrategy = ocr
}
if arguments.flags.contains("advanced") {
    configuration.renderMode = .advanced
}
if arguments.flags.contains("vertical") {
    configuration.readingDirection = .topToBottom
}

let store = ModelStore(root: arguments.values["models"].map { URL(fileURLWithPath: $0) })
let verbose = arguments.flags.contains("verbose") || arguments.flags.contains("v")

do {
    let pipeline = try ComicVisionPipeline(store: store, configuration: configuration)
    let longPage = arguments.flags.contains("long")
    func analyze(_ page: CGImage) throws -> PageAnalysis {
        longPage ? try pipeline.analyzeLongPage(page) : try pipeline.analyze(page)
    }
    switch command {
    case "analyze":
        guard arguments.positional.count >= 2 else { print(usage); exit(2) }
        let page = try ImageFile.load(arguments.positional[1])
        let analysis = try analyze(page)
        if verbose {
            for line in analysis.lines {
                print(String(format: "[%.2f] %@", line.confidence, line.text))
            }
        }
        let payload: [String: Any] = [
            "width": Int(analysis.imageSize.width),
            "height": Int(analysis.imageSize.height),
            "blocks": analysis.blocks.map { block in
                ["kind": block.kind.rawValue, "score": block.score,
                 "x": block.rect.minX, "y": block.rect.minY,
                 "w": block.rect.width, "h": block.rect.height]
            },
            "lines": analysis.lines.map { line in
                ["text": line.text, "confidence": line.confidence, "kind": line.kind.rawValue,
                 "x": line.rect.minX, "y": line.rect.minY,
                 "w": line.rect.width, "h": line.rect.height]
            },
        ]
        let data = try JSONSerialization.data(withJSONObject: payload,
                                              options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
        if let path = arguments.values["json"] {
            try data.write(to: URL(fileURLWithPath: path))
        } else {
            print(String(decoding: data, as: UTF8.self))
        }

    case "erase":
        guard arguments.positional.count >= 3 else { print(usage); exit(2) }
        let page = try ImageFile.load(arguments.positional[1])
        let analysis = try analyze(page)
        let output = try pipeline.erase(page, analysis: analysis)
        try ImageFile.write(output, to: arguments.positional[2])
        print("erased \(analysis.lines.count) lines → \(arguments.positional[2])")

    case "render":
        guard arguments.positional.count >= 3 else { print(usage); exit(2) }
        let page = try ImageFile.load(arguments.positional[1])
        let analysis = try analyze(page)
        var translations: [String]?
        if !arguments.flags.contains("no-translate") {
            let target = Locale.Language(identifier: arguments.values["target"] ?? "vi")
            let inferred: String? = switch configuration.sourceLanguage {
            case .japanese: "ja"
            case .korean: "ko"
            case .chinese: "zh"
            case .automatic: nil
            }
            let source = (arguments.values["source-language"] ?? inferred).map {
                Locale.Language(identifier: $0)
            }
            do {
                translations = try await AppleTranslator().translate(
                    analysis.lines.map(\.text), from: source, to: target)
            } catch {
                FileHandle.standardError.write(Data(
                    "warning: translation unavailable (\(error)); keeping source text\n".utf8))
                translations = nil
            }
        }
        let output = try pipeline.render(page, analysis: analysis, translations: translations)
        try ImageFile.write(output, to: arguments.positional[2])
        print("rendered \(analysis.lines.count) lines → \(arguments.positional[2])")

    default:
        print(usage)
        exit(2)
    }
} catch {
    fail("\(error)")
}
