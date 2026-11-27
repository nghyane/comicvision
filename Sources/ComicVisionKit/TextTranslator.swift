import Foundation

/// Batch translation hook. `ComicVisionKit` ships a passthrough implementation and an
/// Apple Translation bridge; bring your own for server-side LLMs.
public protocol TextTranslator: Sendable {
    func translate(_ texts: [String], from source: Locale.Language?, to target: Locale.Language) async throws -> [String]
}

public struct PassthroughTranslator: TextTranslator {
    public init() {}

    public func translate(_ texts: [String], from source: Locale.Language?, to target: Locale.Language) async throws -> [String] {
        texts
    }
}

#if canImport(Translation)
import Translation

/// Wraps a `TranslationSession` vended by SwiftUI's `.translationTask`, which is the
/// only way to obtain a session on iOS 18 / macOS 15.
@available(macOS 15.0, iOS 18.0, *)
public struct SessionTranslator: TextTranslator {
    private final class Box: @unchecked Sendable {
        let session: TranslationSession
        init(_ session: TranslationSession) { self.session = session }
    }

    private let box: Box

    public init(session: TranslationSession) {
        self.box = Box(session)
    }

    public func translate(
        _ texts: [String], from source: Locale.Language?, to target: Locale.Language
    ) async throws -> [String] {
        let requests = texts.enumerated().map { index, text in
            TranslationSession.Request(sourceText: text, clientIdentifier: String(index))
        }
        let responses = try await box.session.translations(from: requests)
        var output = texts
        for (position, response) in responses.enumerated() {
            let index = response.clientIdentifier.flatMap(Int.init) ?? position
            guard index >= 0, index < output.count else { continue }
            output[index] = response.targetText
        }
        return output
    }
}

/// On-device Apple Translation. The pair must be installed, otherwise `prepareTranslation()`
/// prompts or throws depending on the host app.
@available(macOS 15.0, iOS 18.0, *)
public struct AppleTranslator: TextTranslator {
    public init() {}

    public func translate(
        _ texts: [String], from source: Locale.Language?, to target: Locale.Language
    ) async throws -> [String] {
        // A headless session can only be built from an installed pair, and that
        // initializer needs iOS 26 / macOS 26. On older systems take a session from
        // SwiftUI's `.translationTask` and pass it to `SessionTranslator` instead.
        guard let source else {
            throw ComicVisionError.invalidArgument("AppleTranslator needs an explicit source language")
        }
        let session: TranslationSession
        if #available(macOS 26.0, iOS 26.0, *) {
            session = TranslationSession(installedSource: source, target: target)
        } else {
            throw ComicVisionError.invalidArgument(
                "headless Apple Translation needs iOS 26 / macOS 26; use SessionTranslator with a SwiftUI translationTask session")
        }
        try await session.prepareTranslation()
        let requests = texts.enumerated().map { index, text in
            TranslationSession.Request(sourceText: text, clientIdentifier: String(index))
        }
        let responses = try await session.translations(from: requests)
        var output = texts
        for (position, response) in responses.enumerated() {
            let index = response.clientIdentifier.flatMap(Int.init) ?? position
            guard index >= 0, index < output.count else { continue }
            output[index] = response.targetText
        }
        return output
    }
}
#endif
