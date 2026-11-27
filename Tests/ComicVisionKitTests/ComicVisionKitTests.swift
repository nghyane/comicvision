import CoreGraphics
import XCTest

@testable import ComicVisionKit

final class ReadingOrderTests: XCTestCase {
    private let rects = [
        CGRect(x: 600, y: 50, width: 150, height: 300),  // top-right
        CGRect(x: 100, y: 60, width: 150, height: 280),  // top-left
        CGRect(x: 700, y: 700, width: 150, height: 300),  // middle-right
        CGRect(x: 200, y: 650, width: 200, height: 350),  // middle-left
        CGRect(x: 800, y: 1300, width: 120, height: 200),  // bottom-right
        CGRect(x: 150, y: 1250, width: 300, height: 400),  // bottom-left
    ]

    func testRightToLeftReadsEachRowRightToLeft() {
        XCTAssertEqual(ReadingOrder.sorted(rects, direction: .rightToLeft), [0, 1, 2, 3, 4, 5])
    }

    func testLeftToRightReadsEachRowLeftToRight() {
        XCTAssertEqual(ReadingOrder.sorted(rects, direction: .leftToRight), [1, 0, 3, 2, 5, 4])
    }

    func testTopToBottomOrdersByVerticalPosition() {
        XCTAssertEqual(ReadingOrder.sorted(rects, direction: .topToBottom), [1, 0, 3, 2, 5, 4])
    }

    func testTallBoxInOneRowDoesNotCaptureTheNextRows() {
        let wide = CGRect(x: 900, y: 0, width: 200, height: 1800)  // sidebar spanning three rows
        let withSidebar = rects + [wide]
        let order = ReadingOrder.sorted(withSidebar, direction: .rightToLeft)
        XCTAssertEqual(Array(order.prefix(1)), [6], "the sidebar starts in the first band")
        XCTAssertTrue(order.contains(1))
    }
}

final class WebtoonSplitterTests: XCTestCase {    private func page(width: Int = 400, height: Int = 1500,
                      bands: [(Int, Int)] = [(100, 300), (700, 900), (1200, 1300)]) -> PixelBuffer {
        var buffer = PixelBuffer(width: width, height: height)
        for index in stride(from: 0, to: buffer.rgba.count, by: 4) {
            buffer.rgba[index] = 255
            buffer.rgba[index + 1] = 255
            buffer.rgba[index + 2] = 255
            buffer.rgba[index + 3] = 255
        }
        for (top, bottom) in bands {
            for y in top..<min(bottom, height) {
                for x in 100..<min(300, width) {
                    let offset = (y * width + x) * 4
                    buffer.rgba[offset] = 0
                    buffer.rgba[offset + 1] = 0
                    buffer.rgba[offset + 2] = 0
                }
            }
        }
        return buffer
    }

    func testCutsAtGuttersAndKeepsEachBand() {
        let strips = WebtoonSplitter.strips(of: page(), configuration: .init())
        XCTAssertEqual(strips.count, 3)
        let bands = [(100, 300), (700, 900), (1200, 1300)]
        for (strip, band) in zip(strips, bands) {
            XCTAssertGreaterThanOrEqual(band.0, Int(strip.minY))
            XCTAssertLessThanOrEqual(band.1, Int(strip.maxY))
        }
    }

    func testBlankPageStaysWhole() {
        let strips = WebtoonSplitter.strips(of: page(bands: []), configuration: .init())
        XCTAssertEqual(strips, [CGRect(x: 0, y: 0, width: 400, height: 1500)])
    }

    func testPageWithoutGutterStaysWhole() {
        let strips = WebtoonSplitter.strips(of: page(bands: [(0, 1500)]), configuration: .init())
        XCTAssertEqual(strips, [CGRect(x: 0, y: 0, width: 400, height: 1500)])
    }
}

final class MaskBlitTests: XCTestCase {
    func testBlitPlacesSubmaskAtOffset() {
        var page = Mask(width: 10, height: 8)
        let strip = Mask(width: 3, height: 2, values: [1, 2, 3, 4, 5, 6])
        page.blit(strip, at: CGPoint(x: 4, y: 5))
        XCTAssertEqual(page.value(x: 4, y: 5), 1)
        XCTAssertEqual(page.value(x: 6, y: 5), 3)
        XCTAssertEqual(page.value(x: 4, y: 6), 4)
        XCTAssertEqual(page.value(x: 6, y: 6), 6)
        XCTAssertEqual(page.value(x: 3, y: 5), 0)
        XCTAssertEqual(page.value(x: 4, y: 4), 0)
    }

    func testBlitClipsAtPageEdges() {
        var page = Mask(width: 4, height: 4)
        let strip = Mask(width: 3, height: 3, values: [1, 1, 1, 1, 1, 1, 1, 1, 1])
        page.blit(strip, at: CGPoint(x: 3, y: 3))
        XCTAssertEqual(page.value(x: 3, y: 3), 1)
        XCTAssertEqual(page.value(x: 0, y: 0), 0)
        XCTAssertEqual(page.values.reduce(0, +), 1)
    }
}

final class PipelineIntegrationTests: XCTestCase {
    func testSyntheticPageIsRecognised() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let models = root.appendingPathComponent("models")
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: models.appendingPathComponent("m1.mlmodelc").path),
            "bundled models are missing")
        let page = try ImageFile.load(root.appendingPathComponent("Fixtures/sample-page.png").path)
        let pipeline = try ComicVisionPipeline(store: ModelStore(root: models))
        let analysis = try pipeline.analyze(page)
        XCTAssertGreaterThanOrEqual(analysis.lines.count, 3)
        XCTAssertTrue(analysis.lines.contains { $0.text.contains("マンガの翻訳") })
        let rendered = try pipeline.render(page, analysis: analysis, mode: .standard)
        XCTAssertEqual(rendered.width, page.width)
    }
}
