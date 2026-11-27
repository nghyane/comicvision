// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "ComicVision",
    platforms: [.macOS(.v15), .iOS(.v18)],
    products: [
        .library(name: "ComicVisionKit", targets: ["ComicVisionKit"]),
        .executable(name: "comicvision", targets: ["comicvision"]),
    ],
    targets: [
        .target(name: "ComicVisionKit"),
        .executableTarget(name: "comicvision", dependencies: ["ComicVisionKit"]),
        .testTarget(name: "ComicVisionKitTests", dependencies: ["ComicVisionKit"]),
    ]
)
