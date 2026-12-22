// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "Brook",
    platforms: [.macOS(.v14)],
    dependencies: [.package(path: "../../bindings/gen2-swift")],
    targets: [
        .executableTarget(name: "Brook", dependencies: [.product(name: "Gen2", package: "gen2-swift")])
    ]
)
