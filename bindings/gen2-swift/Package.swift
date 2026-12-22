// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "Gen2",
    products: [.library(name: "Gen2", targets: ["Gen2"])],
    targets: [
        .systemLibrary(name: "CGen2"),
        .target(name: "Gen2", dependencies: ["CGen2"]),
        .executableTarget(name: "Parity", dependencies: ["Gen2"])
    ]
)
