// swift-tools-version: 6.0
import Foundation
import PackageDescription

// Rust staticlib built by test-device.sh before `xtool dev build`:
//   cargo build --release --offline -p nano-ios --target aarch64-apple-ios
let repoRoot = URL(fileURLWithPath: #filePath)
    .deletingLastPathComponent() // ios/
    .deletingLastPathComponent() // repo root
    .path
let rustLibDir = "\(repoRoot)/target/aarch64-apple-ios/release"

let package = Package(
    name: "NanoAI",
    platforms: [
        .iOS(.v17),
    ],
    products: [
        // An xtool project should contain exactly one library product,
        // representing the main app.
        .library(
            name: "NanoAI",
            targets: ["NanoAI"]
        ),
    ],
    targets: [
        .target(
            name: "CNanoAI",
            publicHeadersPath: "include"
        ),
        .target(
            name: "NanoAI",
            dependencies: ["CNanoAI"],
            linkerSettings: [
                .unsafeFlags([
                    "-L\(rustLibDir)", "-lnano_ios",
                    "-framework", "Metal", "-framework", "IOSurface",
                    "-framework", "CoreFoundation", "-liconv", "-lobjc",
                ]),
            ]
        ),
    ]
)
