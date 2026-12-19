import Foundation

#if os(macOS) || targetEnvironment(simulator)
@MainActor
func smoke(_ model: URL) async throws {
    let catalog: [String: Any] = [
        "models": [
            ["id": "approved", "path": model.path, "quality": 88],
            ["id": "unavailable", "path": model.path + ".absent", "quality": 95]
        ],
        "min_quality": 80
    ]
    let json = try JSONSerialization.data(withJSONObject: catalog)
    let engine = Engine(catalogJSON: String(decoding: json, as: UTF8.self))
    do {
        _ = try await engine.reply("prefix\0suffix") { _, _ in }
        throw HostError("truncated a prompt")
    } catch let error as HostError {
        guard error.message == "Embedded NUL" else { throw error }
    }
    let invalid = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".gguf")
    try Data("invalid".utf8).write(to: invalid)
    defer { try? FileManager.default.removeItem(at: invalid) }
    do {
        _ = try await Engine(model: invalid).reply("test") { _, _ in }
        throw HostError("accepted corrupt weights")
    } catch let error as HostError {
        guard error.message.contains("\"failure_code\":\""),
              !error.message.contains(invalid.lastPathComponent) else { throw error }
    }
    var reply = ""
    var explained = false
    let report = try await engine.reply("Say hello") { text, plan in
        reply += text
        if let plan { explained = plan.contains("\"selected\":\"approved\"") && !plan.contains(model.path) }
    }
    guard explained && !reply.isEmpty && report.contains("outcome") else {
        throw HostError("Missing plan, reply or report")
    }
    guard let load = try await engine.loadReport(), load.contains("\"failure_code\":null"),
          load.contains("\"commits\":[{") else { throw HostError("Invalid load report") }
    guard let analysis = try await engine.analysis(), analysis.contains(report),
          analysis.contains("\"commits\":[{"), !analysis.contains("Say hello") else {
        throw HostError("Invalid execution analysis")
    }
    try await engine.update(foreground: false, warning: false)
    do {
        _ = try await engine.reply("unavailable") { _, _ in }
        throw HostError("accepted while suspended")
    } catch let error as HostError {
        guard error.message.contains("recovery") else { throw error }
    }
    try await engine.update(foreground: true, warning: false)
    do {
        try await Task {
            _ = try await engine.reply("Count from 1 to 100") { text, _ in
                if !text.isEmpty { withUnsafeCurrentTask { $0?.cancel() } }
            }
        }.value
        throw HostError("missed cancellation")
    } catch is CancellationError {}
    try await engine.update(foreground: true, warning: true)
    do {
        _ = try await engine.reply("under pressure") { _, _ in }
        throw HostError("accepted during recovery")
    } catch let error as HostError {
        guard error.message == "Waiting for device recovery" else { throw error }
    }
}
#endif

#if os(macOS)
@main
struct DesktopSmoke {
    static func main() async throws {
        try await smoke(URL(fileURLWithPath: CommandLine.arguments[1]))
        print("Swift host passed")
    }
}
#endif
