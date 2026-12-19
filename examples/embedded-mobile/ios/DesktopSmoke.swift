import Foundation

#if os(macOS) || targetEnvironment(simulator)
@MainActor
func smoke(_ engine: Engine) async throws {
    do {
        _ = try await engine.reply("prefix\0suffix") { _, _ in }
        throw HostError("truncated a prompt")
    } catch let error as HostError {
        guard error.message == "Embedded NUL" else { throw error }
    }
    var reply = ""
    var explained = false
    let report = try await engine.reply("Say hello") { text, plan in
        reply += text
        if let plan { explained = plan.contains("candidates") }
    }
    guard explained && !reply.isEmpty && report.contains("outcome") else {
        throw HostError("Missing plan, reply or report")
    }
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
        try await smoke(Engine(model: URL(fileURLWithPath: CommandLine.arguments[1])))
        print("Swift host passed")
    }
}
#endif
