import SwiftUI
import UIKit

@main
struct Gen2Text: App {
    @Environment(\.scenePhase) private var phase
    @State private var engine = Engine(model: URL.documentsDirectory.appendingPathComponent("model.gguf"))
    @State private var prompt = "What is a solar eclipse?"
    @State private var answer = ""
    @State private var details = ""
    @State private var work: Task<Void, Never>?

    private func refresh(warning: Bool = false) {
        let active = phase == .active
        if warning || !active { work?.cancel() }
        Task {
            do { try await engine.update(foreground: active, warning: warning) }
            catch { details = error.localizedDescription }
        }
    }

    private func send() {
        answer = ""
        let input = prompt
        work = Task { @MainActor in
            defer { work = nil }
            do {
                details = try await engine.reply(input) { text, plan in
                    answer += text
                    if let plan { details = plan }
                }
            } catch is CancellationError {
                details = "Interrupted. The next turn starts a new session."
            } catch {
                details = error.localizedDescription
            }
        }
    }

    var body: some Scene {
        WindowGroup {
            NavigationStack {
                Form {
                    Section("Local prompt") {
                        TextField("Message", text: $prompt, axis: .vertical)
                        if work == nil {
                            Button("Send", action: send).disabled(prompt.isEmpty || phase != .active)
                        } else {
                            Button("Cancel") { work?.cancel() }
                        }
                    }
                    Section("Reply") { Text(answer).textSelection(.enabled) }
                    DisclosureGroup("Runtime details") {
                        Text(details).font(.caption.monospaced()).textSelection(.enabled)
                    }
                }.navigationTitle("Gen2 Text")
            }
            .onChange(of: phase) { _ in refresh() }
            .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in refresh(warning: true) }
            .onReceive(NotificationCenter.default.publisher(for: ProcessInfo.thermalStateDidChangeNotification)) { _ in refresh() }
            .onReceive(NotificationCenter.default.publisher(for: .NSProcessInfoPowerStateDidChange)) { _ in refresh() }
            .task {
                #if targetEnvironment(simulator)
                if CommandLine.arguments.contains("--gen2-smoke") {
                    let result = URL.documentsDirectory.appendingPathComponent("result")
                    do {
                        try await smoke(Engine(model: URL.documentsDirectory.appendingPathComponent("model.gguf")))
                        details = "passed"
                    } catch { details = "failed: \(error.localizedDescription)" }
                    try? details.write(to: result, atomically: true, encoding: .utf8)
                    return
                }
                #endif
                while !Task.isCancelled {
                    refresh()
                    do { try await Task.sleep(for: .seconds(15)) } catch { break }
                }
            }
        }
    }
}
