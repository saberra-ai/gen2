import SwiftUI
import Gen2

struct Exchange: Identifiable {
    let id = UUID()
    let prompt: String
    var reply = ""
}

@MainActor final class Chat: ObservableObject {
    enum Phase: Equatable { case empty, loading, ready, replying, stopping }
    @Published var draft = ""
    @Published private(set) var phase: Phase = .empty
    @Published private(set) var modelName = ""
    @Published private(set) var history: [Exchange] = []
    @Published private(set) var error: String?
    @Published private(set) var summary: Summary?
    @Published private(set) var started = Date()
    @Published private(set) var firstText: TimeInterval?
    private let model = LocalModel()
    private var running: Task<Void, Never>?

    var busy: Bool { phase == .loading || phase == .replying || phase == .stopping }
    var canSend: Bool { phase == .ready && !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    func load(_ url: URL) async {
        guard !busy else { return }
        phase = .loading
        started = Date()
        modelName = url.lastPathComponent
        error = nil
        history = []
        summary = nil
        firstText = nil
        do {
            try await model.load(url)
            phase = .ready
        } catch {
            phase = .empty
            modelName = ""
            self.error = "Could not load this file. Choose a local chat GGUF that fits the 4 GiB budget."
        }
    }

    func reset() async {
        guard phase == .ready else { return }
        phase = .loading
        started = Date()
        do {
            try await model.reset()
            history = []
            draft = ""
            summary = nil
            firstText = nil
            error = nil
        } catch {
            self.error = "Could not start a conversation. Reopen the model."
        }
        phase = .ready
    }

    @discardableResult
    func send(limit: UInt32 = 256) -> Task<Void, Never>? {
        guard canSend else { return nil }
        let prompt = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        draft = ""
        history.append(Exchange(prompt: prompt))
        let index = history.count - 1
        phase = .replying
        summary = nil
        error = nil
        firstText = nil
        started = Date()
        let task = Task {
            defer {
                phase = .ready
                running = nil
            }
            do {
                summary = try await model.respond(prompt, limit: limit) { [self] text in
                    if firstText == nil { firstText = Date().timeIntervalSince(started) }
                    history[index].reply += text
                }
            } catch is CancellationError {
                history.removeLast()
                draft = prompt
            } catch {
                self.error = "The reply failed. Start a new chat and try a shorter prompt."
            }
        }
        running = task
        return task
    }

    func shutdown() async {
        stop()
        await running?.value
        await model.close()
    }

    func stop() {
        guard phase == .replying else { return }
        phase = .stopping
        running?.cancel()
    }
}
