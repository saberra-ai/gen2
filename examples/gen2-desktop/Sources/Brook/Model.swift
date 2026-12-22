import Foundation
import Gen2

struct Summary {
    let finish: String
    let tokens: Int
    let seconds: Double
}

enum ChatFailure: Error { case noModel, missingEvent }

actor LocalModel {
    private var chat: Session?

    func load(_ url: URL) throws {
        chat = nil
        let model = try Session(model: url.path, budgetMB: 4096, context: 2048)
        try model.load()
        chat = model
    }

    func close() {
        chat?.close()
        chat = nil
    }

    func reset() throws {
        guard let chat else { throw ChatFailure.noModel }
        self.chat = try chat.newSession()
    }

    func respond(_ prompt: String, limit: UInt32, append: @MainActor (String) -> Void) async throws -> Summary {
        struct Chunk: Decodable {
            let text: String?
            let finish: String?
        }
        struct Report: Decodable {
            let completion_tokens: Int
        }
        guard let chat else { throw ChatFailure.noModel }
        let start = ProcessInfo.processInfo.systemUptime
        try Task.checkCancellation()
        try chat.start(prompt, tokens: limit, greedy: true)
        let token = try chat.invocation()
        return try await withTaskCancellationHandler {
            let decoder = JSONDecoder()
            while true {
                let event = try chat.next()
                let chunk = try decoder.decode(Chunk.self, from: Data(event.json.utf8))
                if event.done {
                    guard let finish = chunk.finish else { throw ChatFailure.missingEvent }
                    let report = try decoder.decode(Report.self, from: Data(chat.report().utf8))
                    return Summary(finish: finish, tokens: report.completion_tokens,
                                   seconds: ProcessInfo.processInfo.systemUptime - start)
                }
                guard let text = chunk.text else { throw ChatFailure.missingEvent }
                await append(text)
            }
        } onCancel: {
            // The invocation may have finished by the time the stop request arrives.
            try? chat.cancel(token)
        }
    }
}
