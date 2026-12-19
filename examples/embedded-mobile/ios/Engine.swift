import Foundation

struct HostError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

actor Engine {
    private enum Source {
        case file(URL)
        case catalog(String)
    }

    private let source: Source
    init(model: URL) { source = .file(model) }
    init(catalogJSON: String) { source = .catalog(catalogJSON) }

    deinit {
        if handle != 0 { _ = gen2_v1_close(handle) }
    }

    private var handle: UInt64 = 0
    private var available = true
    private var pressureUntil = Date.distantPast

    private func check(_ result: gen2_result) throws {
        guard result.code != GEN2_OK else { return }
        var bytes = [CChar](repeating: 0, count: 2048)
        if result.code < 0 && gen2_v1_error(&bytes, bytes.count).code == GEN2_OK {
            throw HostError(String(cString: bytes))
        }
        throw HostError("Runtime status \(result.code)")
    }

    private func read(_ operation: (UInt64, UnsafeMutablePointer<CChar>?, Int) -> gen2_result)
        throws -> (Int32, String)
    {
        let query = operation(handle, nil, 0)
        if query.code == GEN2_PENDING { return (query.code, "") }
        guard query.code == GEN2_SHORT, query.value > 0, query.value <= 4_194_304 else {
            try check(query)
            throw HostError("Invalid event size")
        }
        var bytes = [CChar](repeating: 0, count: Int(query.value))
        let result = operation(handle, &bytes, bytes.count)
        if result.code != GEN2_EVENT && result.code != GEN2_DONE { try check(result) }
        return (result.code, String(cString: bytes))
    }

    private func observe() throws {
        guard handle != 0 else { return }
        let device = ProcessInfo.processInfo
        let sample = gen2_host_signals(
            memory: UInt32(Date() < pressureUntil ? GEN2_MEMORY_SEVERE : GEN2_MEMORY_UNKNOWN),
            thermal: UInt32(device.thermalState.rawValue + 1),
            power_saving: device.isLowPowerModeEnabled ? 1 : 0,
            foreground: available ? 1 : 0, paused: available ? 0 : 1)
        try check(gen2_v1_signals(handle, sample))
    }

    func update(foreground: Bool, warning: Bool) throws {
        available = foreground
        if warning { pressureUntil = Date().addingTimeInterval(10) }
        defer {
            if warning || !foreground { close() }
        }
        try observe()
    }

    private func close() {
        if handle != 0 {
            _ = gen2_v1_cancel(handle)
            _ = gen2_v1_close(handle)
            handle = 0
        }
    }

    func loadReport() throws -> String? {
        guard handle != 0 else { return nil }
        return try read(gen2_v1_load_report).1
    }

    func analysis() throws -> String? {
        guard handle != 0 else { return nil }
        let (status, json) = try read(gen2_v1_explain_analyze)
        return status == GEN2_PENDING ? nil : json
    }

    func reply(_ prompt: String, emit: @MainActor @Sendable (String, String?) -> Void) async throws -> String {
        guard !prompt.utf8.contains(0) else { throw HostError("Embedded NUL") }
        guard available, Date() >= pressureUntil else { throw HostError("Waiting for device recovery") }
        try Task.checkCancellation()
        do {
            if handle == 0 {
                guard gen2_abi_version() == 1 else { throw HostError("Unsupported Gen2 ABI") }
                let opened: gen2_result
                switch source {
                case .file(let model):
                    guard FileManager.default.fileExists(atPath: model.path) else {
                        throw HostError("Copy an approved model.gguf into Gen2 Text in Files.")
                    }
                    opened = gen2_v1_open(model.path, 2048, 2048)
                case .catalog(let json):
                    guard !json.utf8.contains(0) else { throw HostError("Embedded NUL") }
                    opened = gen2_v1_open_catalog(json, 2048, 2048)
                }
                try check(opened)
                handle = opened.value
                try observe()
                let plan = try read(gen2_v1_explain).1
                await emit("", plan)
                try Task.checkCancellation()
                let loaded = gen2_v1_load(handle)
                if loaded.code == GEN2_ERROR, let report = try? loadReport() {
                    throw HostError(report)
                }
                try check(loaded)
            }
            try Task.checkCancellation()
            try check(gen2_v1_start(handle, prompt, 128))
            while true {
                try Task.checkCancellation()
                let (status, payload) = try read(gen2_v1_poll)
                if status == GEN2_PENDING {
                    try await Task.sleep(for: .milliseconds(12))
                } else if status == GEN2_DONE {
                    return try read(gen2_v1_report).1
                } else {
                    let delta = try JSONDecoder().decode([String: String].self, from: Data(payload.utf8))
                    await emit(delta["text"] ?? "", nil)
                }
            }
        } catch {
            close()
            throw error
        }
    }
}
