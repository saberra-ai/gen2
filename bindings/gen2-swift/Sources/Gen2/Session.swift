import CGen2
import Foundation

public struct Gen2Error: Error {
    public let code: Int32
}

public struct Event {
    public let done: Bool
    public let json: String
}

private func checked(_ result: gen2_result) throws -> UInt64 {
    guard result.code == GEN2_OK else { throw Gen2Error(code: result.code) }
    return result.value
}

private func input(_ string: String) throws -> String {
    guard !string.utf8.contains(0) else { throw Gen2Error(code: Int32(GEN2_INVALID)) }
    return string
}

public enum MediaMode: UInt32 { case answer, transcribe, speak }

public final class Session {
    private var handle: UInt64

    public convenience init(model: String, budgetMB: UInt64, context: UInt32, catalog: Bool = false, projector: String? = nil) throws {
        guard gen2_abi_version() == 1, gen2_v1_schema_version() == 1 else {
            throw Gen2Error(code: Int32(GEN2_INVALID))
        }
        if let projector {
            guard !catalog else { throw Gen2Error(code: Int32(GEN2_INVALID)) }
            try self.init(handle: checked(gen2_v1_open_projector(input(model), input(projector), budgetMB, context)))
            return
        }
        let open = catalog ? gen2_v1_open_catalog : gen2_v1_open
        try self.init(handle: checked(open(input(model), budgetMB, context)))
    }

    /// Returns an already connected session. As with local load, call off the UI thread.
    public convenience init(cloud: CloudEndpoint) throws {
        guard gen2_abi_version() == 1, gen2_v1_schema_version() == 1,
              gen2_v1_features() & UInt64(GEN2_FEATURE_CLOUD) != 0 else {
            throw Gen2Error(code: Int32(GEN2_INVALID))
        }
        let config = String(decoding: try JSONEncoder().encode(cloud), as: UTF8.self)
        try self.init(handle: checked(gen2_v1_connect(config)))
    }

    /// Consume next() until done before using tool calls.
    public func startCloud(_ request: CloudRequest, tokens: UInt32 = 128) throws {
        guard gen2_v1_features() & UInt64(GEN2_FEATURE_CLOUD) != 0 else {
            throw Gen2Error(code: Int32(GEN2_INVALID))
        }
        _ = try checked(gen2_v1_start_cloud(handle, request.json(), tokens))
    }

    private init(handle: UInt64) { self.handle = handle }
    deinit { close() }

    public func close() {
        if handle != 0 {
            _ = gen2_v1_close(handle)
            handle = 0
        }
    }

    private typealias Reader = (UInt64, UnsafeMutablePointer<CChar>?, Int) -> gen2_result

    private func read(_ fn: Reader, stream: Bool = false) throws -> Event {
        var bytes = [CChar](repeating: 0, count: 256)
        while true {
            let cap = bytes.count
            let r = fn(handle, &bytes, cap)
            switch Int(r.code) {
            case GEN2_SHORT:
                bytes = [CChar](repeating: 0, count: Int(r.value))
            case GEN2_PENDING where stream:
                let wait = gen2_v1_wait(handle, 250)
                if wait.code != GEN2_PENDING { _ = try checked(wait) }
            case GEN2_OK, GEN2_EVENT, GEN2_DONE:
                return Event(done: r.code == GEN2_DONE, json: String(cString: bytes))
            default:
                throw Gen2Error(code: r.code)
            }
        }
    }

    public func load() throws { _ = try checked(gen2_v1_load(handle)) }
    public func newSession() throws -> Session { try Session(handle: checked(gen2_v1_new_session(handle))) }
    public func explain() throws -> String { try read(gen2_v1_explain).json }
    public func loadReport() throws -> String { try read(gen2_v1_load_report).json }
    public func report() throws -> String { try read(gen2_v1_report).json }
    public func explainAnalyze() throws -> String { try read(gen2_v1_explain_analyze).json }
    public func prepareMessage(_ prompt: String) throws {
        _ = try checked(gen2_v1_prepare_message(handle, input(prompt)))
    }
    public func prepareOpening() throws { _ = try checked(gen2_v1_prepare_opening(handle)) }
    public func preparation() throws -> String { try read(gen2_v1_preparation).json }
    public func withdraw() throws { _ = try checked(gen2_v1_withdraw(handle)) }

    @discardableResult
    public func start(_ prompt: String, tokens: UInt32, greedy: Bool = false, lookupUS: UInt32 = 0) throws -> Bool {
        let text = try input(prompt)
        if greedy {
            return try checked(gen2_v1_start_greedy(handle, text, tokens, lookupUS)) != 0
        }
        return try checked(gen2_v1_start(handle, text, tokens)) != 0
    }

    public func update(memory: UInt32 = 0, thermal: UInt32 = 0, powerSaving: Bool = false,
                       foreground: Bool = true, paused: Bool = false) throws {
        let signals = gen2_host_signals(memory: memory, thermal: thermal, power_saving: powerSaving ? 1 : 0,
                                        foreground: foreground ? 1 : 0, paused: paused ? 1 : 0)
        _ = try checked(gen2_v1_signals(handle, signals))
    }

    public func startMedia(tokens: UInt32, mode: MediaMode = .answer, prompt: String? = nil,
                           image: String? = nil, pcm: [Float] = []) throws {
        let text = try prompt.map(input)
        let path = try image.map(input)
        try pcm.withUnsafeBufferPointer { samples in
            _ = try checked(gen2_v1_start_media(handle, text, path, samples.isEmpty ? nil : samples.baseAddress,
                                               samples.count, mode.rawValue, tokens))
        }
    }

    public func invocation() throws -> UInt64 { try checked(gen2_v1_invocation(handle)) }
    public func cancel(_ token: UInt64) throws { _ = try checked(gen2_v1_cancel_invocation(handle, token)) }
    public func next() throws -> Event { try read(gen2_v1_poll, stream: true) }
}
