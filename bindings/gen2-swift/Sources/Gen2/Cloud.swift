import Foundation

/// A hosted endpoint. Only pass credentials from a trusted configuration.
public struct CloudEndpoint: Encodable, Sendable {
    public enum Provider: String, Encodable, Sendable {
        case openai, responses, anthropic, gemini
    }
    public enum Effort: String, Encodable, Sendable {
        case low, medium, high
    }

    public struct Options: Encodable, Sendable {
        public var nativeSchema = false
        public var includeUsage = false
        public var completionTokens = false
        public var effort: Effort?
        public var retries: UInt8 = 0
        public var timeoutMS: UInt32 = 300_000

        public init() {}

        enum CodingKeys: String, CodingKey {
            case nativeSchema = "native_schema"
            case includeUsage = "include_usage"
            case completionTokens = "completion_tokens"
            case effort, retries
            case timeoutMS = "timeout_ms"
        }
    }

    let provider: Provider
    let baseURL: URL
    let model: String
    private let apiKey: String
    public var options: Options

    public init(provider: Provider, baseURL: URL, model: String, apiKey: String = "",
                options: Options = .init()) {
        self.provider = provider
        self.baseURL = baseURL
        self.model = model
        self.apiKey = apiKey
        self.options = options
    }

    enum CodingKeys: String, CodingKey {
        case provider, model, options
        case baseURL = "base_url"
        case apiKey = "api_key"
    }
}

/// Submit a prompt, a batch of tool results, or both. The schema strings are JSON objects.
public struct CloudRequest: Sendable {
    public struct Tool: Sendable {
        public let name: String
        public let description: String
        public let inputSchema: String

        public init(name: String, description: String, inputSchema: String) {
            self.name = name
            self.description = description
            self.inputSchema = inputSchema
        }
    }

    public struct Result: Sendable {
        public let id: String
        public let result: String

        public init(id: String, result: String) {
            self.id = id
            self.result = result
        }
    }

    /// Explicit consent for a standalone prompt on a local session.
    public var allowPromptOnCapacity: CloudEndpoint?
    public var prompt: String?
    public var system: String?
    public var tools: [Tool] = []
    public var toolChoice: String?
    public var results: [Result] = []
    public var schema: String?
    public var pricing: (input: Double, output: Double)?

    public init(prompt: String? = nil) { self.prompt = prompt }

    func json() throws -> String {
        var body: [String: Any] = [:]
        if let endpoint = allowPromptOnCapacity {
            body["allow_prompt_on_capacity"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(endpoint))
        }
        body["prompt"] = prompt
        body["system"] = system
        body["tool_choice"] = toolChoice
        body["results"] = results.map { ["id": $0.id, "result": $0.result] }
        body["tools"] = try tools.map { tool -> [String: Any] in
            let schema = try JSONSerialization.jsonObject(with: Data(tool.inputSchema.utf8))
            return ["name": tool.name, "description": tool.description, "input_schema": schema]
        }
        if let schema {
            body["schema"] = try JSONSerialization.jsonObject(with: Data(schema.utf8))
        }
        if let pricing { body["pricing"] = ["input": pricing.input, "output": pricing.output] }
        return String(decoding: try JSONSerialization.data(withJSONObject: body), as: UTF8.self)
    }
}
