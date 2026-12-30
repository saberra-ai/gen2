import Foundation

func drain(_ chat: Session) throws -> [[String: Any]] {
    var records: [[String: Any]] = []
    while true {
        let event = try chat.next()
        records.append(try JSONSerialization.jsonObject(with: Data(event.json.utf8)) as! [String: Any])
        if event.done { return records }
    }
}

let endpoint = CloudEndpoint(provider: .responses, baseURL: URL(string: CommandLine.arguments[1])!,
                             model: "test", apiKey: "fixture")
let chat = try Session(cloud: endpoint)
defer { chat.close() }
var request = CloudRequest(prompt: "look up")
request.tools = [.init(name: "lookup", description: "Look up", inputSchema: #"{"type":"object"}"#)]
try chat.startCloud(request)
let events = try drain(chat)
precondition(events.last?["finish"] as? String == "tool_call")
let call = events.compactMap { $0["tool_call"] as? [String: Any] }.first!
var reply = CloudRequest()
reply.results = [.init(id: call["id"] as! String, result: "blue")]
reply.pricing = (1, 2)
try chat.startCloud(reply)
let response = try drain(chat)
precondition(response.first?["text"] as? String == "blue")
precondition(response.last?["estimated_cost_usd"] as? Double == 0.000016)
