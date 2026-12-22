import Foundation
import Gen2

func drain(_ chat: Session) throws {
    guard try chat.invocation() != 0 else { fatalError("missing invocation") }
    while true {
        let event = try chat.next()
        print(event.json)
        if event.done { break }
    }
    print(try chat.report())
    print(try chat.explainAnalyze())
}

let args = CommandLine.arguments
let media = args.count == 5
let model = try Session(model: args[1], budgetMB: media ? 6144 : 4096, context: 2048,
                        projector: media ? args[3] : nil)
try model.update(memory: 1, thermal: 1)
do {
    _ = try model.newSession()
    fatalError("expected idle")
} catch let error as Gen2Error where error.code == 5 {}
print(try model.explain())
try model.load()
print(try model.loadReport())
let chat = try model.newSession()
model.close()
defer { chat.close() }
if media && args[2] == "--audio" {
    let bytes = try Data(contentsOf: URL(fileURLWithPath: args[4]))
    precondition(bytes.count % 4 == 0)
    let pcm = bytes.withUnsafeBytes { buffer in
        stride(from: 0, to: buffer.count, by: 4).map {
            Float(bitPattern: UInt32(littleEndian: buffer.loadUnaligned(fromByteOffset: $0, as: UInt32.self)))
        }
    }
    try chat.startMedia(tokens: 32, mode: .transcribe, pcm: pcm)
    try drain(chat)
    let speech = try chat.newSession()
    defer { speech.close() }
    try speech.startMedia(tokens: 128, mode: .speak, prompt: "Good morning.")
    try drain(speech)
} else if media {
    try chat.startMedia(tokens: 8, prompt: args[2], image: args[4])
    try drain(chat)
} else {
    try chat.prepareOpening()
    try chat.withdraw()
    try chat.start(args[2], tokens: 8, greedy: true)
    try drain(chat)
}
