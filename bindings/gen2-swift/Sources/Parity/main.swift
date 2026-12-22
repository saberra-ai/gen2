import Gen2

let model = try Session(model: CommandLine.arguments[1], budgetMB: 4096, context: 2048)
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
try chat.start(CommandLine.arguments[2], tokens: 8, greedy: true)
guard try chat.invocation() != 0 else { fatalError("missing invocation") }
while true {
    let event = try chat.next()
    print(event.json)
    if event.done { break }
}
print(try chat.report())
print(try chat.explainAnalyze())
