import SwiftUI

@MainActor func smokeTest(_ chat: Chat) async {
    func fail(_ code: Int32) async -> Never {
        await chat.shutdown()
        exit(code)
    }
    guard let path = ProcessInfo.processInfo.environment["PIO_TEST_MODEL"] else { await fail(2) }
    await chat.load(URL(fileURLWithPath: path + ".missing"))
    guard chat.phase == .empty, chat.error != nil else { await fail(3) }
    await chat.load(URL(fileURLWithPath: path))
    guard chat.phase == .ready, chat.error == nil else { await fail(4) }
    chat.draft = "Count from 1 to 1000. /no_think"
    guard let generation = chat.send(limit: 512) else { await fail(5) }
    while chat.phase == .replying && chat.firstText == nil {
        try? await Task.sleep(for: .milliseconds(1))
    }
    chat.stop()
    await generation.value
    guard let cancelled = chat.summary, cancelled.finish == "cancelled", cancelled.tokens > 0, cancelled.tokens < 512,
          chat.phase == .ready else { await fail(6) }
    print("stop=\(cancelled.finish) tokens=\(cancelled.tokens)")
    await chat.reset()
    guard chat.history.isEmpty, chat.summary == nil else { await fail(7) }
    chat.draft = "Say hi 🌍"
    guard let answer = chat.send(limit: 8) else { await fail(8) }
    await answer.value
    guard let report = chat.summary, report.tokens > 0, report.seconds > 0,
          let turn = chat.history.first, !turn.reply.isEmpty, chat.firstText != nil else { await fail(9) }
    print("reply=\(turn.reply) tokens=\(report.tokens) finish=\(report.finish)")
    try? await Task.sleep(for: .milliseconds(250))
    if let file = ProcessInfo.processInfo.environment["BROOK_CAPTURE"],
       let view = NSApp.windows.first(where: { $0.title == "Brook" })?.contentView,
       let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) {
        view.cacheDisplay(in: view.bounds, to: bitmap)
        try? bitmap.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: file))
    }
    NSApplication.shared.terminate(nil)
}
