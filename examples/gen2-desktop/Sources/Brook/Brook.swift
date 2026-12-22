import SwiftUI
import UniformTypeIdentifiers

private let accent = Color(red: 0.07, green: 0.54, blue: 0.48)

@MainActor final class AppDelegate: NSObject, NSApplicationDelegate {
    let chat = Chat()
    private var closing = false
    private var closed = false

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if closed { return .terminateNow }
        if !closing {
            closing = true
            Task {
                await chat.shutdown()
                closed = true
                sender.terminate(nil)
            }
        }
        return .terminateCancel
    }
}

@main
struct Brook: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    var body: some Scene {
        Window("Brook", id: "chat") {
            Conversation(chat: delegate.chat)
                .frame(minWidth: 600, minHeight: 550)
                .tint(accent)
        }
        .defaultSize(width: 780, height: 690)
        .windowStyle(.hiddenTitleBar)
    }
}

struct Conversation: View {
    @ObservedObject var chat: Chat
    @State private var choosing = false
    @FocusState private var typing: Bool

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 14) {
                Label("Brook", systemImage: "water.waves")
                    .font(.headline)
                    .foregroundStyle(accent)
                Spacer()
                Button { choosing = true } label: {
                    Label(chat.modelName.isEmpty ? "Choose model" : chat.modelName,
                          systemImage: "folder")
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .frame(maxWidth: 280)
                        .fixedSize(horizontal: true, vertical: false)
                }
                .disabled(chat.busy)
                .keyboardShortcut("o")
                Button { Task { await chat.reset() } } label: {
                    Label("New chat", systemImage: "square.and.pencil")
                }
                .disabled(chat.phase != .ready || chat.history.isEmpty)
                .keyboardShortcut("n")
            }
            .buttonStyle(.borderless)
            .padding(.leading, 86)
            .padding(.trailing, 22)
            .frame(height: 48)
            Divider()
            if chat.history.isEmpty {
                welcome.frame(maxHeight: .infinity)
            } else {
                conversation
            }
            if let error = chat.error {
                Label(error, systemImage: "exclamationmark.triangle")
                    .foregroundStyle(.orange)
                    .padding([.horizontal, .bottom], 16)
            }
            composer
            HStack {
                Label("On this Mac", systemImage: "lock.fill")
                Spacer()
                timing
            }
            .font(.caption)
            .foregroundStyle(.secondary)
            .padding(.top, 10)
            .padding(.bottom, 15)
            .padding(.horizontal, 30)
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .fileImporter(isPresented: $choosing,
                      allowedContentTypes: [UTType(filenameExtension: "gguf") ?? .data]) { result in
            if case let .success(url) = result {
                Task { await chat.load(url) }
            }
        }
        .onChange(of: chat.phase) { _, phase in
            if phase == .ready { typing = true }
        }
        .task {
            if CommandLine.arguments.dropFirst().first == "--smoke" {
                await smokeTest(chat)
            }
        }
    }

    private var welcome: some View {
        VStack(spacing: 17) {
            Image(systemName: "water.waves")
                .font(.system(size: 43, weight: .medium))
                .foregroundStyle(accent)
                .frame(width: 88, height: 88)
                .background(accent.opacity(0.10), in: Circle())
            switch chat.phase {
            case .loading:
                ProgressView("Loading your model…")
            case .empty:
                Text("Chat offline").font(.largeTitle.bold())
                Text("Choose a GGUF chat model on this Mac.\nYour conversation stays in memory until you close the app.")
                    .multilineTextAlignment(.center)
                    .foregroundStyle(.secondary)
                    .lineSpacing(3)
                Button("Choose a GGUF file…") { choosing = true }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
            default:
                Text("What’s on your mind?").font(.largeTitle.bold())
                Text("Try a prompt or write your own.").foregroundStyle(.secondary)
                HStack {
                    ForEach(["Plan a weekend hike", "Explain tides", "Write a haiku"], id: \.self) { example in
                        Button(example) { chat.draft = example; typing = true }
                    }
                }
            }
        }
        .padding()
    }

    private var conversation: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 24) {
                    ForEach(chat.history) { turn in
                        Text(turn.prompt)
                            .padding(.horizontal, 16)
                            .padding(.vertical, 12)
                            .background(accent.opacity(0.12), in: RoundedRectangle(cornerRadius: 16))
                            .frame(maxWidth: .infinity, alignment: .trailing)
                        HStack(alignment: .top, spacing: 12) {
                            Image(systemName: "water.waves")
                                .foregroundStyle(accent)
                                .accessibilityLabel("Brook")
                            if turn.reply.isEmpty && turn.id == chat.history.last?.id && chat.busy {
                                ProgressView().controlSize(.small)
                            } else {
                                Text(turn.reply.isEmpty ? "No text returned." : turn.reply)
                                    .lineSpacing(4)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                    }
                    Color.clear.frame(height: 1).id("end")
                }
                .textSelection(.enabled)
                .font(.system(size: 16))
                .padding(.horizontal, 34)
                .padding(.top, 30)
            }
            .onChange(of: chat.history.last?.reply) { _, _ in proxy.scrollTo("end") }
        }
    }

    private var composer: some View {
        HStack(alignment: .bottom, spacing: 12) {
            TextField("Message Brook", text: $chat.draft, axis: .vertical)
                .font(.system(size: 16))
                .textFieldStyle(.plain)
                .lineLimit(1...5)
                .focused($typing)
                .disabled(chat.phase == .empty || chat.phase == .loading)
                .padding(.vertical, 8)
                .onSubmit { chat.send() }
            if chat.phase == .replying || chat.phase == .stopping {
                Button("Stop", systemImage: "stop.fill") { chat.stop() }
                    .keyboardShortcut(.escape, modifiers: [])
                    .disabled(chat.phase == .stopping)
                    .buttonStyle(.bordered)
                    .controlSize(.large)
            } else {
                Button { chat.send() } label: {
                    Image(systemName: "arrow.up.circle.fill")
                        .font(.system(size: 33))
                        .foregroundStyle(chat.canSend ? accent : Color.secondary.opacity(0.4))
                }
                .accessibilityLabel("Send")
                .help("Send (⌘ Return)")
                .keyboardShortcut(.return, modifiers: [.command])
                .buttonStyle(.plain)
                .disabled(!chat.canSend)
            }
        }
        .padding(.leading, 18)
        .padding(.trailing, 11)
        .padding(.vertical, 10)
        .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 21))
        .overlay(RoundedRectangle(cornerRadius: 21).stroke(typing ? accent : Color.primary.opacity(0.15)))
        .padding(.horizontal, 24)
    }

    @ViewBuilder private var timing: some View {
        if chat.busy {
            TimelineView(.periodic(from: .now, by: 0.1)) { tick in
                let seconds = max(0, tick.date.timeIntervalSince(chat.started))
                let state = chat.phase == .loading ? "Loading" : chat.phase == .stopping ? "Stopping" : "Replying"
                Text("\(state)  ·  \(seconds, specifier: "%.1f") s")
            }
        } else if let report = chat.summary {
            let speed = Double(report.tokens) / max(0.001, report.seconds)
            let reason = report.finish == "length" ? "Token limit" : report.finish == "cancelled" ? "Stopped" : "Done"
            Text("\(reason)  ·  \(report.tokens) tokens  ·  \(report.seconds, specifier: "%.2f") s  ·  \(speed, specifier: "%.1f") tok/s")
                .monospacedDigit()
        }
    }
}
