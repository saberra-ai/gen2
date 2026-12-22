#include "gen2.hpp"
#include <iostream>
#include <fstream>

static void drain(gen2::session& chat) {
    if (!chat.invocation()) throw std::runtime_error("missing invocation");
    for (;;) {
        auto e = chat.next();
        std::cout << e.json << '\n';
        if (e.done) break;
    }
    std::cout << chat.report() << '\n' << chat.explain_analyze() << '\n';
}

int main(int argc, char** argv) {
    if (argc != 3 && argc != 5) return 2;
    auto model = argc == 5 ? gen2::session::open_projector(argv[1], argv[3], 6144, 2048)
                           : gen2::session::open(argv[1], 4096, 2048);
    model.signals({1, 1, 0, 1, 0});
    try {
        model.new_session();
        return 1;
    } catch (const gen2::error& e) {
        if (e.code != GEN2_IDLE) throw;
    }
    std::cout << model.explain() << '\n';
    model.load();
    std::cout << model.load_report() << '\n';
    if (argc == 5 && std::string(argv[2]) == "--audio") {
        std::ifstream file(argv[4], std::ios::binary | std::ios::ate);
        auto bytes = file.tellg();
        if (bytes <= 0 || bytes % sizeof(float)) return 2;
        std::vector<float> pcm(bytes / sizeof(float));
        if (!file.seekg(0).read(reinterpret_cast<char*>(pcm.data()), bytes)) return 2;
        auto asr = model.new_session();
        asr.start_media(32, GEN2_MEDIA_TRANSCRIBE, {}, {}, pcm);
        drain(asr);
        asr.close();
        auto speech = model.new_session();
        speech.start_media(128, GEN2_MEDIA_SPEAK, "Good morning.");
        drain(speech);
        return 0;
    }
    auto chat = model.new_session();
    model.close();
    if (argc == 5) chat.start_media(8, GEN2_MEDIA_ANSWER, argv[2], argv[4]);
    else {
        chat.prepare_opening();
        chat.withdraw();
        chat.start_greedy(argv[2], 8);
    }
    drain(chat);
}
