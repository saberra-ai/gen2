#include "gen2.hpp"
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    auto model = gen2::session::open(argv[1], 4096, 2048);
    try {
        model.new_session();
        return 1;
    } catch (const gen2::error& e) {
        if (e.code != GEN2_IDLE) throw;
    }
    std::cout << model.explain() << '\n';
    model.load();
    std::cout << model.load_report() << '\n';
    auto chat = model.new_session();
    model.close();
    chat.start_greedy(argv[2], 8);
    if (!chat.invocation()) return 1;
    for (;;) {
        auto e = chat.next();
        std::cout << e.json << '\n';
        if (e.done) break;
    }
    std::cout << chat.report() << '\n' << chat.explain_analyze() << '\n';
}
