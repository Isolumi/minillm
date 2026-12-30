// Link against the pinned tqLLM library. All requests use Model's native ID API.
// The Python transport and model loading are outside the per-request clock.
#include "tqllm/model.hpp"
#include <cuda_runtime.h>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using tick = std::chrono::steady_clock;

static bool terminal(uint32_t token) {
    return token == 151643 || token == 151645;
}

static void request(tqllm::Model &model, const std::vector<uint32_t> &prompt, uint32_t limit, int width) {
    if (prompt.empty() || limit < 1 || limit > 512 || prompt.size() + limit > 1152) {
        throw std::runtime_error("out of range request");
    }

    uint64_t stats[5] = {};
    const auto start = tick::now();
    model.spec_begin(prompt, limit, width);
    const auto first = tick::now();
    size_t scanned = 0;
    bool active = true;
    for (;;) {
        // The engine has a single built-in stop. Inspect the new IDs after
        // each speculative pass to enforce both Qwen stops, including when
        // the second one appears in the middle of an accepted block.
        const auto &ids = model.spec_tokens();
        if (ids.size() < scanned) throw std::runtime_error("shrinking output");
        while (scanned < ids.size() && scanned < limit && !terminal(ids[scanned])) ++scanned;
        if (scanned < ids.size() || scanned == limit || !active) break;
        active = model.spec_advance();
    }
    auto ids = model.spec_finish(stats);
    if (ids.empty() || ids.size() < scanned || ids.size() > limit)
        throw std::runtime_error("invalid output length");
    if (scanned < ids.size()) {
        if (!terminal(ids[scanned])) throw std::runtime_error("unexpected stop");
        ids.resize(scanned + 1);
    } else if (ids.size() != limit) {
        throw std::runtime_error("lost terminal ID");
    }
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("CUDA request failed");
    const auto end = tick::now();
    using ms = std::chrono::duration<double, std::milli>;
    std::cout << std::setprecision(14) << "TOKENS " << ms(end - start).count()
              << " " << ms(first - start).count() << " " << model.prompt_reused(0)
              << " " << stats[0] << " " << stats[1] << " " << stats[2];
    for (const auto id : ids) std::cout << " " << id;
    std::cout << std::endl;
}

int main(int argc, char **argv) try {
    if (argc != 6) throw std::runtime_error("target, draft, width, exact and window required");
    const int width = std::stoi(argv[3]);
    if (width < 1 || width > 15) throw std::runtime_error("unsupported width");
    tqllm::EngineOptions opt;
    opt.kv = "bf16";
    opt.draft_model = argv[2];
    opt.prompt_cache_set = true;
    opt.prompt_cache = false;
    opt.exact = std::stoi(argv[4]);
    opt.tree = false;  // The pinned 128-wide Qwen3 attention supports chain verification.
    opt.draft_window = std::stoi(argv[5]);
    // The native verifier reserves max(16, draft_block) + 1 scratch rows.
    tqllm::Model model(argv[1], argv[1], 1152 + 17, 1, opt);
    if (!model.has_drafter() || !model.incremental() || model.prompt_cache_enabled()
        || model.context() < 1152 + 17 || model.slots() != 1)
        throw std::runtime_error("unexpected model settings");
    model.set_sampling(0);
    model.set_penalties();
    model.set_ignore_eos(false);
    std::cout << "READY" << std::endl;
    uint32_t length, limit;
    while (std::cin >> length >> limit) {
        if (!length || length > 1152) throw std::runtime_error("invalid prompt length");
        std::vector<uint32_t> prompt(length);
        for (auto &id : prompt) {
            if (!(std::cin >> id) || id >= model.vocab_size())
                throw std::runtime_error("invalid token ID");
        }
        request(model, prompt, limit, width);
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "tqLLM control failed: " << e.what() << std::endl;
    return 1;
}
