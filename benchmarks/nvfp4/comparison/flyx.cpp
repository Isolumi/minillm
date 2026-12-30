// Thin C ABI over flyx's C++ interface. Its Python text stream hides which
// stop ID ended each request. We need the ID to compare exact greedy replies.
#include <algorithm>
#include <exception>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/session/session.h"

namespace {
struct Model {
    flyx::Engine engine;
    flyx::Session session{&engine};
};
thread_local std::string error;
std::unique_ptr<Model> current;
}  // namespace

extern "C" const char *probe_error() { return error.c_str(); }

extern "C" void probe_close() { current.reset(); }

extern "C" int probe_load(const char *model, const char *dir, const char *draft, int width, int kv,
                          int tree, int aggressive, const char *backend_options, char *description) {
    try {
        if (current) {
            error = "Model already loaded";
            return -1;
        }
        auto runtime = std::make_unique<Model>();
        auto &engine = runtime->engine;
        flyx::EngineOptions options;
        options.backend = "cuda";
        options.backend_dir = dir;
        options.max_ctx = 1152;
        options.ctx_given = true;
        options.speculative = true;
        options.drafter_files.push_back(draft);
        options.verbose = false;
        if (width > 0) options.width = width;
        if (tree >= 0) {
            options.draft_trees_given = true;
            options.draft_trees = tree == 1;
        }
        options.kv = kv == 16 ? FLYX_KV_16 : kv == 8 ? FLYX_KV_FP8 : FLYX_KV_DEFAULT;
        if (aggressive) options.auto_level = flyx::plan::AutoLevel::kAggressive;
        if (backend_options && *backend_options) options.backend_options = backend_options;
        if (!engine.load(model, options, &error)) return -1;
        auto stops = engine.eos();
        std::sort(stops.begin(), stops.end());
        if (stops != std::vector<int32_t>{151643, 151645} || !engine.has_drafter() ||
            engine.backend_name() != "cuda" || engine.width() < 1) {
            error = "Expected Qwen3 stops, CUDA and an active drafter";
            return -1;
        }
        if ((kv && engine.options().kv != options.kv) || engine.wanted_ctx() != options.max_ctx) {
            error = "Unexpected KV precision or context size";
            return -1;
        }
        if (!runtime->session.init(&error)) return -1;
        std::string modes;
        for (size_t i = 0; i < engine.widths().size(); ++i) {
            const int n = engine.widths()[i];
            if (n == 0) continue;
            if ((tree >= 0 && engine.round_trees()[i] != bool(tree)) || (width > 0 && n != width)) {
                error = "Unexpected draft shape or width";
                return -1;
            }
            modes += (engine.round_trees()[i] ? "tree" : "chain") + std::to_string(n) + " ";
        }
        if (modes.empty() || engine.draft_weights().empty() ||
            std::snprintf(description, 512, "%s %s %s", engine.drafter(),
                          engine.draft_weights().c_str(), modes.c_str()) >= 512) {
            error = "Missing or incomplete draft plan";
            return -1;
        }
        current = std::move(runtime);
        return 0;
    } catch (const std::exception &ex) {
        error = ex.what();
        return -1;
    }
}

extern "C" int probe_request(const int32_t *ids, int n, int limit, int32_t *tokens, int32_t *counts) {
    try {
        if (!current || n < 1 || limit < 1 || n + limit > 1152) {
            error = "Invalid context";
            return -1;
        }
        flyx::GenerateRequest prompt;
        prompt.prompt.assign(ids, ids + n);
        prompt.max_new_tokens = limit;
        prompt.prefix_reuse = false;
        prompt.divergence_checkpoints = false;
        prompt.sampling.temperature = 0;
        prompt.sampling.accept_min_p = 0;
        prompt.sampling.accept_typical = 0;
        std::vector<int32_t> result;
        result.reserve(limit);
        flyx::TextSink sink = [&result](std::string_view, const int32_t *t, int k) {
            if (k) result.insert(result.end(), t, t + k);
            return true;
        };
        flyx::GenerateResult answer;
        if (flyx::generate(current->session, prompt, sink, &answer, &error)) return -1;
        const auto &u = answer.usage;
        if (u.prompt_tokens != n || u.reused_tokens || int(result.size()) != u.new_tokens ||
            (answer.stop_token >= 0 ? u.finish_reason != FLYX_FINISH_STOP
                                    : u.finish_reason != FLYX_FINISH_LENGTH)) {
            error = "Unexpected prompt, cache reuse or completion counts";
            return -1;
        }
        if (answer.stop_token >= 0) result.push_back(answer.stop_token);
        if (result.empty() || int(result.size()) > limit) {
            error = "Invalid number of decisions";
            return -1;
        }
        counts[0] = u.rounds;
        counts[1] = u.accepted_drafts;
        counts[2] = u.drafted;
        std::copy(result.begin(), result.end(), tokens);
        return int(result.size());
    } catch (const std::exception &ex) {
        error = ex.what();
        return -1;
    }
}
