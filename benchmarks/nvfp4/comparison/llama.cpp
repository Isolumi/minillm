// Link this probe to the upstream server-context in an isolated llama.cpp checkout.
// No socket, text input, prefix cache, cross-request batching, or Python in the timer.
#include "arg.h"
#include "common.h"
#include "server-context.h"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

using tick = std::chrono::steady_clock;

static json measure(server_context &server, const common_params &config, const json &row) {
    const auto input = row.at("prompt").get<llama_tokens>();
    const int limit = row.at("limit").get<int>();
    if (input.empty() || input.size() + limit > 1152 || limit < 1) {
        throw std::runtime_error("out-of-range request");
    }

    const auto start = tick::now();
    auto reader = server.get_response_reader();
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = reader.get_new_id();
    task.tokens = server_tokens(input, false);
    task.params.cache_prompt = false;
    task.params.return_tokens = true;
    task.params.n_predict = limit;
    task.params.sampling = config.sampling;
    task.params.speculative = config.speculative;
    reader.post_task(std::move(task));
    auto response = reader.next([] { return false; });
    const auto *result = dynamic_cast<server_task_result_cmpl_final *>(response.get());
    if (!result) {
        throw std::runtime_error("missing completion");
    }
    const auto &tokens = result->tokens;
    const auto elapsed = std::chrono::duration<double, std::milli>(tick::now() - start);
    auto &stats = result->stats;
#ifdef MINILLM_PCTREE
    constexpr auto limit_stop = STOP_TYPE_LIMIT;
#else
    constexpr auto limit_stop = STOP_TYPE_LIMIT_TOKEN;
#endif
    if (result->truncated || result->n_prompt_tokens_cache || stats.n_prompt_cached ||
        stats.n_prompt_processed != input.size() || tokens.empty() || int(tokens.size()) > limit ||
        (result->stop != STOP_TYPE_EOS && result->stop != limit_stop)) {
        throw std::runtime_error("invalid context, stop, or cache state");
    }
    return json{
        {"output", tokens}, {"total_ms", elapsed.count()}, {"cached_tokens", stats.n_prompt_cached},
        {"eos", result->stop == STOP_TYPE_EOS}, {"proposed", stats.n_draft_tokens},
        {"accepted", stats.n_draft_accepted}, {"verifications", stats.n_draft_verif_steps},
        {"prompt_length", stats.n_prompt_processed},
#ifdef MINILLM_PCTREE
        {"pctree", config.speculative.draft.dspark_pctree},
#endif
    };
}

int main(int argc, char **argv) {
    common_init();
    common_params config;
    if (!common_params_parse(argc, argv, config, LLAMA_EXAMPLE_SERVER)) return 1;
    config.n_parallel = 1;
    config.n_ctx = 1152;
    config.sampling.temp = 0;
    config.sampling.samplers = {COMMON_SAMPLER_TYPE_TEMPERATURE};
    config.cache_ram_mib = 0;
    llama_backend_init();
    llama_numa_init(config.numa);

    server_context server;
    if (!server.load_model(config)) return 2;
    std::thread worker([&server] { server.start_loop(); });
    int status = 0;
    try {
        std::string line;
        while (std::getline(std::cin, line)) {
            auto reply = measure(server, config, json::parse(line));
            std::cout << "QWEN_RESULT " << reply.dump() << std::endl;
        }
    } catch (const std::exception &err) {
        std::cerr << "QWEN_ERROR " << err.what() << '\n';
        status = 3;
    }
    server.terminate();
    worker.join();
    return status;
}
