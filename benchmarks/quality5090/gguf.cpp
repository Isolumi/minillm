// Read-only scorer. Link one copy to each of the two benchmark libraries.
// One response slot lives in an anonymous shared file owned by the Python parent.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#ifdef QUALITY_TQLLM
#include "tqllm/model.hpp"
#include <cuda_runtime.h>
#else
#include "llama.h"
#endif

constexpr int vocab = 151936, window = 1024, start = 127, rows = 896, width = 8;
static_assert(rows % width == 0 && start + rows == window - 1);
using Tokens = std::vector<uint32_t>;

struct Buffer {
    uint32_t picks[rows];
    float logits[rows][vocab];
};

#ifdef QUALITY_TQLLM
class Target {
    bool dense;
    tqllm::Model model;
    static tqllm::EngineOptions options(const char *draft) {
        tqllm::EngineOptions o;
        o.kv = "bf16";
        o.draft_model = draft;
        o.prompt_cache_set = true;
        o.prompt_cache = false;
        o.exact = true;
        o.tree = false;
        o.draft_window = 0;
        return o;
    }

  public:
    Target(char **args)
        : dense(std::string(args[3]) == "dense"),
          model(args[1], args[1], 1152 + 17, 1, options(args[2])) {
        if (!model.has_drafter() || model.prompt_cache_enabled() || !model.incremental() ||
            model.vocab_size() != vocab || model.slots() != 1)
            throw std::runtime_error("unexpected tqLLM model");
        model.set_sampling(0);
        model.set_penalties();
        model.set_ignore_eos(false);
        if (dense)
            model.set_full_logits(true);
    }
    void score(const Tokens &x, Buffer &out) {
        if (!model.prefill_state(Tokens(x.begin(), x.begin() + start), 0))
            throw std::runtime_error("tqLLM prefill unsupported");
        for (int j = 0; j < rows; j += width) {
            Tokens ids;
            auto first = x.begin() + start + j;
            model.verify(Tokens(first, first + width), start + j, ids);
            if (ids.size() != width)
                throw std::runtime_error("incorrect verifier width");
            std::copy(ids.begin(), ids.end(), out.picks + j);
            // The ordinary path leaves PRE-selection screen scores here. In full
            // mode the buffer instead holds the full-vocabulary int8 projection.
            auto ptr = model.verify_logits();
            if (!ptr || cudaMemcpy(out.logits[j], ptr, sizeof(float) * width * vocab,
                                   cudaMemcpyDeviceToHost) != cudaSuccess)
                throw std::runtime_error("tqLLM did not expose verifier scores");
            model.commit(width);
        }
        model.synchronize();
    }
};
#else
class Target {
    llama_model *model;
    llama_context *ctx;
    llama_batch_ext *batch;

  public:
    explicit Target(char **args) {
        llama_backend_init();
        auto params = llama_model_default_params();
        params.n_gpu_layers = 99;
        model = llama_model_load_from_file(args[1], params);
        if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model)) != vocab)
            throw std::runtime_error("unexpected llama.cpp vocabulary");
        auto cp = llama_context_default_params();
        cp.n_ctx = 1152;
        cp.n_seq_max = 1;
        cp.n_threads = cp.n_threads_batch = 3;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx = llama_init_from_model(model, cp);
        if (!ctx)
            throw std::runtime_error("llama.cpp target load failed");
        batch = llama_batch_ext_init(ctx);
        if (!batch)
            throw std::runtime_error("batch allocation failed");
    }
    void consume(const Tokens &x, int pos, int n, bool score) {
        llama_batch_ext_clear(batch);
        for (int k = 0; k < n; k++) {
            const llama_pos p = pos + k;
            if (llama_batch_ext_add_token(batch, 0, x[p]) != k ||
                !llama_batch_ext_set_pos(batch, k, &p) ||
                !llama_batch_ext_set_output_logits(batch, k, score || k == n - 1))
                throw std::runtime_error("invalid llama.cpp batch");
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
            throw std::runtime_error("llama_process failed");
    }
    void score(const Tokens &x, Buffer &out) {
        llama_memory_clear(llama_get_memory(ctx), true);
        consume(x, 0, start, false);
        for (int j = 0; j < rows; j += width) {
            consume(x, start + j, width, true);
            for (int i = 0; i < width; i++) {
                float *src = llama_get_logits_ith(ctx, i);
                if (!src)
                    throw std::runtime_error("missing llama.cpp scores");
                std::memcpy(out.logits[j + i], src, sizeof(float) * vocab);
                out.picks[j + i] = std::max_element(src, src + vocab) - src;
            }
        }
    }
    ~Target() {
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
    }
};
#endif

int main(int argc, char **argv) try {
    if (argc != 5)
        throw std::runtime_error("expected target, draft, mode and buffer fd");
    int fd = std::stoi(argv[4]);
    struct stat st{};
    if (fstat(fd, &st) || st.st_size != sizeof(Buffer))
        throw std::runtime_error("wrong buffer size");
    void *p = mmap(nullptr, sizeof(Buffer), PROT_WRITE | PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED)
        throw std::runtime_error("mmap failed");
    Target model(argv);
    Tokens x(window);
    std::cout << "ready" << std::endl;
    while (std::cin.read(reinterpret_cast<char *>(x.data()), sizeof(uint32_t) * x.size())) {
        if (*std::max_element(x.begin(), x.end()) >= vocab)
            throw std::runtime_error("invalid token");
        model.score(x, *static_cast<Buffer *>(p));
        std::cout << "done" << std::endl;
    }
    munmap(p, sizeof(Buffer));
    return std::cin.gcount() != 0;
} catch (const std::exception &err) {
    std::cerr << err.what() << std::endl;
    return 1;
}
