// A model-free check for a change in GPU time after cudaGraphUpload.
// Run each case in a fresh process so the first upload really is the first.
#include <algorithm>
#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <string_view>

static void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(status));
        std::exit(1);
    }
}
#define CUDA(call) check((call), __LINE__)

constexpr int nodes = 384;
constexpr int repeats = 16;
constexpr int samples = 31;

__global__ void write_marker(int *out, int token) { *out = token; }

static cudaGraphExec_t capture(cudaStream_t stream, int *out, int size) {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 1; i <= size; ++i)
        write_marker<<<1, 1, 0, stream>>>(out, i);
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&exec, graph, 0));
    CUDA(cudaGraphDestroy(graph));
    return exec;
}

static double measure(cudaGraphExec_t probe, cudaStream_t stream, cudaEvent_t start,
                      cudaEvent_t stop) {
    std::array<float, samples> times{};
    for (int i = -4; i < samples; ++i) {
        CUDA(cudaGraphLaunch(probe, stream));
        CUDA(cudaEventRecord(start, stream));
        for (int r = 0; r < repeats; ++r)
            CUDA(cudaGraphLaunch(probe, stream));
        CUDA(cudaEventRecord(stop, stream));
        CUDA(cudaEventSynchronize(stop));
        if (i >= 0)
            CUDA(cudaEventElapsedTime(&times[i], start, stop));
    }
    std::sort(times.begin(), times.end());
    return times[samples / 2] * 1000.0 / repeats;
}

int main(int argc, char **argv) {
    int size = nodes;
    std::string_view text = argc == 2 ? argv[1] : "";
    auto end = text.data() + text.size();
    auto parsed = std::from_chars(text.data(), end, size);
    if (parsed.ec != std::errc{} || parsed.ptr != end || size < 1 || size > 4096) {
        std::fprintf(stderr, "usage: %s <nodes per uploaded graph, 1..4096>\n", argv[0]);
        return 2;
    }

    int *markers;
    cudaStream_t run, upload;
    cudaEvent_t start, stop;
    CUDA(cudaMalloc(&markers, 3 * sizeof(int)));
    CUDA(cudaStreamCreateWithFlags(&run, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&upload, cudaStreamNonBlocking));
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    CUDA(cudaMemsetAsync(markers, 0, 3 * sizeof(int), run));
    write_marker<<<1, 1, 0, run>>>(markers, 0);
    CUDA(cudaStreamSynchronize(run));

    // No shared inputs, outputs or dependencies between the three graphs.
    auto probe = capture(run, markers, nodes);
    auto first = capture(upload, markers + 1, size);
    auto second = capture(upload, markers + 2, size);
    auto sample = [&](int a, int b) {
        double us = measure(probe, run, start, stop);
        int seen[3];
        CUDA(cudaMemcpy(seen, markers, sizeof(seen), cudaMemcpyDeviceToHost));
        if (seen[0] != nodes || seen[1] != a || seen[2] != b) {
            std::fprintf(stderr, "unexpected graph execution order\n");
            std::exit(1);
        }
        return us;
    };
    double baseline = sample(0, 0);
    CUDA(cudaGraphUpload(first, upload));
    CUDA(cudaGraphUpload(second, upload));
    CUDA(cudaStreamSynchronize(upload));
    double pending = sample(0, 0);
    CUDA(cudaGraphLaunch(second, run));
    double later = sample(0, size);
    CUDA(cudaGraphLaunch(first, run));
    double ready = sample(size, size);

    for (auto graph : {first, second, probe})
        CUDA(cudaGraphExecDestroy(graph));
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
    CUDA(cudaStreamDestroy(upload));
    CUDA(cudaStreamDestroy(run));
    CUDA(cudaFree(markers));
    std::printf("{\"uploaded_nodes\":%d,\"probe_nodes\":%d,\"samples\":%d,\"repeats\":%d,"
                "\"before_us\":%.3f,\"uploaded_us\":%.3f,\"second_ran_us\":%.3f,"
                "\"first_ran_us\":%.3f}\n",
                size, nodes, samples, repeats, baseline, pending, later, ready);
}
