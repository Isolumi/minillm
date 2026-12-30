// Choose a price schedule on the GPU. Zero denotes the start of a
// request. The result buffer belongs to the previous target pass until
// this draft has finished, including when the previous pass copied text.
struct TreePrices {
    const int *result;
    const float *terms;

    __device__ __forceinline__ const float *schedule(int depth) const {
        int last = result[0];
        int policy = last == 0 ? 0 : (last <= 8 ? 1 : 2);
        int segment = depth == 0 ? 0 : (depth < 4 ? 1 : 2);
        return terms + (policy * 3 + segment) * 5;
    }

    __device__ __forceinline__ void operator()(const BF *v, const BF *b, float *row, float price,
                                              int depth) const {
        const float *p = schedule(depth);
        expand<true>(v, b, row, price, p[0], p[1], p[2], p[3], p[4]);
    }
};
