#pragma once
#include <cstddef>
#include <cstring>

namespace chibi_asr::detail {

// A compact, contiguous interval for position-independent row operations.
// Compare every input byte, then restore all positions before a temporal op.
struct RepeatedEdges {
    int first, end, count;
    bool same_ends = false;

    explicit RepeatedEdges(int n) : first(0), end(n), count(n) {}
    RepeatedEdges(int n, const float *x, int stride, int width) : RepeatedEdges(n) {
        auto same = [&](int i, int j) {
            return !std::memcmp(x + (size_t)i*stride, x + (size_t)j*stride, width*sizeof(float));
        };
        while (first+1 < end && same(first+1, 0)) ++first;
        while (end > first+1 && same(end-2, n-1)) --end;
        same_ends = end > first+1 && same(end-1, first);
        if (same_ends) --end;
    }
    int size() const { return end-first; }
    void restore(float *rows, int width) const {
        const size_t bytes = width*sizeof(float);
        for (int i=0; i<first; ++i)
            std::memcpy(rows + (size_t)i*width, rows + (size_t)first*width, bytes);
        const int tail = same_ends ? first : end-1;
        for (int i=end; i<count; ++i)
            std::memcpy(rows + (size_t)i*width, rows + (size_t)tail*width, bytes);
    }
};
} // namespace chibi_asr::detail
