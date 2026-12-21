// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "dl_model_base.hpp"
#include "tail_plan.hpp"
#include <cassert>
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace ralomi {
void mel_rows(const float *, int, float *, float *);
// Specific to the pinned W16A16 stream100 graph and ESP-DL 3.3.13.
// One ESP-DL stage per node, in the same topological order as Model::run().
class StreamPlan {
    using Tensor = dl::TensorBase;
    static constexpr int nodes = 293, rows = 25, width = 320, taps = 8, channels = 216;
    enum Kind { Other, Matrix, Norm, Slice, Mul, Add, History, Concat, Relu, Rescale };
    struct Op {
        Kind kind = Other;
        bool local = false;
        int slot = -1;
        void *saved = nullptr;
        Tensor *a = nullptr, *b = nullptr, *out = nullptr;
    };
    std::vector<Op> ops;
    using Buffer = std::unique_ptr<int16_t, decltype(&std::free)>;
    // Single outstanding copy. The worker never touches the graph or
    // calls ESP-DL. Join before releasing the flash mapping at close.
    struct Loader {
        SemaphoreHandle_t ready = nullptr, wake = nullptr;
        TaskHandle_t task = nullptr;
        const int16_t *src = nullptr;
        int16_t *dst = nullptr;
        int bytes = 0;
        const float *audio = nullptr;
        float *mel = nullptr, *fft = nullptr;
        int frames = 0;
        static void run(void *arg) {
            auto &job = *static_cast<Loader *>(arg);
            for (;;) {
                xSemaphoreTake(job.wake, portMAX_DELAY);
                if (job.audio) {
                    mel_rows(job.audio, job.frames, job.mel, job.fft);
                    job.audio = nullptr;
                } else {
                    if (!job.src) break;
                    std::memcpy(job.dst, job.src, job.bytes);
                }
                xSemaphoreGive(job.ready);
            }
            xSemaphoreGive(job.ready);
            vTaskDelete(nullptr);
        }
        void start() {
            wake = xSemaphoreCreateBinary();
            ready = xSemaphoreCreateBinary();
            if (wake && ready && xTaskCreatePinnedToCore(run, "asr_load", 4096, this, 2, &task, 0) != pdPASS)
                task = nullptr;
        }
        void send(int16_t *output, const int16_t *input, int count) {
            src = input;
            dst = output;
            bytes = count * sizeof(int16_t);
            xSemaphoreGive(wake);
        }
        void wait() { xSemaphoreTake(ready, portMAX_DELAY); }
        ~Loader() {
            if (task) {
                send(nullptr, nullptr, 0);
                wait();
            }
            if (ready) vSemaphoreDelete(ready);
            if (wake) vSemaphoreDelete(wake);
        }
    } loader;
    Buffer x{nullptr, std::free}, y{nullptr, std::free};

    static bool valid(Tensor *t, int length = rows, int dim = 0) {
        return t && !t->cache && t->get_dtype() == dl::DATA_TYPE_INT16 &&
               t->shape.size() == 3 && t->shape[0] == 1 && t->shape[1] == length &&
               t->shape[2] > 0 && t->shape[2] <= width && (!dim || t->shape[2] == dim);
    }

    // ralomi_ops_test.py also checks the pinned Slice offsets and consumers.
    bool historyBlock(int i) const {
        if (i + 3*taps > nodes || !valid(ops[i].a, rows + taps, channels)) return false;
        for (int j = 0; j < taps; ++j) {
            const auto &s = ops[i+j], &m = ops[i+taps+j], &a = ops[i+2*taps+j];
            if (s.kind != Slice || m.kind != Mul || a.kind != Add ||
                s.a != ops[i].a || m.a != s.out || a.b != m.out ||
                (j && a.a != ops[i+2*taps+j-1].out) ||
                !valid(m.a, rows, channels) || !valid(m.out, rows, channels) ||
                !valid(a.a, rows, channels) || !valid(a.out, rows, channels)) return false;
        }
        return true;
    }

    void history(dl::Model &net, int i) {
        // The eight slices are contiguous views of Concat, retained for next_state.
        // Alternate each Mul with its matching Add in the original accumulation
        // order. Only the final sum needs to reach the planner's shared arena.
        auto *base = ops[i].a->get_element_ptr<int16_t>();
        for (int j = 0; j < taps; ++j) {
            const auto &m = ops[i+taps+j], &a = ops[i+2*taps+j];
            m.a->cache = base + (taps - 1 - j) * channels;
            m.out->cache = x.get();
            net.run(nodes, i+taps+j);
            m.a->cache = m.out->cache = nullptr;
            a.b->cache = x.get();
            if (j) a.a->cache = y.get();
            if (j + 1 < taps) a.out->cache = y.get();
            net.run(nodes, i+2*taps+j);
            a.a->cache = a.b->cache = a.out->cache = nullptr;
        }
    }

    // The packed W16 filters contain groups of eight output channels.
    // Share y with history(), keeping two banks and one result tile in SRAM.
    bool tiledProject(dl::Model &net, int i, int steps, int in, int out) {
        const auto &op = ops[i];
        auto *w = op.b;
        if (!windowsReady || !w || w->cache || w->get_dtype() != dl::DATA_TYPE_INT16 ||
            w->shape.size() != 2 || w->shape[0] != in || w->shape[1] != out ||
            (out % 8 && out != 157)) return false;
        const int tile = channels * extended / (2 * in + extended) / 8 * 8;
        // ESP-DL 3.3.13 needs at least one complete vector even on the
        // unaligned path. The 157-way classifier ends with 13, never 5.
        if (tile < 8 || (out % tile && out % tile < 8)) return false;

        const auto *src = w->get_element_ptr<int16_t>();
        auto *dest = op.out->get_element_ptr<int16_t>();
        auto *tmp = y.get() + 2 * tile * in;
        auto load = [&](int off, int bank) {
            int count = std::min(tile, out - off) * in;
            auto *dst = y.get() + bank * tile * in;
            if (loader.task) loader.send(dst, src + off * in, count);
            else std::memcpy(dst, src + off * in, count * sizeof(int16_t));
        };
        load(0, 0);
        for (int off = 0, bank = 0; off < out; off += tile, bank ^= 1) {
            const int n = std::min(tile, out - off);
            if (loader.task) loader.wait();
            if (off + tile < out) load(off + tile, bank ^ 1);
            w->cache = y.get() + bank * tile * in;
            w->set_shape({in, n});
            op.out->set_shape({1, steps, n});
            op.out->cache = tmp;
            net.run(nodes, i);
            for (int t = 0; t < steps; ++t)
                std::memcpy(dest + out*t + off, tmp + t*n, n * sizeof(int16_t));
        }
        w->cache = op.out->cache = nullptr;
        w->set_shape({in, out});
        op.out->set_shape({1, steps, out});
        return true;
    }

    void project(dl::Model &net, int i, int steps) {
        const auto &op = ops[i];
        const int in = op.a->shape.back(), out = op.out->shape.back();
        if (steps < rows) {
            resize(op.a, steps);
            resize(op.out, steps);
        }
        if (op.kind == Matrix) {
            if (op.a->get_element_ptr() != x.get())
                std::memcpy(x.get(), op.a->get_element_ptr(), steps * in * sizeof(int16_t));
            op.a->cache = x.get();
            if (!tiledProject(net, i, steps, in, out)) {
                if (!windowsReady || out <= channels) op.out->cache = y.get();
                net.run(nodes, i);
                if (op.out->cache) {
                    op.out->cache = nullptr;
                    std::memcpy(op.out->get_element_ptr(), y.get(), steps * out * sizeof(int16_t));
                }
            }
            op.a->cache = nullptr;
        } else {
            net.run(nodes, i);
        }
        if (steps < rows) {
            resize(op.a, rows);
            resize(op.out, rows);
        }
    }

public:
    bool prepare(dl::Model &net) {
        auto *f = net.get_fbs_model();
        f->load_map();
        const auto order = f->topological_sort();
        if (order.size() != nodes) {
            f->clear_map();
            return false;
        }
        ops.resize(nodes);
        for (int i = 0; i < nodes; ++i) {
            auto &op = ops[i];
            const auto type = f->get_operation_type(order[i]);
            if (type == "MatMul") op.kind = Matrix;
            else if (type == "LayerNormalization") op.kind = Norm;
            else if (type == "Slice") op.kind = Slice;
            else if (type == "Mul") op.kind = Mul;
            else if (type == "Add") op.kind = Add;
            else if (type == "Concat") op.kind = Concat;
            else if (type == "Relu") op.kind = Relu;
            else if (type == "RequantizeLinear") op.kind = Rescale;
            else if (type != "Reshape") {
                f->clear_map();
                return false;
            }
            std::vector<std::string> in, out;
            f->get_operation_inputs_and_outputs(order[i], in, out);
            const bool binary = op.kind == Add || op.kind == Concat;
            if (in.empty() || out.size() != 1 || (binary && in.size() != 2)) {
                f->clear_map();
                return false;
            }
            op.a = net.get_intermediate(in[0]);
            op.out = net.get_intermediate(out[0]);
            if (binary || (op.kind == Matrix && in.size() == 2)) op.b = net.get_intermediate(in[1]);
        }
        f->clear_map();
        int blocks = 0, matrices = 0, norms = 0;
        for (int i = 0; i < nodes; ++i) {
            auto &op = ops[i];
            if (op.kind == Matrix || op.kind == Norm) {
                if (!valid(op.a) || !valid(op.out)) return false;
                if (op.kind == Matrix) ++matrices;
                else ++norms;
            } else if (op.kind == Slice && historyBlock(i)) {
                ++blocks;
                op.kind = History;
                i += 3*taps - 1;
            }
        }
        if (blocks != 8 || matrices != 26 || norms != 9) return false;
        if (planWindows() && allocate(extended)) return true;
        return allocate(rows);
    }

private:
    // Each input step is four adjacent 40-bin mel frames. Stream100
    // normally reshapes 100 frames to 25 steps before the first matrix.
    static constexpr int first = 2, last = 284, slots = 5;
    static constexpr int extended = TailPlan::maximum;
    static_assert(rows == TailPlan::regular);
    bool windowsReady = false;
    Buffer pool{nullptr, std::free};
    static constexpr int stride = (extended + taps) * width;

    bool planWindows() {
        if (ops[first].kind != Matrix || !valid(ops[first].a, rows, 160) ||
            !valid(ops[last].out, rows, 157)) return false;
        Tensor *active[slots] = {};
        int joins = 0;
        for (int i = first; i <= last; ++i) {
            Op &op = ops[i];
            if (op.kind == Slice || op.kind == Mul) return false;
            if (op.kind == Concat) {
                if (!valid(op.a, taps, channels) || !valid(op.b, rows, channels) ||
                    !valid(op.out, rows + taps, channels)) return false;
                ++joins;
            } else if (!valid(op.out)) return false;
            // All but the last Add of a history block use local SRAM.
            int end = op.kind == History ? i + 3*taps - 1 : i;
            // Short-lived sums can share the matrix input workspace.
            if (op.kind == Add && i < last && ops[i+1].a == op.out &&
                (ops[i+1].kind == Norm || ops[i+1].kind == Relu)) {
                op.local = true;
                for (int k = i + 2; k <= last; ++k)
                    if (ops[k].a == op.out || ops[k].b == op.out) op.local = false;
            }
            // In this graph Norm reads the complete row before replacing
            // each element, ReLU is elementwise, and MatMul never writes
            // its input. The residual rescale is the last reader of x.
            if ((op.kind == Norm || op.kind == Relu) && i > first && ops[i-1].local &&
                ops[i-1].out == op.a && i < last && ops[i+1].a == op.out &&
                op.out->shape == op.a->shape &&
                ((op.kind == Norm && ops[i+1].kind == Relu) ||
                 (op.kind == Relu && ops[i+1].kind == Matrix))) {
                op.local = true;
                for (int k = i+2; k <= last; ++k) {
                    if (k == i+2 && op.kind == Relu && ops[k].kind == Rescale) continue;
                    if (ops[k].a == op.out || ops[k].b == op.out) op.local = false;
                }
            }
            int j = 0;
            while (j < slots && active[j]) ++j;
            if (j == slots) return false;
            active[j] = ops[end].out;
            ops[end].slot = j;
            i = end;
            // Release after the last consumer, including the skip connections.
            for (auto &t : active) {
                if (!t) continue;
                int k = i + 1;
                while (k <= last && ops[k].a != t && ops[k].b != t) ++k;
                if (k > last) t = nullptr;
            }
        }
        return joins == 8;
    }

    static void resize(Tensor *t, int n) {
        t->set_shape({1, n, t->shape.back()});
    }

    bool allocate(int n) {
        auto buffer = [](int elements) {
            return static_cast<int16_t *>(heap_caps_aligned_alloc(
                16, elements * sizeof(int16_t), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
        };
        x.reset();
        y.reset();
        x.reset(buffer(n * width));
        y.reset(buffer(n * (n == extended ? channels : width)));
        if (!x || !y) return false;

        windowsReady = n == extended;
        if (windowsReady) loader.start();
        return true;
    }

public:
    bool reserveWindow() {
        if (!windowsReady) return false;
        if (pool) return true;
        pool.reset(static_cast<int16_t *>(heap_caps_aligned_alloc(
            16, (slots + 1) * stride * sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)));
        return bool(pool);
    }

    void analyze(const float *pcm, int frames, float *mel) {
        const int first = loader.task ? frames / 2 : frames;
        if (loader.task) {
            loader.audio = pcm + first * kHop;
            loader.mel = mel + first * kMelBins;
            loader.frames = frames - first;
            loader.fft = reinterpret_cast<float *>(y.get());
            xSemaphoreGive(loader.wake);
        }
        mel_rows(pcm, first, mel, reinterpret_cast<float *>(x.get()));
        if (loader.task) loader.wait();
    }

    int16_t *input() { return pool.get() + slots * stride; }

    const int16_t *runWindow(dl::Model &net, int steps) {
        // Requantize uses TensorBase::data directly. Bind a separate arena
        // for this window and restore every borrowed tensor before returning.
        assert(steps > rows && steps <= extended && pool);
        auto *in = ops[first].a;
        void *original = in->data;
        in->data = input();
        resize(in, steps);
        for (int i = first; i <= last; ++i) {
            Op &op = ops[i];
            op.saved = op.out->data;
            if (op.slot >= 0) op.out->data = pool.get() + op.slot * stride;
            if (op.local) op.out->data = x.get();
            resize(op.out, steps + (op.kind == Concat ? taps : 0));
        }
        for (int i = first; i <= last; ++i) {
            auto &op = ops[i];
            if (op.kind == History) {
                history(net, i);
                i += 3*taps - 1;
            } else if (op.kind == Concat) {
                // ESP-DL's Concat and trailing state slices cache fixed
                // offsets. Carry the last eight rows into the next window.
                auto *dest = op.out->get_element_ptr<int16_t>();
                std::memcpy(dest, op.a->data, taps * channels * sizeof(int16_t));
                std::memcpy(dest + taps * channels, op.b->data, steps * channels * sizeof(int16_t));
                std::memcpy(op.a->data, dest + steps * channels, taps * channels * sizeof(int16_t));
            } else if (op.kind == Matrix) {
                project(net, i, steps);
            } else {
                net.run(nodes, i);
            }
        }
        auto *result = ops[last].out->get_element_ptr<int16_t>();
        in->data = original;
        resize(in, rows);
        for (int i = first; i <= last; ++i) {
            Op &op = ops[i];
            op.out->data = op.saved;
            resize(op.out, op.kind == Concat ? rows + taps : rows);
        }
        return result;
    }
    void run(dl::Model &net, int steps) {
        for (int i = 0; i < nodes; ++i) {
            if (ops[i].kind == History) {
                history(net, i);
                i += 3*taps - 1;
            } else if (ops[i].kind == Matrix || (steps < rows && ops[i].kind == Norm)) {
                project(net, i, steps);
            } else {
                net.run(nodes, i);
            }
        }
    }
};
} // namespace ralomi
