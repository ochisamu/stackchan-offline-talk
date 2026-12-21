// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "dl_model_base.hpp"
#include "esp_heap_caps.h"
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace ralomi {
// Specific to the pinned W16A16 stream100 graph and ESP-DL 3.3.13.
// One ESP-DL stage per node, in the same topological order as Model::run().
class StreamPlan {
    using Tensor = dl::TensorBase;
    static constexpr int nodes = 293, rows = 25, width = 320, taps = 8, channels = 216;
    enum Kind { Other, Matrix, Norm, Slice, Mul, Add, History };
    struct Op {
        Kind kind = Other;
        Tensor *a = nullptr, *b = nullptr, *out = nullptr;
    };
    std::vector<Op> ops;
    using Buffer = std::unique_ptr<int16_t, decltype(&std::free)>;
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

    void project(dl::Model &net, int i, int steps) {
        const auto &op = ops[i];
        const int in = op.a->shape.back(), out = op.out->shape.back();
        if (steps < rows) {
            op.a->set_shape({1, steps, in});
            op.out->set_shape({1, steps, out});
        }
        // Keep repeatedly accessed activations in SRAM. Weights stay in flash.
        if (op.kind == Matrix) {
            std::memcpy(x.get(), op.a->get_element_ptr(), steps * in * sizeof(int16_t));
            op.a->cache = x.get();
            op.out->cache = y.get();
        }
        net.run(nodes, i);
        if (op.kind == Matrix) {
            op.a->cache = op.out->cache = nullptr;
            std::memcpy(op.out->get_element_ptr(), y.get(), steps * out * sizeof(int16_t));
        }
        if (steps < rows) {
            op.a->set_shape({1, rows, in});
            op.out->set_shape({1, rows, out});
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
            else continue;
            std::vector<std::string> in, out;
            f->get_operation_inputs_and_outputs(order[i], in, out);
            if (in.empty() || out.empty() || (op.kind == Add && in.size() < 2)) {
                f->clear_map();
                return false;
            }
            op.a = net.get_intermediate(in[0]);
            op.out = net.get_intermediate(out[0]);
            if (op.kind == Add) op.b = net.get_intermediate(in[1]);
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
        for (auto *buf : {&x, &y}) {
            buf->reset(static_cast<int16_t *>(heap_caps_aligned_alloc(
                16, rows * width * sizeof(int16_t), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)));
            if (!*buf) return false;
        }
        return true;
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
