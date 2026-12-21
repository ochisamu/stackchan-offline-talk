#pragma once
#include "mora_prior.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

// Prefix beam search carries separate CTC masses for paths ending in blank
// and in a mora. Token IDs fit in one byte for the ja-mora-v0 vocabulary.
class MoraBeam {
    static constexpr int width = 6, choices = 5;
    struct Path {
        std::string ids;
        float blank = 0, voice = 0;
    };
    struct Candidate {
        int parent, token;
        float blank, voice;
        float score() const { return blank + voice; }
    };
    std::array<Path, width> buffers[2];
    int current = 0;
    int active = 0;
    bool chat = false;

  public:
    void reset(bool conversational = false) {
        chat = conversational;
        current = 0;
        auto &paths = buffers[current];
        active = 1;
        paths[0].ids.clear();
        paths[0].blank = 1;
        paths[0].voice = 0;
    }
    const std::string &best() const { return buffers[current][0].ids; }
    void step(const int16_t *row, int count, float scale) {
        auto &paths = buffers[current];
        auto &next = buffers[1 - current];
        // Keep the five strongest non-blank emissions and always score blank.
        int ids[choices] = {}, used = 0;
        for (int i = 2; i < count; ++i) {
            if (used == choices && row[i] <= row[ids[used - 1]])
                continue;
            int k = std::min(used, choices - 1);
            while (k && row[i] > row[ids[k - 1]]) {
                ids[k] = ids[k - 1];
                --k;
            }
            ids[k] = i;
            used = std::min(used + 1, choices);
        }
        float blankLogit = std::max(row[0], row[1]);
        // Sharpen acoustic evidence on short clips before applying the
        // conversational prior. Keep the streaming decoder unchanged.
        const bool shortClip = chat && count == mora_prior::size;
        float high = std::max(blankLogit, float(row[ids[0]]));
        float factor = scale / (shortClip ? 1.2f : 1.6f);
        float blank = std::exp((blankLogit - high) * factor);
        float prob[choices];
        for (int k = 0; k < used; ++k)
            prob[k] = std::exp((row[ids[k]] - high) * factor);
        std::array<Candidate, width *(choices + 1)> candidates;
        int size = active;
        for (int i = 0; i < active; ++i)
            candidates[i] = {i, 0, (paths[i].blank + paths[i].voice) * blank, 0};
        for (int i = 0; i < active; ++i) {
            const auto &p = paths[i];
            const int prev = p.ids.size() < 2 ? 0 : static_cast<unsigned char>(p.ids[p.ids.size() - 2]);
            int last = p.ids.empty() ? 0 : static_cast<unsigned char>(p.ids.back());
            for (int k = 0; k < used; ++k) {
                int id = ids[k];
                float mass = p.blank + p.voice;
                if (id == last) {
                    candidates[i].voice += p.voice * prob[k];
                    mass = p.blank;
                }
                if (mass * prob[k] < 1e-9f)
                    continue;
                // Score only an extension, never a blank or a held CTC token.
                const float emissionBonus = count == mora_prior::size
                    ? mora_prior::bonus(prev, last, id) : 1.16183424f;
                float addition = mass * prob[k] * emissionBonus;
                if (shortClip && mora_prior::conversational(prev, last, id))
                    addition *= 1.5f;
                // An extension may coincide with an existing, unextended prefix.
                int j = 0;
                for (; j < active; ++j) {
                    const auto &other = paths[j].ids;
                    if (other.size() == p.ids.size() + 1 &&
                        static_cast<unsigned char>(other.back()) == id &&
                        !other.compare(0, p.ids.size(), p.ids))
                        break;
                }
                if (j < active)
                    candidates[j].voice += addition;
                else
                    candidates[size++] = {i, id, 0, addition};
            }
        }
        int keep = std::min(size, width);
        std::partial_sort(candidates.begin(), candidates.begin() + keep, candidates.begin() + size,
                          [](const Candidate &a, const Candidate &b) { return a.score() > b.score(); });
        float normalizer = candidates[0].score();
        for (int i = 0; i < keep; ++i) {
            auto &c = candidates[i];
            auto &p = next[i];
            p.ids = paths[c.parent].ids;
            if (c.token)
                p.ids.push_back(static_cast<char>(c.token));
            p.blank = c.blank / normalizer;
            p.voice = c.voice / normalizer;
        }
        current = 1 - current;
        active = keep;
    }
};

// Ralomi may emit just an elongation mark for sustained noise. A single
// spoken mora (for example え) is still a valid standalone response.
inline bool hasSpokenMora(const char *reading) {
    constexpr char elongation[] = "ー";
    constexpr size_t bytes = sizeof(elongation) - 1;
    while (std::strncmp(reading, elongation, bytes) == 0) reading += bytes;
    return *reading != 0;
}
