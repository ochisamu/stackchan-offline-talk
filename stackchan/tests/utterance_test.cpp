// Host regression for turn timing, retained ASR context and stereo/DC handling.
// Pass the prepared testaudio blob (uint32 sample count, followed by mono float32 at 16 kHz).
#include "../main/utterance.hpp"
#include "../main/asr_input.hpp"
#include "../main/asr_edges.hpp"
#include <cstring>
#include <array>
#include <cassert>
#include <cstdio>
#include <vector>

using Frame = std::array<int16_t, Utterance::samples * 2>;

int main(int argc, char **argv) {
    assert(argc == 2);

    // A 3.2 s prefix may still fit the 2.5 s student after trimming.
    // A further frame must never fit, even with silence at both edges.
    {
        constexpr int frame = Utterance::samples;
        static_assert(AsrSpan::frame == frame);
        for (int extra : {0, 1}) {
            std::vector<float> pcm((160 + extra) * frame, 0.f);
            pcm[80 * frame] = .25f;
            const auto span = asrSpan(pcm.data(), int(pcm.size()));
            assert(span.data == pcm.data() + 20 * frame);
            assert(span.samples == 40000 + extra * frame);
            assert(int(pcm.size()) - span.samples == AsrSpan::maxTrim);
            pcm.front() = pcm.back() = .25f;
            assert(asrSpan(pcm.data(), int(pcm.size())).samples == int(pcm.size()));
        }
    }
#ifdef K151_ENC_PREVIEW
    // Quiet extensions must keep the conditioned prefix stable, even
    // when the mean drifts. A louder ending must still change the gain.
    {
        constexpr int early = 48000, full = 64000;
        std::vector<int16_t> stereo(2*full);
        std::vector<float> prefix(early), extended(full);
        for (int i=0; i<full; ++i) {
            int sample = i<early ? 43+(i%2 ? -500 : 500) : 60;
            stereo[2*i] = stereo[2*i+1] = int16_t(sample);
        }
        conditionForAsr(stereo.data(), early, prefix.data());
        conditionForAsr(stereo.data(), full, extended.data());
        assert(!std::memcmp(prefix.data(), extended.data(), early*sizeof(float)));
        for (int i=early; i<full; ++i)
            stereo[2*i] = stereo[2*i+1] = int16_t(i%2 ? -5000 : 5000);
        conditionForAsr(stereo.data(), full, extended.data());
        assert(std::abs(extended[0]) < .2f*std::abs(prefix[0]));
    }
#endif
    FILE *file = std::fopen(argv[1], "rb");
    assert(file);
    uint32_t size = 0;
    assert(std::fread(&size, sizeof(size), 1, file) == 1 && size == 80000);
    std::vector<float> fixture(size);
    assert(std::fread(fixture.data(), sizeof(float), size, file) == size);
    std::fclose(file);

    auto frame = [&](int index) {
        Frame data{};
        for (int i = 0; i < Utterance::samples; ++i) {
            data[2*i] = 1234;  // Disconnected channel with DC bias.
            data[2*i + 1] = int16_t(std::lround(32767 * fixture[index * Utterance::samples + i]));
        }
        return data;
    };
    // Shift the fixture through every block alignment. A queued block
    // must finish exactly at the usable tail, even after an earlier pause.
    for (int offset = 0; offset < 12; ++offset) {
        Utterance vad;
        assert(vad.init());
        MicSchedule schedule;
        std::vector<int16_t> input;
        auto append = [&](int i) {
            Frame samples = frame(i);
            input.insert(input.end(), samples.begin(), samples.end());
        };
        for (int i=0; i<offset+4; ++i) append(i%15);
        for (int i=147; i<220; ++i) {
            if (i == 185 && offset >= 6)
                for (int j=0; j<26; ++j) append(j%15);
            append(i);
        }
        for (int i=0; i<65; ++i) append(i%15);
        vad.calibrate(input.data(), MicSchedule::blockFrames);
        int published = -1, pos = 0;
        auto result = Utterance::Result::More;
        while (result == Utterance::Result::More) {
            assert(pos == schedule.begin);
            assert(schedule.end - pos >= 3 && schedule.end - pos <= 5);
            assert(size_t(schedule.end * 640) <= input.size());
            for (; pos < schedule.end && result == Utterance::Result::More; ++pos)
                result = vad.push(input.data() + pos * 640);
            if (vad.tailReady() && published != vad.endSample()) {
                published = vad.endSample();
                assert(published == pos * Utterance::samples);
            }
            schedule.advance(vad);
        }
        assert(result == Utterance::Result::End && published == vad.endSample());
        const int count = published - vad.firstSample();
        const auto *clip = input.data() + 2 * vad.firstSample();
        std::vector<AsrFrame> measured(count / Utterance::samples);
        for (size_t j=0; j<measured.size(); ++j)
            measured[j].measure(clip + 2*j*Utterance::samples, Utterance::samples);
        std::vector<float> a(count), b(count);
        conditionForAsr(clip, count, a.data());
        conditionForAsr(clip, count, b.data(), measured.data());
        assert(!std::memcmp(a.data(), b.data(), count * sizeof(float)));
    }
    auto check = [&](int wait, int gap, int repetitions, Utterance::Result expected, int lowMs, int highMs, int speechBegin = 147) {
        Utterance vad;
        assert(vad.init());
        std::vector<Frame> input;
        auto room = [&](int n) {
            for (int i = 0; i < n; ++i) input.push_back(frame(i % 15));
        };
        room(wait);
        for (int repeat = 0; repeat < repetitions; ++repeat) {
            // Known speech region of "きょーわつかれました".
            for (int i = speechBegin; i < 220; ++i) {
                if (i == 185) room(gap);
                input.push_back(frame(i));
            }
        }
        room(60);
        // The live path calibrates on the same four frames it keeps for ASR.
        std::array<int16_t, 4 * Utterance::samples * 2> prefix;
        for (int i = 0; i < 4; ++i)
            std::copy(input[i].begin(), input[i].end(), prefix.begin() + i * input[i].size());
        vad.calibrate(prefix.data(), 4);
        int candidate = -1;
        for (const auto &data : input) {
            auto result = vad.push(data.data());
            if (vad.tailReady() && candidate < 0) candidate = vad.endSample();
            if (result == Utterance::Result::More) continue;
            if (result == Utterance::Result::Silence) assert(candidate == -1);
            if (result == Utterance::Result::End) {
                assert(candidate >= 0 && vad.tailReady());
                if (gap == 0) assert(candidate == vad.endSample());
                if (gap == 26) assert(candidate < vad.endSample());
            }
            assert(result == expected && vad.analyzedMs() >= lowMs && vad.analyzedMs() <= highMs);
            if (result != Utterance::Result::Silence) {
                assert(vad.endSample() > vad.firstSample());
                if (wait <= 8) {
                    assert(vad.firstSample() == 0);
                    assert(vad.padSamples() > 0);
                }
            }
            return;
        }
        assert(false && "no endpoint");
    };
    check(200, 0, 0, Utterance::Result::Silence, 4000, 4000);
    check(0, 0, 1, Utterance::Result::End, 1500, 2400);
    check(0, 0, 1, Utterance::Result::End, 1300, 2300, 157);  // Already voiced during calibration.
    check(4, 0, 1, Utterance::Result::End, 1500, 2500);  // Speech at the ready cue.
    check(12, 15, 1, Utterance::Result::End, 2100, 2800);
    // A 520 ms mid-sentence pause creates a candidate but does not end
    // the turn. The old candidate may never be used for the longer clip.
    check(12, 26, 1, Utterance::Result::End, 2100, 3100);
    check(184, 0, 1, Utterance::Result::End, 5100, 6050);
    check(0, 0, 8, Utterance::Result::Limit, 10000, 10600);
    // An earlier pause earns grace only while the new prefix is being
    // decoded. The extra silence must not become part of the ASR clip.
    auto pauseTest = [&](int gap, int busyUntil, int resumeAfter) {
        Utterance vad;
        assert(vad.init());
        auto push = [&](int index, bool busy = true) {
            return vad.push(frame(index).data(), busy);
        };
        for (int i = 147; i < 220; ++i) {
            if (i == 185) for (int j = 0; j < gap; ++j)
                assert(push(j % 15) == Utterance::Result::More);
            assert(push(i) == Utterance::Result::More);
        }
        for (int i = 0; i < 65; ++i) {
            if (i == resumeAfter) {
                const int previous = vad.endSample();
                for (int j = 157; j < 185; ++j)
                    assert(push(j) == Utterance::Result::More);
                assert(vad.endSample() > previous);
                assert(!vad.tailReady());
                return -1;
            }
            if (push(i % 15, i < busyUntil) == Utterance::Result::End)
                return i;
        }
        assert(false);
        return -2;
    };
#ifdef K151_ENC_PREVIEW
    const int first = pauseTest(0, 0, -1);
    assert(pauseTest(0, 65, -1) == first + 8);
    assert(pauseTest(0, first + 2, -1) == first + 2);
    assert(pauseTest(0, 65, first + 3) == -1);
#else
    assert(pauseTest(0, 0, -1) == pauseTest(0, 65, -1));
#endif
    const int usual = pauseTest(26, 0, -1);
    const int extended = pauseTest(26, 65, -1);
    assert(extended >= usual + 6 && extended <= usual + Utterance::maxGraceFrames);
    assert(pauseTest(26, usual + 3, -1) == usual + 3);
    assert(pauseTest(26, 65, usual + 3) == -1);
}
