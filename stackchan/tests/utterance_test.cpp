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
    // Soft syllables following a strong opening retain their timing.
    // A stationary noise tail and a single click must stay untouched.
    {
        constexpr int frame = Utterance::samples;
        std::vector<float> pcm(96*frame, .002f);
        std::fill_n(pcm.begin() + 40*frame, 10*frame, .09f);
        pcm[65*frame] = .1f;
        auto original = pcm;
        assert(!recoverQuietEnd(pcm.data(), pcm.size()) && pcm == original);
        for (int t : {57,58,61,64,65,66,72,73})
            std::fill_n(pcm.begin()+t*frame, frame, .009f);
        original = pcm;
        auto tentative = original;
        int limit = 55*frame;
        assert(!recoverQuietEnd(tentative.data(), limit, &limit));
        assert(limit==51*frame && tentative==original);
        limit=62*frame;
        assert(!recoverQuietEnd(tentative.data(), limit, &limit));
        assert(limit==62*frame && tentative==original);
        limit=65*frame;
        assert(!recoverQuietEnd(tentative.data(), limit, &limit));
        assert(limit==0 && tentative==original);
        assert(!recoverQuietEnd(pcm.data(),65*frame) && pcm==original);
        limit=80*frame;
        assert(recoverQuietEnd(tentative.data(), limit, &limit));
        assert(limit==80*frame && tentative[61*frame]==3.f*original[61*frame]);
        assert(recoverQuietEnd(pcm.data(), pcm.size()));
        assert(std::equal(pcm.begin(),pcm.begin()+51*frame,original.begin()));
        assert(pcm[64*frame] == 3.f*original[64*frame]);
        assert(!recoverQuietEnd(pcm.data(),pcm.size()-1));
    }
    // A short opening, then 1.14 s of silence. A completed preview must
    // not finalize the first syllables while the speaker hesitates.
    for (bool busy : {false, true}) {
        Utterance vad;
        assert(vad.init());
        Frame blank{};
        vad.calibrate(blank.data(), 1);
        auto more = [&](const Frame &x) {
            assert(vad.push(x.data(), busy) == Utterance::Result::More);
        };
        for (int i=157; i<172; ++i) more(frame(i));
        assert(vad.started());
        for (int i=0; i<57; ++i) more(blank);
        assert(vad.tailReady() && !vad.pause().remove);
        const int prefix = vad.endSample();
        for (int i=172; i<220; ++i) more(frame(i));
        assert(vad.endSample() > prefix);
        const auto gap = vad.pause();
        assert(gap.remove >= 41 && gap.remove <= 57);
        const int n = vad.endSample();
        std::vector<float> audio(n);
        for (int i=0; i<n; ++i) audio[i] = float(i);
        assert(gap.compact(audio.data(), prefix) == prefix);
        const int kept = gap.compact(audio.data(), n);
        assert(kept == n - gap.remove*Utterance::samples);
        assert(audio[0] == 0 && audio[kept-1] == n-1);
        const int join = (gap.after-gap.remove) * Utterance::samples;
        assert(audio[join-1] == join-1 && audio[join] == gap.after*Utterance::samples);
    }
    // Very short turns must still release, even if a fan turns on.
    for (bool fan : {false,true}) {
        Utterance vad;
        assert(vad.init());
        Frame blank{};
        vad.calibrate(blank.data(),1);
        for (int i=157; i<172; ++i)
            assert(vad.push(frame(i).data()) == Utterance::Result::More);
        assert(vad.started());
        int ticks = 0;
        uint32_t rng=17;
        for (;ticks<95; ++ticks) {
            Frame room{};
            if (fan) {
                for (int j=0; j<Utterance::samples; ++j) {
                    rng=rng*1664525u+1013904223u;
                    room[2*j]=room[2*j+1]=int16_t(int(rng>>24)-128);
                }
            }
            if (vad.push(room.data())==Utterance::Result::End) break;
        }
        assert(ticks < 95);
        const int quietMs = vad.analyzedMs() - vad.endSample()/16 + Utterance::tailFrames*20;
        assert(quietMs == Utterance::shortSilenceFrames*20);
        assert(!vad.pause().remove);
    }
    // A quiet, stable pitched sound has few zero crossings. Even after
    // 400 ms it must not become the room noise reference.
    {
        Utterance vad;
        assert(vad.init());
        Frame blank{}, tone{};
        vad.calibrate(blank.data(), 1);
        for (int i=157; i<172; ++i)
            assert(vad.push(frame(i).data()) == Utterance::Result::More);
        for (int i=0; i<Utterance::samples; ++i)
            tone[2*i]=tone[2*i+1]=int16_t(120*std::sin(6.28318530718*i/80));
        for (int i=0; i<20; ++i)
            assert(vad.push(tone.data()) == Utterance::Result::More);
        assert(vad.noiseRms() < 16.f);
    }
    // Digital silence followed by quiet stationary noise must not end
    // the turn before the following speech reaches the detector.
    {
        Utterance vad;
        assert(vad.init());
        Frame blank{};
        vad.calibrate(blank.data(), 1);
        Frame room{};
        uint32_t rng=7;
        for (int i=0; i<80; ++i) {
            if (i>=20) {
                for (int j=0; j<Utterance::samples; ++j) {
                    rng=rng*1664525u+1013904223u;
                    room[2*j]=room[2*j+1]=int16_t(int(rng>>24)-128);
                }
            }
            assert(vad.push(room.data())==Utterance::Result::More);
        }
        assert(!vad.started());
        for (int i=147; i<220; ++i)
            assert(vad.push(frame(i).data())==Utterance::Result::More);
        assert(vad.started());
    }
#ifdef K151_ASR12
    // A noisier fan after a clear word, with a brief bump 500 ms later.
    // Do not feed the fan to ASR. Still accept speech after a long pause.
    for (bool resume : {false, true}) {
        Utterance vad;
        assert(vad.init());
        Frame room{};
        uint32_t rng = 431;
        auto noise = [&](int scale) {
            for (int j=0; j<Utterance::samples; ++j) {
                rng = rng*1664525u + 1013904223u;
                room[2*j] = room[2*j+1] = int16_t(scale * (int(rng>>24)-128));
            }
            return room;
        };
        auto spoken = [&](int i) {
            auto x = frame(i);
            for (int j=0; j<Utterance::samples; ++j)
                x[2*j] = x[2*j+1] = int16_t(3 * x[2*j+1]);
            return x;
        };
        vad.calibrate(noise(3).data(), 1);
        for (int i=0; i<20; ++i)
            assert(vad.push(noise(3).data()) == Utterance::Result::More);
        for (int i=157; i<185; ++i)
            assert(vad.push(spoken(i).data()) == Utterance::Result::More);
        assert(vad.started());
        int tail = 0;
        for (int i=0; i<75; ++i) {
            if (i == 49 && resume) {
                for (int j=157; j<185; ++j)
                    assert(vad.push(spoken(j).data()) == Utterance::Result::More);
                assert(vad.endSample() > tail && !vad.tailReady());
                break;
            }
            const auto result = vad.push(noise(i == 25 ? 8 : 4).data());
            if (i == 20) {
                assert(vad.tailReady());
                tail = vad.endSample();
            }
            if (i > 20) assert(vad.endSample() == tail);
            if (result == Utterance::Result::End) {
                assert(!resume && i >= 53);
                break;
            }
            assert(i < 74 && result == Utterance::Result::More);
        }
    }
#endif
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
        for (int i=0; i<90; ++i) append(i%15);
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
        room(85);
        // The live path calibrates on the same four frames it keeps for ASR.
        std::array<int16_t, 4 * Utterance::samples * 2> prefix;
        for (int i = 0; i < 4; ++i)
            std::copy(input[i].begin(), input[i].end(), prefix.begin() + i * input[i].size());
        vad.calibrate(prefix.data(), 4);
        int candidate = -1;
        int countdown = 0;
        assert(vad.remainingSeconds()==0);
        for (const auto &data : input) {
            auto result = vad.push(data.data());
            int seconds=vad.remainingSeconds();
            assert(seconds>=0 && seconds<=10);
            if (seconds>0 && seconds<=3) countdown |= 1<<seconds;
            if (result==Utterance::Result::Limit)
                assert(countdown==14 && seconds==0);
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
    check(0, 0, 1, Utterance::Result::End, 1940, 2840);
    check(0, 0, 1, Utterance::Result::End, 1740, 2740, 157);  // Already voiced during calibration.
    check(4, 0, 1, Utterance::Result::End, 1940, 2940);  // Speech at the ready cue.
    check(12, 15, 1, Utterance::Result::End, 2540, 3240);
    // A 520 ms mid-sentence pause creates a candidate but does not end
    // the turn. The old candidate may never be used for the longer clip.
    check(12, 26, 1, Utterance::Result::End, 2540, 3540);
    check(184, 0, 1, Utterance::Result::End, 5540, 6490);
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
        for (int i = 0; i < 90; ++i) {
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
    assert(pauseTest(0, 85, -1) == first + 8);
    assert(pauseTest(0, first + 2, -1) == first + 2);
    assert(pauseTest(0, 85, first + 3) == -1);
#else
    assert(pauseTest(0, 0, -1) == pauseTest(0, 85, -1));
#endif
    const int usual = pauseTest(26, 0, -1);
    const int extended = pauseTest(26, 85, -1);
    assert(extended >= usual + 6 && extended <= usual + Utterance::maxGraceFrames);
    assert(pauseTest(26, usual + 3, -1) == usual + 3);
    assert(pauseTest(26, 85, usual + 3) == -1);
}
