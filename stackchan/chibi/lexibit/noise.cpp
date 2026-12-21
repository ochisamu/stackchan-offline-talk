// Generate the fixed-seed math lookup table with ailog's unmodified RNG.
// There is no speech or text input to this tool.
#include "../student/synth.cpp"
#include <cstdio>
int main() {
    chibi::synthInit();
    float samples[chibi::MaxFrames * chibi::Hop];
    chibi::white(chibi::MaxFrames * chibi::Hop, samples);
    return std::fwrite(samples, 1, sizeof(samples), stdout) == sizeof(samples) ? 0 : 1;
}
