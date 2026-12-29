// Voice-encoder-only native reference: PCM file -> y latents dump.
// Usage: encoder-harness <encoder.gguf> <pcm.f32> <out_prefix> [threads]
#include "neurun/backend.h"
#include "neurun/gguf_file.h"
#include "minitts/voice_encoder.h"

#include <cstdio>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s encoder.gguf pcm.f32 out_prefix [threads]\n", argv[0]);
        return 2;
    }
    FILE * f = std::fopen(argv[2], "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[2]); return 3; }
    std::fseek(f, 0, SEEK_END);
    long nbytes = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<float> pcm((size_t) nbytes / sizeof(float));
    if (std::fread(pcm.data(), sizeof(float), pcm.size(), f) != pcm.size()) {
        std::fprintf(stderr, "short read\n");
        return 3;
    }
    std::fclose(f);

    neurun::Compute compute(argc > 4 ? std::atoi(argv[4]) : 4);
    minitts::VoiceEncoder enc(neurun::GgufFile::from_file(argv[1]));
    std::vector<float> y = enc.encode(compute, pcm.data(), pcm.size());

    char path[1024];
    std::snprintf(path, sizeof path, "%s.y.f32", argv[3]);
    FILE * o = std::fopen(path, "wb");
    if (!o) return 4;
    std::fwrite(y.data(), sizeof(float), y.size(), o);
    std::fclose(o);
    std::printf("frames=%zu spf=%d sr=%d\n", y.size() / 512, enc.samples_per_frame(), enc.sample_rate());
    return 0;
}
