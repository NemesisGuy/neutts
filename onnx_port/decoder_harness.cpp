// Decoder-only native reference harness for the ONNX port verification.
//
// Reads latents (float32, frames x 512, raw binary) -> runs the native
// minidec Decoder (latent_in + decode_cpu) -> writes:
///   <out>.wav.f32   audio samples (float32, mono 24 kHz)
//   <out>.inp.f32   latent_in output (frames x 512) for torch comparison
//
// Build: added as a CMake target in the fork (see onnx_port/CMakeLists
// snippet in ONNX_PORT_SPIKE.md). Links neutts_engine only — no text
// frontend, no backbone, no CoreML.

#include "neurun/backend.h"
#include "neurun/gguf_file.h"
#include "minitts/minidec.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

bool read_f32_file(const char * path, std::vector<float> & out) {
    FILE * f = std::fopen(path, "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n <= 0 || (n % (long) sizeof(float)) != 0) { std::fclose(f); return false; }
    out.resize((size_t) n / sizeof(float));
    bool ok = std::fread(out.data(), sizeof(float), out.size(), f) == out.size();
    std::fclose(f);
    return ok;
}

bool write_f32_file(const char * path, const float * data, size_t n) {
    FILE * f = std::fopen(path, "wb");
    if (!f) return false;
    bool ok = std::fwrite(data, sizeof(float), n, f) == n;
    std::fclose(f);
    return ok;
}

}  // namespace

int main(int argc, char ** argv) {
    // argv: decoder.gguf latents.bin out_prefix [threads]
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s decoder.gguf latents.f32 out_prefix [threads]\n", argv[0]);
        return 2;
    }
    const char * gguf_path = argv[1];
    const char * latents_path = argv[2];
    const char * out_prefix = argv[3];
    int threads = argc > 4 ? std::atoi(argv[4]) : 0;

    std::vector<float> y;
    if (!read_f32_file(latents_path, y) || y.empty() || (y.size() % 512) != 0) {
        std::fprintf(stderr, "bad latents file: %s\n", latents_path);
        return 3;
    }
    const int frames = (int) (y.size() / 512);

    neurun::Compute compute(threads);
    minitts::Decoder dec(neurun::GgufFile::from_file(gguf_path));

    std::vector<float> z((size_t) frames * 512, 0.0f);
    std::vector<float> in((size_t) frames * 512, 0.0f);
    dec.latent_in(compute, y.data(), frames, z.data(), in.data());

    minitts::Decoder::State st;
    dec.reset(st);
    std::vector<float> audio((size_t) frames * dec.samples_per_frame(), 0.0f);
    dec.decode_cpu(compute, st, in.data(), frames, audio.data(), 0);

    char path[1024];
    std::snprintf(path, sizeof path, "%s.audio.f32", out_prefix);
    if (!write_f32_file(path, audio.data(), audio.size())) {
        std::fprintf(stderr, "cannot write %s\n", path);
        return 4;
    }
    std::snprintf(path, sizeof path, "%s.inp.f32", out_prefix);
    if (!write_f32_file(path, in.data(), in.size())) {
        std::fprintf(stderr, "cannot write %s\n", path);
        return 4;
    }
    std::snprintf(path, sizeof path, "%s.z.f32", out_prefix);
    if (!write_f32_file(path, z.data(), z.size())) {
        std::fprintf(stderr, "cannot write %s\n", path);
        return 4;
    }
    {
        // Transformer-only dump (bisect torch-vs-native): run from reset state.
        minitts::Decoder::State st2;
        dec.reset(st2);
        // xout is [dim=512, 2*frames] in ggml column-major (ne0=dim).
        std::vector<float> xout((size_t) frames * 2 * 512, 0.0f);
        dec.transformer_debug(compute, st2, in.data(), frames, xout.data());
        std::snprintf(path, sizeof path, "%s.tf.f32", out_prefix);
        if (!write_f32_file(path, xout.data(), xout.size())) {
            std::fprintf(stderr, "cannot write %s\n", path);
            return 4;
        }
        // Pre-transformer dump: inp proj + x2 overlap-add only.
        // Buffer layout: [512, 2*frames] overlap output, then [512, frames]
        // pre-overlap projection (fork debug append).
        std::vector<float> xin((size_t) frames * 2 * 512 + (size_t) frames * 512, 0.0f);
        dec.input_upsample_debug(compute, in.data(), frames, xin.data(), 0);
        std::snprintf(path, sizeof path, "%s.xin.f32", out_prefix);
        if (!write_f32_file(path, xin.data(), xin.size())) {
            std::fprintf(stderr, "cannot write %s\n", path);
            return 4;
        }
    }
    std::printf("frames=%d samples=%zu sr=%d\n", frames, audio.size(), dec.sample_rate());
    return 0;
}
