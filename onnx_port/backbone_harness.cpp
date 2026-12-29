// Backbone-only native reference harness for ONNX port verification.
//
// Modes:
//   prefill <backbone.gguf> <voice.mtv> <voice_transcript> <lang> <norm_text> <out_prefix>
//       Runs Generator prefill (branches c/v — text=1.0 so no t branch) and
//       dumps zc/zv (128 floats each) + the prompt text ids used.
//   trace <backbone.gguf> <voice.mtv> <voice_transcript> <lang> <norm_text> <out_prefix> <seed>
//       Full generate(trace=true) with NativeDraws(seed); dumps per-step
//       zc/zv/zg/lg/lc/x + final stream/x for torch comparison.
//
// norm_text is pre-normalised (whitespace units) — the verifier passes the
// oracle output of neutts_normalise. Voice transcript is the .mtv's text.

#include "neurun/backend.h"
#include "neurun/gguf_file.h"
#include "minitts/minitts.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

bool write_f32(const char * path, const float * data, size_t n) {
    FILE * f = std::fopen(path, "wb");
    if (!f) return false;
    bool ok = std::fwrite(data, sizeof(float), n, f) == n;
    std::fclose(f);
    return ok;
}

bool write_i32(const char * path, const int32_t * data, size_t n) {
    FILE * f = std::fopen(path, "wb");
    if (!f) return false;
    bool ok = std::fwrite(data, sizeof(int32_t), n, f) == n;
    std::fclose(f);
    return ok;
}

std::vector<std::string> split_ws(const char * s) {
    std::vector<std::string> out;
    std::string cur;
    for (const char * p = s; *p; ++p) {
        if (*p == ' ' || *p == '\t' || *p == '\n') {
            if (!cur.empty()) { out.push_back(cur); cur.clear(); }
        } else cur += *p;
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 8) {
        std::fprintf(stderr,
            "usage: %s <prefill|trace> backbone.gguf voice.mtv transcript lang norm_text out_prefix [seed]\n",
            argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    const char * backbone_path = argv[2];
    const char * voice_path = argv[3];
    const char * transcript = argv[4];
    const char * lang = argv[5];
    const char * norm_text = argv[6];
    const char * out_prefix = argv[7];
    uint64_t seed = argc > 8 ? std::strtoull(argv[8], nullptr, 10) : 0;

    minitts::Model model(neurun::GgufFile::from_file(backbone_path));
    minitts::Generator gen(model, 4);
    minitts::Voice voice = minitts::load_voice(voice_path);
    gen.prepare(voice);

    const auto voice_units = split_ws(transcript);
    const auto target_units = split_ws(norm_text);
    minitts::Prompt prompt = minitts::make_prompt(model, lang, voice_units, norm_text, target_units);

    char path[1024];
    if (mode == "prefill") {
        // Replicate run()'s prefill head construction (CPU path, no ref-gap):
        // branches c (head_c + voice stream) and v (head_v + voice stream).
        // We cannot call run() partially, so instead: full generate with
        // trace=true and read step-0 zc/zv/zg from the trace (prefill outputs).
        minitts::NativeDraws draws(seed);
        minitts::Result res = gen.generate(prompt, voice, draws, true);
        if (!res.trace.empty()) {
            const auto & t0 = res.trace[0];
            std::snprintf(path, sizeof path, "%s.zc.f32", out_prefix);
            write_f32(path, t0.zc.data(), t0.zc.size());
            std::snprintf(path, sizeof path, "%s.zv.f32", out_prefix);
            write_f32(path, t0.zv.data(), t0.zv.size());
            std::snprintf(path, sizeof path, "%s.zg.f32", out_prefix);
            write_f32(path, t0.zg.data(), t0.zg.size());
        }
        std::snprintf(path, sizeof path, "%s.stream.i32", out_prefix);
        write_i32(path, res.stream.data(), res.stream.size());
        std::snprintf(path, sizeof path, "%s.x.f32", out_prefix);
        write_f32(path, res.x.data(), res.x.size());
        std::printf("prefill+gen frames=%d eos=%d stream=%zu x=%zu trace=%zu\n",
                    res.frames, (int) res.eos, res.stream.size(), res.x.size(), res.trace.size());
        return 0;
    }
    if (mode == "prefill2") {
        // Debug head only: zc/zv after prefill up to ref-gap split.
        int e = -2;
        auto pr = gen.prefill_head_debug(prompt, voice, &e);
        std::snprintf(path, sizeof path, "%s.zc.f32", out_prefix);
        write_f32(path, pr.first.data(), pr.first.size());
        std::snprintf(path, sizeof path, "%s.zv.f32", out_prefix);
        write_f32(path, pr.second.data(), pr.second.size());
        std::snprintf(path, sizeof path, "%s.meta.i32", out_prefix);
        const int32_t meta[3] = {e, (int32_t) prompt.text.size(), (int32_t) voice.stream.size()};
        write_i32(path, meta, 3);
        std::printf("prefill2 e=%d text_ids=%zu voice_stream=%zu\n", e, prompt.text.size(), voice.stream.size());
        return 0;
    }
    if (mode == "trace") {
        minitts::NativeDraws draws(seed);
        minitts::Result res = gen.generate(prompt, voice, draws, true);
        std::snprintf(path, sizeof path, "%s.stream.i32", out_prefix);
        write_i32(path, res.stream.data(), res.stream.size());
        std::snprintf(path, sizeof path, "%s.x.f32", out_prefix);
        write_f32(path, res.x.data(), res.x.size());
        // Per-step dumps concatenated: zc, zv, zg, lg, lc, x, flow_v
        auto dump_steps = [&](const char * suffix, auto getter) {
            std::vector<float> all;
            for (const auto & st : res.trace) {
                const auto & v = getter(st);
                all.insert(all.end(), v.begin(), v.end());
            }
            std::snprintf(path, sizeof path, "%s.%s.f32", out_prefix, suffix);
            write_f32(path, all.data(), all.size());
        };
        dump_steps("zc", [](const minitts::StepTrace & s) { return s.zc; });
        dump_steps("zv", [](const minitts::StepTrace & s) { return s.zv; });
        dump_steps("zg", [](const minitts::StepTrace & s) { return s.zg; });
        dump_steps("lg", [](const minitts::StepTrace & s) { return s.lg; });
        dump_steps("lc", [](const minitts::StepTrace & s) { return s.lc; });
        dump_steps("stepx", [](const minitts::StepTrace & s) { return s.x; });
        dump_steps("flow_v", [](const minitts::StepTrace & s) { return s.flow_v; });
        std::printf("trace steps=%zu frames=%d eos=%d violations=%zu\n",
                    res.trace.size(), res.frames, (int) res.eos, res.violations.size());
        return 0;
    }
    std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 3;
}
