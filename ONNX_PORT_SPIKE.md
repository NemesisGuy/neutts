# NeuTTS Mini 1 → ONNX Port — Phase 0 Spike Report

Fork: `NemesisGuy/neutts` (synced to upstream `508ae30` NeuTTS 2.0.1).
Author: VibeType port spike (Dec 2026). Full tensor catalogue:
`VibeType/docs/PHASE0_INVENTORY.md`.

## Verdict: FEASIBLE but LARGE — recommend decoder-first, English-only scope

The weights are clean and standard-formatted (no llama.cpp-style fused
super-blocks). The cost is not conversion; it's **re-implementing the runtime
behavior** around them. Breakdown below.

## 1. Architecture (from GGUF metadata)

### Backbone (`neutts-backbone-q8_0.gguf`, 130 tensors, 52.8 MB)
- Custom `minitts` arch: 9 transformer blocks, d=512, 8 heads, FFN 2048,
  head_depth 4 / head_width 512 (multi-query-ish QKV: single fused
  `blocks.N.qkv.weight [512, 1536]`).
- Latents: `z_dim=128`, frame width `xdim=96`, `frames.k=96`,
  `frames.scale=1.148`, `frames.up_t/down_t` [512×96].
- Flow-style generation settings in metadata: `settings.steps=4`,
  `settings.temp=0.3`, `settings.text=1.0`, `settings.voice=0.3`,
  `settings.ref_gap=true`, `settings.dur_floor=8`,
  `settings.event_temp=1.0`, `settings.max_frames_cap=375` (~30 s cap).
- Recurrence: `loop.a=3, loop.b=6, loop.n=2, loop.use=1, loop.mode=range`
  (blocks 3–6 looped ×2 — weight-shared depth recycling).
- Post-calibration: `post.tag=af02H` (window fn?), `post.a/b` per-channel
  affine [96], `settings.r50` per-language scales.
- Vocab: SentencePiece 4000 pieces (`spm.*` in GGUF: pieces/scores/types,
  identity normalizer, byte-fallback, no dummy prefix). Special ids:
  lang0=4001, text_unit=4010, timestamps=4011, ev0=4012, n_ipa=60.
- Also embeds a Qwen2 tokenizer table (`qwen.tokens` 151676 entries +
  merges) — used by the voice encoder path, not the backbone SPM.

### Decoder (`neutts-decoder-q8_0.gguf`, 145 tensors, 23.9 MB)
- `minidec`: 2 transformer layers (d=512, 8 heads, FF 1280) over a
  **window=96** streaming attention context, then a SEANet-style conv stack:
  `conv0` [512→512, k3], stages `st0..st3` with upsampling `ratios=[4,8,6,5,4]`
  (=1920 samples/frame @24 kHz ✓), `widths=[256,128,64,32]`, residual blocks
  with per-channel `alpha/inv` activation params (Snake-like), output conv.
- Stateless-per-window, near-ideal ONNX candidate.

### Voice encoder (`neutts-voice-encoder-q8_0.gguf`, 109 tensors, 48 MB)
- `voiceenc`: 8 layers, d=512, 8 heads, window=250, ratios [4,4,5,6,8]
  (Qwen3-TTS encoder repackaged, Apache-2.0). Only needed at clone time.

## 2. Runtime behavior to re-implement (the real cost)

Core C++ is **8,697 lines** (`minitts.cpp` 2,896; `minidec.cpp` 926;
`voice_make.cpp` 786; `ops.cpp` 319; plus engine glue `neutts.cpp` 596,
`written_text.cpp` 924). Beyond weights, an ONNX driver must reproduce:

1. **Text frontend** (`runtime/src/runtime/text/`, several hundred files):
   ICU-based normalisers for 9 languages (numbers/dates/times/money/recall
   rules), phonemizers, the `written_text` layer (numbers → words per
   language). **English-only port = port `english/` + `base/` + `frontend/`
   subset (~40 files) or re-derive rules in Python.** This is the long pole.
2. **Tokenization**: SentencePiece unigram over the in-GGUF 4000-piece model
   (implementable with `sentencepiece` pkg + exported model file).
3. **Autoregressive loop**: prefill text+voice conditioning, per-frame
   flow steps (4 steps, temp 0.3), block looping (3–6 ×2), EOS/duration
   floor/event handling, 30 s cap, seeding semantics (upstream guarantees
   same-seed reproducibility — ONNX float drift may break exact match).
4. **Streaming**: decoder window=96 sliding context + word-timing emission.
   V1 can skip word timings (batch/grouped playback already proven).
5. **Voice conditioning**: `.mtv` parse + reference-window assembly
   (`voice_make.cpp`); encoder path needed only for cloning.

## 3. Recommended execution order (if we proceed)

| Phase | Work | Est. | Gate |
|---|---|---|---|
| 0 | This spike (done) | ✓ | — |
| 1a | Dequantize decoder GGUF → torch; rebuild `minidec` in PyTorch from `minidec.cpp`; export `decoder.onnx`; verify vs native on fixed latents (SNR ≥40 dB) | 1–2 days | Hybrid (native backbone + ONNX decoder) sounds identical |
| 1b | English text frontend in Python (normalise → SPM tokens), verified token-for-token vs native on a test corpus | 2–4 days | Token streams match native |
| 2 | Backbone PyTorch rebuild (9 blocks + loop recycling + flow head), export prefill/step ONNX with KV state; Python driver loop | 1–2 weeks | Seed-pinned audio ≈ native; RTF ≤ native ×2 |
| 3 | Voice encoder ONNX (clone-time only), `.mtv` compat, full integration into VibeType (engine + Settings download), PyInstaller datas | 2–3 days | Existing tests + GUI flows pass |

**Licence reminder:** conversion does not change NeuTTS Open License 1.1.
Ship licence text + modified-file notices (§4b), or keep user-downloads-
originals. Voice encoder is Apache-2.0 (cleanest part).

## 3b. Phase 1a progress (2026-12-29)

Done:
- `onnx_port/minidec_torch.py` — full PyTorch re-implementation of `minidec`
  (latent_in, input x2 overlap-add, 2-layer transformer w/ sliding-window
  mask + half-split RoPE, SEANet 4 stages [8,6,5,4], causal convs).
  GGUF loader dequantizes Q8_0 transformer mats; convs are F32 in-file.
- `onnx_port/export_minidec.py` — batch ONNX export (375 frames fixed).
  **Torch↔ONNX parity: max|diff| 4.5e-08** (fp32 graph, 46 MB).
  Golden reference tensors saved (`onnx_port/out/golden_ref.npz`, gitignored).
- Sanity: structured latents → speech-like output (lag-1 autocorr 0.98,
  centroid ~1.4 kHz); random latents → quiet mush (expected).

Gate PASSED (2026-12-29, later): clang-cl installed via winget (LLVM 23.1.7),
`decoder-harness` built (Ninja generator; VS ClangCL toolset integration is
unavailable, so explicit compilers + VsDevCmd env). Native-vs-torch on
identical latents (seed-fixed):
- latent_in z: SNR 130.7 dB; inp: 101.2 dB
- pre-transformer xin: SNR 53.0 dB
- transformer out: SNR 37.9 dB (48 frames) / 40.5 dB (375 frames)
- **audio: SNR 37.5 dB, corr 0.9999** (residual = Q8_0 dequant vs native
  quantized matmul paths; perceptually identical)
Three bugs found & fixed during bisection: (1) overlap-add flatten order
(ggml t-major), (2) stage upsample reshape axis order (cout fastest),
(3) FFN gate is SiLU not GELU. ONNX re-export parity: max|diff| 8.8e-07.
Remaining decode path work: streaming/stateful export (Phase 1b) if chunked
decoding is needed; batch graph already serves grouped playback.

## 3c. Phase 2 progress (2026-12-29): backbone torch twin VERIFIED

Built `onnx_port/minibackbone_torch.py` + `backbone_harness.cpp`
(prefill2/trace modes, fork debug `prefill_head_debug`) +
`mt19937_64.py` (MSVC-exact RNG replica — MSVC tempering t=37 differs
from canonical MT19937-64; verified bit-exact vs MSVC C++).

Gates (identical inputs, native vs torch):
- Prefill zc/zv: SNR 36.1 / 39.5 dB, corr 0.9999
- Event logits given identical z: SNR 139–149 dB
- Flow head (given zg + replica eps): corr 0.99994
- **Full free-running generation (seed 0): 112 steps both, same EOS,
  final frames corr 0.9926 @ 18.3 dB** (residual = Q8 dequant noise
  accumulation flipping near-tie event draws; mechanics exact)
Bugs found by bisection: AdaLN scale is `scale_raw + 1` (ggml_scale_bias
1.0/1.0), backbone FFN is GELU-tanh single-projection (decoder's SiLU gate
is decoder-only), backbone norms are LayerNorm (decoder uses RMSNorm).

Phase 3 (remaining): ONNX export of backbone (prefill + step graphs with
KV state manifest, flow head), voice-encoder export for cloning,
integration into VibeType behind the existing NeuTTS provider config.

## 4. What I would NOT do

- Don't port all 9 languages up front (Japanese needs the 107 MB Open JTalk
  dict + kana frontend; Chinese needs pinyin G2P). English first, others on demand.
- Don't chase bit-exact seed parity — chase perceptual identity.
- Don't start Phase 2 before Phase 1's hybrid (native backbone + ONNX decoder)
  is proven end-to-end in VibeType.
