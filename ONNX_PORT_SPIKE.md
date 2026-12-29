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

## 4. What I would NOT do

- Don't port all 9 languages up front (Japanese needs the 107 MB Open JTalk
  dict + kana frontend; Chinese needs pinyin G2P). English first, others on demand.
- Don't chase bit-exact seed parity — chase perceptual identity.
- Don't start Phase 2 before Phase 1's hybrid (native backbone + ONNX decoder)
  is proven end-to-end in VibeType.
