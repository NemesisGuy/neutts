"""Verify torch minidec vs native minidec on identical latents (SNR gate).

Generates deterministic test latents, runs:
  1. native decoder-harness.exe (C++ reference)
  2. torch MiniDec (onnx_port/minidec_torch.py)
compares latent_in outputs (z, inp) and final audio (SNR, max err, corr).

Usage:
    python verify_decoder.py --gguf <decoder.gguf> --harness <decoder-harness.exe>
                             [--frames 48] [--seed 0]
"""

import argparse
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minidec_torch import build_decoder  # noqa: E402


def snr_db(ref, test):
    ref = np.asarray(ref, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    err = ref - test
    sig = float(np.mean(ref ** 2))
    noise = float(np.mean(err ** 2))
    if noise <= 0:
        return float("inf")
    return 10.0 * np.log10(sig / noise)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--harness", required=True)
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    work = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
    os.makedirs(work, exist_ok=True)

    torch.manual_seed(args.seed)
    y = (torch.randn(args.frames, 512) * 0.5).numpy().astype(np.float32)
    lat_path = os.path.join(work, "test_latents.f32")
    y.tofile(lat_path)
    prefix = os.path.join(work, "native")

    print(f"running native harness: {args.harness} {args.gguf} {lat_path} {prefix} {args.threads}")
    proc = subprocess.run(
        [args.harness, args.gguf, lat_path, prefix, str(args.threads)],
        capture_output=True, text=True, timeout=600,
    )
    print(proc.stdout.strip())
    if proc.returncode != 0:
        print("STDERR:", proc.stderr[-2000:])
        raise SystemExit(f"harness failed: {proc.returncode}")

    native_audio = np.fromfile(prefix + ".audio.f32", dtype=np.float32)
    native_inp = np.fromfile(prefix + ".inp.f32", dtype=np.float32).reshape(args.frames, 512)
    native_z = np.fromfile(prefix + ".z.f32", dtype=np.float32).reshape(args.frames, 512)

    model = build_decoder(args.gguf)
    with torch.no_grad():
        audio, z, inp = model(torch.from_numpy(y).unsqueeze(0))
        # Transformer-only intermediate for bisection vs native .tf.f32 dump.
        # Native ggml layout is [dim, 2n] column-major; torch x is [B, 2n, dim].
        # Reshape native flat as [2n, dim] then transpose to compare [n?, ...].
        tf_torch = model.transformer_batch(inp).numpy()  # [1, 2n, dim]
    native_tf = None
    tf_path = prefix + ".tf.f32"
    if os.path.exists(tf_path):
        native_tf = np.fromfile(tf_path, dtype=np.float32)
        print(f"loaded native tf dump: {native_tf.size} floats (expect {args.frames*2*512})")
    audio = audio[0].numpy()
    z = z[0].numpy()
    inp = inp[0].numpy()

    print(f"\nframes={args.frames}")
    print(f"z    : SNR {snr_db(native_z, z):7.2f} dB  max|err| {np.abs(native_z - z).max():.3e}")
    print(f"inp  : SNR {snr_db(native_inp, inp):7.2f} dB  max|err| {np.abs(native_inp - inp).max():.3e}")
    print(f"audio: SNR {snr_db(native_audio, audio):7.2f} dB  max|err| {np.abs(native_audio - audio).max():.3e}")
    print(f"audio native: rms {float(np.sqrt((native_audio**2).mean())):.4f} peak {float(np.abs(native_audio).max()):.3f}")
    print(f"audio torch : rms {float(np.sqrt((audio**2).mean())):.4f} peak {float(np.abs(audio).max()):.3f}")
    corr = float(np.corrcoef(native_audio, audio)[0, 1])
    print(f"audio corr: {corr:.4f}")
    xin_path = prefix + ".xin.f32"
    if os.path.exists(xin_path):
        import torch.nn.functional as _F
        nat_xin = np.fromfile(xin_path, dtype=np.float32)[: args.frames * 2 * 512].reshape(args.frames * 2, 512)
        # torch pre-transformer x: inp -> linear -> x2 overlap-add -> [2n, dim]
        inp_t = torch.from_numpy(native_inp).unsqueeze(0)
        with torch.no_grad():
            xx = _F.linear(inp_t, model.inp_w) + model.inp_b
            xf = xx.permute(0, 2, 1)
            z3 = xf.unsqueeze(2) * model.up_w.view(1, model.DIM, 4).unsqueeze(-1)
            from minidec_torch import overlap_add
            tail = torch.zeros(1, model.DIM, 2)
            xo, _ = overlap_add(z3, tail, model.up_b)
            tor_xin = xo[0].T.numpy()  # [2n, dim]
        print(f"xin  : SNR {snr_db(nat_xin, tor_xin):7.2f} dB  max|err| {np.abs(nat_xin - tor_xin).max():.3e}")
        print(f"xin native rms {float(np.sqrt((nat_xin**2).mean())):.4f} | torch rms {float(np.sqrt((tor_xin**2).mean())):.4f}")
    if native_tf is not None and native_tf.size == tf_torch.size:
        # native [dim, 2n] col-major -> reshape (2n, dim) row-major == torch [2n, dim]
        nat = native_tf.reshape(args.frames * 2, 512)
        tor = tf_torch[0]
        print(f"tf     : SNR {snr_db(nat, tor):7.2f} dB  max|err| {np.abs(nat - tor).max():.3e}")
        print(f"tf native rms {float(np.sqrt((nat**2).mean())):.4f} | torch rms {float(np.sqrt((tor**2).mean())):.4f}")
        # Try transposed reinterpretation (in case dump layout differs)
        nat_t = native_tf.reshape(512, args.frames * 2).T
        print(f"tf (alt layout): SNR {snr_db(nat_t, tor):7.2f} dB")

    # Save artifacts for listening comparison
    import wave

    def write_wav(path, samples):
        pcm16 = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(24000)
            wf.writeframes(pcm16.tobytes())

    write_wav(os.path.join(work, "native.wav"), native_audio)
    write_wav(os.path.join(work, "torch.wav"), audio)
    print(f"\nwrote {work}/native.wav and {work}/torch.wav")


if __name__ == "__main__":
    main()
