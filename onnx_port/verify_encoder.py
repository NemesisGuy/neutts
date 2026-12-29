"""Verify torch voice encoder vs native on identical PCM."""

import os
import subprocess
import sys
import wave

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from voiceenc_torch import build_encoder  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(os.path.dirname(HERE), "runtime", "build-harness", "encoder-harness.exe")
ENCODER = r"C:\Users\Reign\Documents\Python Projects\VibeType\models\neutts\neutts-voice-encoder-q8_0.gguf"
WAV = r"C:\Users\Reign\Documents\Python Projects\VibeType\zipvoice_tts\samples\bricktop_4s.wav"


def snr_db(ref, test):
    ref = np.asarray(ref, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    err = float(np.mean((ref - test) ** 2))
    sig = float(np.mean(ref ** 2))
    return float("inf") if err <= 0 else 10.0 * np.log10(sig / err)


def load_wav_mono(path):
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate(); ch = wf.getnchannels(); sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        a = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported sampwidth {sw}")
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    return a, sr


def resample_poly_np(x, sr_in, sr_out):
    """FFT-free polyphase resample via scipy if available, else linear."""
    try:
        from scipy.signal import resample_poly
        import math
        g = math.gcd(sr_in, sr_out)
        return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)
    except Exception:
        n_out = int(round(len(x) * sr_out / sr_in))
        idx = np.linspace(0, len(x) - 1, n_out)
        return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def main():
    pcm, sr = load_wav_mono(WAV)
    model = build_encoder(ENCODER)
    esr = model.meta["sr"]
    print(f"wav sr={sr} enc sr={esr} spf={model.spf} context_frames={model.context_frames}")
    if sr != esr:
        pcm = resample_poly_np(pcm, sr, esr)
        print(f"resampled to {len(pcm)} samples @ {esr} Hz ({len(pcm)/esr:.1f}s)")

    work = os.path.join(HERE, "out")
    os.makedirs(work, exist_ok=True)
    pcm_path = os.path.join(work, "enc_test.f32")
    pcm.astype(np.float32).tofile(pcm_path)
    prefix = os.path.join(work, "enc_native")
    proc = subprocess.run([HARNESS, ENCODER, pcm_path, prefix, "4"],
                          capture_output=True, text=True, timeout=900)
    print(proc.stdout.strip())
    if proc.returncode != 0:
        print(proc.stderr[-1500:])
        raise SystemExit("native encoder harness failed")
    y_nat = np.fromfile(prefix + ".y.f32", dtype=np.float32).reshape(-1, 512)

    with torch.no_grad():
        y_tor = model(torch.from_numpy(np.ascontiguousarray(pcm))).numpy().reshape(-1, 512)

    print(f"native frames={y_nat.shape[0]} torch frames={y_tor.shape[0]}")
    m = min(len(y_nat), len(y_tor))
    print(f"y: SNR {snr_db(y_nat[:m], y_tor[:m]):7.2f} dB  corr {np.corrcoef(y_nat[:m].ravel(), y_tor[:m].ravel())[0,1]:.4f}")
    print(f"native rms {float(np.sqrt((y_nat**2).mean())):.3f} | torch rms {float(np.sqrt((y_tor**2).mean())):.3f}")
    # per-frame corr (first frames may differ due to context chunking)
    for f in (0, 1, 2, 5, 10, 20):
        if f < m:
            print(f" frame {f}: corr {np.corrcoef(y_nat[f], y_tor[f])[0,1]:.4f}")


if __name__ == "__main__":
    main()
