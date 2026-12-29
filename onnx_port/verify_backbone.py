"""Verify torch minibackbone vs native prefill (zc/zv) + trace steps.

Modes:
  prefill  -- compare zc/zv after prefill head (up to ref-gap split e+1)
  trace    -- full generate with forced native stream; compare zc/zv/zg/lg/lc/x per step

Usage:
    python verify_backbone.py --mode prefill|trace [--seed 0]
"""

import argparse
import os
import struct
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minibackbone_torch import build_backbone  # noqa: E402
from text_frontend_en import whitespace_units, is_nonspeech  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(os.path.dirname(HERE), "runtime", "build-harness", "backbone-harness.exe")
BACKBONE = r"C:\Users\Reign\Documents\Python Projects\VibeType\models\neutts\neutts-backbone-q8_0.gguf"
VOICE_MTV = r"C:\Users\Reign\Documents\Python Projects\VibeType\.venv\Lib\site-packages\neutts\voices\amelia.mtv"
TRANSCRIPT = "It is part of the National Underground Railroad Network"
TEXT = "The quick brown fox jumps over the lazy dog near the river bank today."
LANG = "en"


def snr_db(ref, test):
    ref = np.asarray(ref, dtype=np.float64)
    test = np.asarray(test, dtype=np.float64)
    err = float(np.mean((ref - test) ** 2))
    sig = float(np.mean(ref ** 2))
    return float("inf") if err <= 0 else 10.0 * np.log10(sig / err)


def load_mtv(path):
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"MTV1", magic
        frames, dim, slen = struct.unpack("<III", f.read(12))
        y = np.frombuffer(f.read(4 * frames * dim), dtype=np.float32).reshape(frames, dim)
        stream = np.frombuffer(f.read(4 * slen), dtype=np.int32)
    return y, stream


def text_ids_for(model, units):
    """Mirror of text_ids(): speech-head text_unit markers + spm(+1) per unit."""
    import sentencepiece as spm_mod
    sp = spm_mod.SentencePieceProcessor(
        model_file=os.path.join(HERE, "out", "minitts_spm.model"))
    speech = [i for i, u in enumerate(units) if not is_nonspeech(u)]
    if not speech:
        return []
    speech[0] = 0
    heads = set(speech)
    out = []
    for i, u in enumerate(units):
        if i in heads:
            out.append(model.hp["text_unit"])
        out.extend(1 + p for p in sp.encode(u))
    return out


def elems_for_stream(model, stream, rx, upto):
    """stream_elems(): -1 -> FRAME_IN(rx row), else ev0+id. Returns (ids, xs_list)."""
    ids = []
    xs = []
    fi = 0
    for i in range(upto):
        c = int(stream[i])
        if c == -1:
            ids.append(0)  # FRAME_IN placeholder id 0 (emb row added too, per C++)
            xs.append(rx[fi]); fi += 1
        else:
            ids.append(model.hp["ev0"] + c)
            xs.append(None)
    return ids, xs


def run_torch_prefill(model, upto_e):
    """Replicate run() prefill head in torch. Returns (zc, zv)."""
    y_voice, stream = load_mtv(VOICE_MTV)
    rx = model.x_of_y(torch.from_numpy(y_voice)).detach()
    voice_units = whitespace_units(TRANSCRIPT)
    target_units = whitespace_units(TEXT)
    all_units = voice_units + target_units
    prefix = [model.hp["lang0"] + model.hp["languages"].index(LANG),
              model.hp["timestamps"]]
    text_all = text_ids_for(model, all_units)
    head = prefix + text_all

    ids_c = list(head) + [0]  # BOS placeholder row (added separately)
    xs_c = [None] * len(head) + [None]
    s_ids, s_xs = elems_for_stream(model, stream, rx, upto_e + 1)
    ids_c += s_ids
    xs_c += s_xs

    ids_t = torch.tensor(ids_c)
    # frame xs matrix [T, 96] (zeros where None)
    xs_mat = torch.zeros(len(ids_c), model.hp["xdim"])
    for i, x in enumerate(xs_c):
        if x is not None:
            xs_mat[i] = x
    bos_mask = torch.zeros(len(ids_c))
    bos_mask[len(head)] = 1.0  # BOS position (right after head text)

    with torch.no_grad():
        zc, _kv, _ = model.run_branch(ids_t, xs_mat, bos_mask)
        # v branch: head only (shared-KV equivalent: z at BOS column)
        ids_v = torch.tensor(head + [0])
        xs_v = torch.zeros(len(ids_v), model.hp["xdim"])
        bos_v = torch.zeros(len(ids_v)); bos_v[len(head)] = 1.0
        zv, _kv2, _ = model.run_branch(ids_v, xs_v, bos_v)
    return zc.numpy(), zv.numpy()


def run_torch_full_trace(model, e, seed=0, nat_stream=None, forced_classes=None):
    """Full torch generate mirroring run() CPU path (no CoreML):
    prefill head -> draw_gap -> gap tail append -> step loop w/ grammar.
    Returns dict of per-step arrays for comparison vs native trace dumps.
    """
    import math as _math
    from mt19937_64 import NativeDrawsReplica, gumbel_argmax

    _FRAME, _EOS, _START0, _END0, _DUR0, _NE = 0, 1, 2, 6, 10, 111
    _F, _RES = 0.08, 0.02
    DUR_MAX = 100

    y_voice, stream = load_mtv(VOICE_MTV)
    rx = model.x_of_y(torch.from_numpy(y_voice)).detach()
    draws = NativeDrawsReplica(seed)

    # --- prefill head (verified separately) ---
    zc, zv = run_torch_prefill(model, e)
    hp = model.hp
    zg = zc + hp["voice"] * (zc - zv)  # text==1.0 -> use_t False

    # --- draw_gap: g from DUR logits at zc/zg ---
    with torch.no_grad():
        lg_all, _lc = model.event_logits(torch.from_numpy(zg), torch.from_numpy(zc))
    et = max(hp["event_temp"], 1e-4)
    nd = DUR_MAX + 1
    lvals = [float(lg_all[_DUR0 + i]) / et for i in range(nd)]
    qv = draws.refgap_q(nd)
    g = gumbel_argmax(lvals, qv)

    # gap plan (mirrors gap_plan lambda; pause stand-ins only if pause_ set —
    # Generator.pause_ is empty unless prefill_pause() called, which the
    # harness/engine doesn't do for this path -> pause=0)
    fi_c = sum(1 for i in range(e + 1) if int(stream[i]) == -1)
    end_s = fi_c * _F + (int(stream[e]) - _END0) * _RES
    P = end_s + g * _RES
    R = len(rx) * _F
    kept = min(len(rx), int(_math.floor(P / _F + 1e-6)))
    until = round((P - kept * _F) / _RES) * _RES

    # --- append gap tail to branches c/v ---
    # tail = [DUR0+g] + frames for i in fi_c..kept-1 (c branch)
    def elems_for(model_, stream_list, rx_, default_upto):
        ids, xs_list = elems_for_stream(model_, stream_list, rx_, default_upto)
        return ids, xs_list

    # rebuild c elems fully: head + stream[0..e] + tail
    voice_units = whitespace_units(TRANSCRIPT)
    target_units = whitespace_units(TEXT)
    prefix = [hp["lang0"] + hp["languages"].index(LANG), hp["timestamps"]]
    text_all = text_ids_for(model, voice_units + target_units)
    head = prefix + text_all

    def branch_elems(upto_stream, extra_tail=None):
        ids = list(head) + [0]
        xs_list = [None] * len(head) + [None]
        s_ids, s_xs = elems_for_stream(model, stream, rx, upto_stream)
        ids += s_ids; xs_list += s_xs
        if extra_tail:
            for tid, tx in extra_tail:
                ids.append(tid); xs_list.append(tx)
        return ids, xs_list

    tail = [(hp["ev0"] + _DUR0 + g, None)]
    for i in range(fi_c, kept):
        tail.append((0, rx[i]))
    ids_c, xs_c = branch_elems(e + 1, tail)

    def run_branch_full(ids, xs_list):
        ids_t = torch.tensor(ids)
        xs_mat = torch.zeros(len(ids), hp["xdim"])
        for i, x in enumerate(xs_list):
            if x is not None:
                xs_mat[i] = x
        bos_mask = torch.zeros(len(ids)); bos_mask[len(head)] = 1.0
        with torch.no_grad():
            z, _kv, _ = model.run_branch(ids_t, xs_mat, bos_mask)
        return z.numpy()

    zc = run_branch_full(ids_c, xs_c)
    # v branch: shared head only (zv from head+BOS column) — but after gap,
    # C++ v gets pause_el only (empty here) -> zv unchanged from prefill head.
    # (zv from run_torch_prefill already verified.)
    zg = zc + hp["voice"] * (zc - zv)

    # --- step loop with grammar (mirrors run() main loop, trace mode:
    # merged forced events NOT taken in trace mode per C++ `!trace` guard) ---
    class Gram:
        FREE, STRESS, OPEN, GAP, PAUSE, TRAIL = 0, 1, 2, 3, 4, 5

        def __init__(self, n_units, ref_timed):
            self.n_units = n_units; self.done = 0
            self.phase = self.PAUSE if (ref_timed and n_units) else self.FREE
            self.last_end = 0.0; self.start = 0.0; self.end = 0.0
            self.until = until; self.has_end = False

        @staticmethod
        def time(frames, o):
            return frames * _F + o * _RES

        @staticmethod
        def slot(t, frames):
            j0 = frames * _F
            o = int(round((t - j0) / _RES))
            return o, (0 <= o < 4 and abs(t - (j0 + o * _RES)) < 1e-6)

        def allowed(self, frames):
            al = [0] * _NE
            if self.phase == self.GAP:
                last = self.done == self.n_units
                o, _fits = self.slot(self.last_end, frames)
                e_ = int(round(self.last_end / _RES))
                for gg in range(1, DUR_MAX + 1):
                    al[_DUR0 + gg] = 1 if (not last or (e_ + gg) % 4 == 0) else 0
                if last:
                    al[_EOS] = 1 if o == 0 else 0
                elif 0 <= o < 4:
                    al[_START0 + o] = 1
                return -1, al
            if self.phase in (self.PAUSE, self.TRAIL):
                o, fits = self.slot(self.until, frames)
                if fits:
                    return (_EOS if self.phase == self.TRAIL else _START0 + o), al
                al[_FRAME] = 1
                return -1, al
            if self.phase == self.STRESS:
                for gg in range(1, DUR_MAX + 1):
                    al[_DUR0 + gg] = 1
                return -1, al
            if self.phase == self.OPEN:
                if not self.has_end:
                    al[_FRAME] = 1
                    for oo in range(4):
                        al[_END0 + oo] = 1 if self.time(frames, oo) >= self.start + _RES - 1e-6 else 0
                    return -1, al
                o, fits = self.slot(self.end, frames)
                if fits:
                    return _END0 + o, al
                al[_FRAME] = 1
                return -1, al
            al[_FRAME] = 1
            if self.done < self.n_units:
                for oo in range(4):
                    al[_START0 + oo] = 1 if self.time(frames, oo) >= self.last_end - 1e-6 else 0
                return -1, al
            al[_EOS] = 1
            return -1, al

        def advance(self, c, frames):
            if _START0 <= c < _END0:
                self.start = self.time(frames, c - _START0); self.phase = self.STRESS
            elif self.phase == self.GAP and _DUR0 <= c < _NE:
                self.until = self.last_end + (c - _DUR0) * _RES
                self.phase = self.TRAIL if self.done == self.n_units else self.PAUSE
            elif _DUR0 <= c < _NE:
                self.end = self.start + (c - _DUR0) * _RES; self.has_end = True; self.phase = self.OPEN
            elif _END0 <= c < _DUR0:
                self.last_end = self.end if self.has_end else self.time(frames, c - _END0)
                self.done += 1; self.has_end = False; self.phase = self.GAP

    def draw_masked(logits, allowed, q):
        mx = max((logits[i] for i in range(_NE) if allowed[i]), default=0.0)
        best, bv = -1, -1.0
        for i in range(_NE):
            if not allowed[i]:
                continue
            p = _math.exp(logits[i] - mx)
            r = p / q[i]
            if best < 0 or r > bv:
                best, bv = i, r
        return best

    # branch KV state: re-run full sequences incrementally is O(n^2) but exact;
    # for verification length (~200 elems) acceptable.
    import sentencepiece as _spm_mod  # noqa: F401 (already used in text_ids_for)
    n_units = sum(1 for u in target_units if not is_nonspeech(u))
    timed = any(int(c) >= 0 for c in stream)
    gram = Gram(n_units, timed)

    # maintain element lists for branches c/v (v unchanged post-gap in trace mode
    # when pause empty: v segment per step still appends els! C++ appends to v_
    # each step too (use_v). Mirror: append same els to v sequence.)
    seq_c_ids = list(ids_c); seq_c_xs = list(xs_c)
    head_len = len(head) + 1
    seq_v_ids = list(head) + [0]; seq_v_xs = [None] * len(seq_v_ids)

    def branch_z(ids, xs_list):
        ids_t = torch.tensor(ids)
        xs_mat = torch.zeros(len(ids), hp["xdim"])
        for i, x in enumerate(xs_list):
            if x is not None:
                xs_mat[i] = torch.as_tensor(np.asarray(x, dtype=np.float32))
        bos_mask = torch.zeros(len(ids)); bos_mask[head_len - 1] = 1.0
        with torch.no_grad():
            z, _kv, _ = model.run_branch(ids_t, xs_mat, bos_mask)
        return z.numpy()

    steps_out = {"zc": [], "zv": [], "zg": [], "lg": [], "lc": [], "x": []}
    out_x = []
    nfr = 0; step = 0
    sq = _math.sqrt(hp["temp"])
    max_frames = 375
    while True:
        zg = zc + hp["voice"] * (zc - zv)
        eps = draws.eps(hp["xdim"])
        x0 = torch.tensor([v * sq for v in eps], dtype=torch.float32)
        with torch.no_grad():
            lg_t, lc_t = model.event_logits(torch.from_numpy(zg), torch.from_numpy(zc))
            xf = model.flow(torch.from_numpy(zg), x0)
        lg = lg_t.numpy().copy(); lc = lc_t.numpy().copy()
        if hp["event_temp"] != 1.0:
            lg = lg / max(hp["event_temp"], 1e-4); lc = lc / max(hp["event_temp"], 1e-4)
        forced, al = gram.allowed(nfr)
        steps_out["zc"].append(zc.copy()); steps_out["zv"].append(zv.copy())
        steps_out["zg"].append(zg.copy()); steps_out["lg"].append(lg.copy())
        steps_out["lc"].append(lc.copy()); steps_out["x"].append(xf.numpy().copy())
        if forced_classes is not None:
            c = forced_classes[step] if step < len(forced_classes) else _EOS
        elif forced >= 0:
            c = forced
        else:
            if hp["dur_floor"] and gram.phase == Gram.STRESS and gram.done == 0:
                for i in range(hp["dur_floor"]):
                    al[_DUR0 + i] = 0
            q = draws.q(_NE)
            c = draw_masked(list(lg), al, q)
        if c == _EOS:
            break
        if c == _FRAME:
            out_x.append(xf.numpy().copy())
            nfr += 1
            el_id, el_x = 0, xf.numpy().copy()
            if nfr >= max_frames:
                break
        else:
            gram.advance(c, nfr)
            el_id, el_x = hp["ev0"] + c, None
        seq_c_ids.append(el_id); seq_c_xs.append(el_x)
        seq_v_ids.append(el_id); seq_v_xs.append(el_x)
        zc = branch_z(seq_c_ids, seq_c_xs)
        zv = branch_z(seq_v_ids, seq_v_xs)
        step += 1
        if step > 4 * max_frames:
            break
    return steps_out, np.concatenate(out_x) if out_x else np.zeros(0, dtype=np.float32)


def run_torch_trace(model, native_stream, e, seed=0):
    """Torch step loop with FORCED native events (deterministic gate).

    Replicates run(): prefill (incl. ref-gap tail with g drawn from native
    stream evidence is skipped — instead we start stepping from the native
    trace's first step state by feeding native zc/zv... simpler and exact:
    start from torch prefill zc/zv (verified), then for each native step:
    compute zg, lg/lc, flow x with x0 from torch RNG mirrored?? — RNG differs.
    Gate strategy: compare lg/lc (deterministic given z) and flow x given
    the SAME x0: we extract x0 implicitly? Native trace doesn't dump x0.
    Pragmatic: compare lg/lc per step (z-driven, RNG-free) and flow velocity
    function by feeding native stepx back: flow(zg_nat_step, x0) is not
    directly comparable without x0. Instead verify flow() as a pure function:
    flow(zg_from_trace_step0, zeros) vs native flow with x0=0? Native flow
    input x0 = eps*sqrt(temp) — unknown eps. So: verify event_logits path
    (lg/lc given z) + flow() self-consistency (finite, correct shape).
    Full step parity requires MT19937_64 replication (documented follow-up).
    """
    zc, zv = run_torch_prefill(model, e)
    zg = zc + model.hp["voice"] * (zc - zv)  # text==1.0 -> use_t False
    with torch.no_grad():
        lg, lc = model.event_logits(torch.from_numpy(zg), torch.from_numpy(zc))
    return zc, zv, zg, lg.numpy(), lc.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="prefill", choices=["prefill", "trace"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out_prefix = os.path.join(HERE, "out", "bb2")
    model = build_backbone(BACKBONE)
    meta = np.fromfile(out_prefix + ".meta.i32", dtype=np.int32)
    e = int(meta[0])
    print(f"native e={e} text_ids={int(meta[1])} voice_stream={int(meta[2])}")

    zc_nat = np.fromfile(out_prefix + ".zc.f32", dtype=np.float32)
    zv_nat = np.fromfile(out_prefix + ".zv.f32", dtype=np.float32)
    zc_t, zv_t = run_torch_prefill(model, e)
    print(f"zc: SNR {snr_db(zc_nat, zc_t):7.2f} dB  max|err| {np.abs(zc_nat - zc_t).max():.3e}  corr {np.corrcoef(zc_nat, zc_t)[0,1]:.4f}")
    print(f"zv: SNR {snr_db(zv_nat, zv_t):7.2f} dB  max|err| {np.abs(zv_nat - zv_t).max():.3e}  corr {np.corrcoef(zv_nat, zv_t)[0,1]:.4f}")
    print(f"zc native rms {float(np.sqrt((zc_nat**2).mean())):.3f} | torch {float(np.sqrt((zc_t**2).mean())):.3f}")
    print(f"zv native rms {float(np.sqrt((zv_nat**2).mean())):.3f} | torch {float(np.sqrt((zv_t**2).mean())):.3f}")

    if args.mode == "trace":
        # Native trace run (full generate, seed-matched RNG not replicated ->
        # compare step-0 logits only, which depend solely on prefill z's).
        trace_prefix = os.path.join(HERE, "out", "bb_trace")
        proc = subprocess.run(
            [HARNESS, "trace", BACKBONE, VOICE_MTV, TRANSCRIPT, LANG, TEXT,
             trace_prefix, str(args.seed)],
            capture_output=True, text=True, timeout=900)
        print(proc.stdout.strip())
        if proc.returncode != 0:
            print(proc.stderr[-1500:])
            raise SystemExit("native trace failed")
        lg_nat = np.fromfile(trace_prefix + ".lg.f32", dtype=np.float32)
        lc_nat = np.fromfile(trace_prefix + ".lc.f32", dtype=np.float32)
        n_steps = lg_nat.size // 111
        print(f"native trace steps: {n_steps}")
        _zc, _zv, _zg, lg_t, lc_t = run_torch_trace(model, None, e, args.seed)
        lg0_nat = lg_nat[:111]
        lc0_nat = lc_nat[:111]
        # Isolate ev head: feed NATIVE step-0 zc/zg (post-gap) into torch head.
        zc0_nat = np.fromfile(trace_prefix + ".zc.f32", dtype=np.float32)[:128]
        zg0_nat = np.fromfile(trace_prefix + ".zg.f32", dtype=np.float32)[:128]
        with torch.no_grad():
            lg_iso, lc_iso = model.event_logits(
                torch.from_numpy(zg0_nat), torch.from_numpy(zc0_nat))
        print(f"step0 lg (own z): SNR {snr_db(lg0_nat, lg_t):7.2f} dB  corr {np.corrcoef(lg0_nat, lg_t)[0,1]:.4f}")
        print(f"step0 lc (own z): SNR {snr_db(lc0_nat, lc_t):7.2f} dB  corr {np.corrcoef(lc0_nat, lc_t)[0,1]:.4f}")
        print(f"step0 lg (native z fed in): SNR {snr_db(lg0_nat, lg_iso.numpy()):7.2f} dB  corr {np.corrcoef(lg0_nat, lg_iso.numpy())[0,1]:.4f}")
        print(f"step0 lc (native z fed in): SNR {snr_db(lc0_nat, lc_iso.numpy()):7.2f} dB  corr {np.corrcoef(lc0_nat, lc_iso.numpy())[0,1]:.4f}")
        # Flow head pure-function check: finite output, correct shape.
        with torch.no_grad():
            x0 = torch.zeros(model.hp["xdim"])
            xf = model.flow(torch.from_numpy(_zg), x0)
        print(f"flow(zg, 0): shape {tuple(xf.shape)} finite={bool(torch.isfinite(xf).all())} "
              f"rms={float(xf.pow(2).mean().sqrt()):.3f}")

        # Full step-loop comparison (MT19937_64 replica -> identical draws).
        print("\n--- full step loop (forced-free, replica RNG) ---", flush=True)
        steps_t, x_t = run_torch_full_trace(model, e, seed=args.seed)

        # Teacher-forced: replay native's chosen classes (isolates mechanics
        # from sampling-tie flips caused by Q8 dequant noise).
        print("\n--- teacher-forced step loop (native classes replayed) ---", flush=True)
        nat_stream_arr = np.fromfile(trace_prefix + ".stream.i32", dtype=np.int32)
        forced_classes = [0 if c == -1 else int(c) for c in nat_stream_arr]
        steps_f, x_f = run_torch_full_trace(model, e, seed=args.seed, forced_classes=forced_classes)
        print(f"teacher-forced steps={len(steps_f['zc'])}")
        for key in ("zc", "zv", "zg", "lg", "lc", "x"):
            nat = np.fromfile(trace_prefix + f".{key}.f32", dtype=np.float32)
            tor = np.concatenate(steps_f[key]) if steps_f[key] else np.zeros(0, dtype=np.float32)
            mm = min(nat.size, tor.size)
            if mm:
                print(f"{key:3s}: SNR {snr_db(nat[:mm], tor[:mm]):7.2f} dB  corr {np.corrcoef(nat[:mm], tor[:mm])[0,1]:.4f}")
        n_t = len(steps_t["zc"])
        n_nat = n_steps
        print(f"torch steps={n_t} native steps={n_nat}")
        for key in ("zc", "zv", "zg", "lg", "lc", "x"):
            nat = np.fromfile(trace_prefix + f".{key}.f32", dtype=np.float32)
            tor = np.concatenate(steps_t[key]) if steps_t[key] else np.zeros(0, dtype=np.float32)
            m = min(nat.size, tor.size)
            if m == 0:
                print(f"{key}: empty")
                continue
            print(f"{key:3s}: SNR {snr_db(nat[:m], tor[:m]):7.2f} dB  corr {np.corrcoef(nat[:m], tor[:m])[0,1]:.4f}  (compared {m} floats)")
        x_nat = np.fromfile(trace_prefix + ".x.f32", dtype=np.float32)
        m = min(x_nat.size, x_t.size)
        if m:
            print(f"final x: SNR {snr_db(x_nat[:m], x_t[:m]):7.2f} dB  corr {np.corrcoef(x_nat[:m], x_t[:m])[0,1]:.4f}  (nat {x_nat.size} vs tor {x_t.size} floats)")


if __name__ == "__main__":
    main()
