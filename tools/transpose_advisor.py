"""Transpose advisor: recommend a ``-t`` value for an inference source.

The model can only sing well inside the pitch range its training data covered.
F0 enters the network solely through ``f0_to_coarse()`` (256 mel-spaced bins), so
bins with little training data produce a weak/mistuned mel and the converted note
sounds thin, quiet or loses its pitch entirely.

This tool therefore measures the MODEL's pitch coverage from its own training
filelist (the per-file ``.f0.npy`` features), measures the SOURCE's pitch
distribution, and sweeps the transposition to find the shift that puts the most
of the source inside the covered range -- while preferring small shifts, because
transposing changes the key.

Usage
-----
    python tools/transpose_advisor.py SRC.wav
    python tools/transpose_advisor.py SRC.wav -c configs/config.json --max-shift 6
    python tools/transpose_advisor.py SRC.wav --refresh          # rebuild the profile cache
    python tools/transpose_advisor.py SRC.wav --json out.json

Output is English on purpose: Windows terminals mangle Chinese output.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TARGET_SR = 44100
CACHE = os.path.join("tmp", "f0_profile_cache.json")
PROFILE_VERSION = 2

# Dead-note rate measured on this project's 200k-step model (G_200000) over a
# 207 s cover with 31% of its voiced frames below the corpus p5:
#   < p2           -> 28.8% of frames lost their pitch
#   p2 .. p5       ->  6.3%
#   p5 .. p95      ->  2.1%   (well covered)
#   p95 .. p98     ->  4.0%
#   > p98          ->  4.0%
# Used only to give an order-of-magnitude estimate of the remaining dead time;
# override with --risk if the model changes.
RISK = (0.29, 0.06, 0.021, 0.04, 0.04)


# ---------------------------------------------------------------- pitch profile
def load_f0_file(path):
    """Load a preprocess_hubert_f0 .f0.npy, which stores the tuple (f0, uv).

    The file is a plain float array of shape (2, T), not an object array, so the
    (f0, uv) split must be detected by shape. Getting this wrong mixes the 0/1
    voicing mask into the pitch values and collapses every percentile to ~1 Hz.
    """
    try:
        arr = np.load(path, allow_pickle=True)
    except Exception:
        return None
    f0 = uv = None
    if isinstance(arr, np.ndarray):
        if arr.ndim == 2 and arr.shape[0] == 2:
            f0, uv = arr[0], arr[1]
        elif arr.dtype == object and arr.size == 2:
            flat = arr.reshape(-1)
            f0, uv = flat[0], flat[1]
        elif arr.ndim == 1:
            f0 = arr
    elif isinstance(arr, (tuple, list)) and len(arr) == 2:
        f0, uv = arr[0], arr[1]
    if f0 is None:
        return None
    f0 = np.asarray(f0, dtype=np.float64).reshape(-1)
    if uv is not None:
        uv = np.asarray(uv, dtype=np.float64).reshape(-1)
        n = min(f0.size, uv.size)
        f0 = f0[:n][uv[:n] > 0]
    return f0[f0 > 0]


def build_model_profile(filelist, verbose=True):
    paths = [l.strip() for l in open(filelist, encoding="utf-8") if l.strip()]
    chunks, missing = [], 0
    t0 = time.time()
    for i, p in enumerate(paths):
        f = p + ".f0.npy"
        if not os.path.exists(f):
            missing += 1
            continue
        v = load_f0_file(f)
        if v is not None and v.size:
            chunks.append(v)
        if verbose and (i + 1) % 1000 == 0:
            print(f"    ... {i+1}/{len(paths)} files  {time.time()-t0:.0f}s", flush=True)
    if not chunks:
        raise SystemExit(f"no .f0.npy features found for {filelist}")
    f0 = np.concatenate(chunks)
    pct = {str(p): float(np.percentile(f0, p))
           for p in (1, 2, 5, 25, 50, 75, 95, 98, 99)}
    # guard against a malformed parse: a real singing corpus never has its p5
    # below ~60 Hz or its p95 above ~1600 Hz, so a hit here means the (f0, uv)
    # split went wrong and the advice would be meaningless.
    if pct["5"] < 60 or pct["95"] > 1600:
        raise SystemExit(
            "pitch profile looks malformed (p5=%.0f, p95=%.0f Hz). "
            "The .f0.npy parse probably mixed the voicing mask into f0."
            % (pct["5"], pct["95"]))
    prof = dict(version=PROFILE_VERSION,
                filelist=os.path.abspath(filelist), n_files=len(paths),
                n_missing=missing, n_frames=int(f0.size),
                percentiles=pct,
                # compact log-F0 histogram for the density score
                hist=_hist(f0), edges=None)
    prof["edges"] = _edges(f0)
    return prof


def _edges(f0):
    lo, hi = np.log2(max(f0.min(), 40.0)), np.log2(min(f0.max(), 2000.0))
    return [float(lo), float(hi)]


def _hist(f0, bins=240):
    lo, hi = _edges(f0)
    h, _ = np.histogram(np.log2(np.clip(f0, 40, 2000)), bins=bins, range=(lo, hi))
    h = h.astype(np.float64)
    return (h / max(h.sum(), 1)).tolist()


def get_profile(filelist, refresh=False):
    key = os.path.abspath(filelist)
    if not refresh and os.path.exists(CACHE):
        try:
            data = json.load(open(CACHE, encoding="utf-8"))
            n_now = sum(1 for l in open(filelist, encoding="utf-8") if l.strip())
            hit = data.get(key)
            if hit and hit.get("n_files") == n_now and \
                    hit.get("version") == PROFILE_VERSION:
                return hit
        except Exception:
            pass
    print(f"  building pitch profile from {filelist} (first run only) ...")
    prof = build_model_profile(filelist)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    data = {}
    if os.path.exists(CACHE):
        try:
            data = json.load(open(CACHE, encoding="utf-8"))
        except Exception:
            data = {}
    data[key] = prof
    json.dump(data, open(CACHE, "w", encoding="utf-8"))
    return prof


def density_at(prof, f0):
    """Interpolated density of the model's training pitch distribution."""
    lo, hi = prof["edges"]
    h = np.asarray(prof["hist"], dtype=np.float64)
    n = h.size
    x = (np.log2(np.clip(f0, 40, 2000)) - lo) / max(hi - lo, 1e-9) * (n - 1)
    x = np.clip(x, 0, n - 1.001)
    i = x.astype(int)
    frac = x - i
    return h[i] * (1 - frac) + h[np.minimum(i + 1, n - 1)] * frac


# ---------------------------------------------------------------- source
def read_audio(path):
    import librosa
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != TARGET_SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=TARGET_SR)
    return np.asarray(x, np.float64)


def source_f0(x, predictor="rmvpe"):
    import torch
    from modules.F0Predictor.RMVPEF0Predictor import RMVPEF0Predictor
    pred = RMVPEF0Predictor(hop_length=512, sampling_rate=TARGET_SR,
                            dtype=torch.float32,
                            device=torch.device("cpu"), threshold=0.03)
    f0, uv = pred.compute_f0_uv(x.astype(np.float32))
    f0 = np.asarray(f0, np.float64)
    uv = np.asarray(uv, np.float64)
    return f0, uv


def zone_of(f, p2, p5, p95, p98):
    if f < p2:
        return 0
    if f < p5:
        return 1
    if f <= p95:
        return 2
    if f <= p98:
        return 3
    return 4


def sweep(fv, prof, max_shift, penalty):
    p = prof["percentiles"]
    p2, p5, p95, p98 = p["2"], p["5"], p["95"], p["98"]
    rows = []
    for t in range(-max_shift, max_shift + 1):
        g = fv * (2.0 ** (t / 12.0))
        inside = float(np.mean((g >= p5) & (g <= p95)))
        dens = float(np.mean(density_at(prof, g)))
        dense = dens / (density_at(prof, np.full(16, p["50"])).mean() + 1e-12)
        score = dense * (1.0 - penalty * abs(t))
        z = [0] * 5
        for f in g:
            z[zone_of(f, p2, p5, p95, p98)] += 1
        z = [c / max(len(g), 1) for c in z]
        rows.append(dict(t=t, inside=inside, below=float(np.mean(g < p5)),
                         above=float(np.mean(g > p95)),
                         density=dense, score=score, zones=z))
    return rows


def est_dead(rows_entry, risk):
    return float(sum(z * r for z, r in zip(rows_entry["zones"], risk)))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description="Recommend a transposition (-t) for an inference source, "
                    "based on the model's own trained pitch range.")
    ap.add_argument("audio", help="source wav to analyse")
    ap.add_argument("-c", "--config", default="configs/config.json",
                    help="model config; its data.training_files defines the model's pitch coverage")
    ap.add_argument("--filelist", default="", help="override the training filelist")
    ap.add_argument("--max-shift", type=int, default=6, help="search range in semitones (default 6)")
    ap.add_argument("--penalty", type=float, default=0.03,
                    help="score penalty per semitone, to prefer small shifts (default 0.03)")
    ap.add_argument("--refresh", action="store_true", help="rebuild the cached pitch profile")
    ap.add_argument("--json", default="", help="also write the full table as JSON")
    ap.add_argument("--risk", default="", help="override the 5 dead-rate values, comma separated")
    args = ap.parse_args()

    risk = RISK
    if args.risk:
        risk = tuple(float(v) for v in args.risk.split(","))
        if len(risk) != 5:
            raise SystemExit("--risk needs exactly 5 comma separated values")

    filelist = args.filelist
    if not filelist:
        import utils
        hps = utils.get_hparams_from_file(args.config)
        filelist = hps.data.training_files
        print(f"  config      : {args.config}")
        print(f"  training set: {filelist}")
    prof = get_profile(filelist, refresh=args.refresh)
    p = prof["percentiles"]

    # accept a glob: these source files often carry very long Chinese names that
    # shells split on punctuation, so a pattern is the reliable way to pass them
    audio = args.audio
    if not os.path.exists(audio):
        hits = sorted(glob.glob(audio))
        if len(hits) == 1:
            audio = hits[0]
            print(f"  resolved glob -> {os.path.basename(audio)}")
        elif len(hits) > 1:
            raise SystemExit(f"glob matched {len(hits)} files; make it more specific")
        else:
            raise SystemExit(f"file not found: {args.audio}")

    x = read_audio(audio)
    dur = len(x) / TARGET_SR
    f0, uv = source_f0(x)
    v = (uv > 0) & (f0 > 0)
    fv = f0[v]
    if fv.size < 50:
        raise SystemExit("too few voiced frames to analyse")

    print()
    print("=" * 78)
    print("MODEL PITCH COVERAGE (from its own training data)")
    print("=" * 78)
    print(f"  files {prof['n_files']}  frames {prof['n_frames']}"
          f"  (missing .f0.npy: {prof['n_missing']})")
    print(f"  p1 {p['1']:.0f}  p2 {p['2']:.0f}  p5 {p['5']:.0f}  "
          f"median {p['50']:.0f}  p95 {p['95']:.0f}  p98 {p['98']:.0f}  p99 {p['99']:.0f} Hz")

    print()
    print("=" * 78)
    print("SOURCE PITCH")
    print("=" * 78)
    print(f"  {os.path.basename(audio)}")
    print(f"  {dur:.1f} s   voiced {int(v.sum())}/{len(v)} frames ({100*v.mean():.0f}%)")
    print(f"  p1 {np.percentile(fv,1):.0f}  p5 {np.percentile(fv,5):.0f}  "
          f"median {np.median(fv):.0f}  p95 {np.percentile(fv,95):.0f}  "
          f"p99 {np.percentile(fv,99):.0f} Hz   min {fv.min():.0f}  max {fv.max():.0f}")
    outside = float(np.mean((fv < p["5"]) | (fv > p["95"])))
    print(f"  outside the well-covered band (p5-p95): {100*outside:.1f}% of voiced frames")
    print(f"    below p5 : {100*np.mean(fv < p['5']):5.1f}%")
    print(f"    above p95: {100*np.mean(fv > p['95']):5.1f}%")

    rows = sweep(fv, prof, args.max_shift, args.penalty)
    base = next(r for r in rows if r["t"] == 0)
    best = max(rows, key=lambda r: r["score"])

    print()
    print("=" * 78)
    print("TRANSPOSITION SWEEP")
    print("=" * 78)
    print(f"  {'-t':>4}{'inside%':>9}{'below%':>8}{'above%':>8}{'density':>9}"
          f"{'score':>8}{'est. dead':>11}")
    for r in rows:
        mark = ""
        if r["t"] == 0:
            mark = "  <- current"
        elif r["t"] == best["t"]:
            mark += "  <- best"
        print(f"  {r['t']:>+4}{100*r['inside']:>9.1f}{100*r['below']:>8.1f}"
              f"{100*r['above']:>8.1f}{r['density']:>9.3f}{r['score']:>8.3f}"
              f"{100*est_dead(r, risk):>10.1f}%{mark}")

    print()
    print("=" * 78)
    print("RECOMMENDATION")
    print("=" * 78)
    d0 = est_dead(base, risk)

    # A source that is already well covered should not be transposed for a
    # marginal score gain: changing the key is a real cost, and the density
    # optimum can point "toward the model's median" even when almost nothing is
    # outside the band. Only move when the coverage actually improves.
    WELL_COVERED = 0.92
    MIN_GAIN = 0.05
    if base["inside"] >= WELL_COVERED:
        better = [r for r in rows if r["inside"] >= base["inside"] + MIN_GAIN]
        recommended = max(better, key=lambda r: r["score"]) if better else base
    else:
        recommended = best

    db = est_dead(recommended, risk)
    if recommended["t"] == 0:
        if base["inside"] >= WELL_COVERED:
            print(f"  No transposition needed: {100*base['inside']:.1f}% of voiced frames")
            print(f"  already sit inside the model's band (>= {100*WELL_COVERED:.0f}%).")
            print(f"  Shifting would change the key for less than "
                  f"{100*MIN_GAIN:.0f} points of coverage.")
        else:
            print("  No transposition needed: the source already sits inside the")
            print("  model's trained range.")
    else:
        print(f"  Use  -t {recommended['t']:+d}  ({recommended['t']:+d} semitones).")
        print(f"    frames inside the trained band : {100*base['inside']:.1f}% -> "
              f"{100*recommended['inside']:.1f}%")
        print(f"    estimated pitch-loss frames    : {100*d0:.1f}% -> {100*db:.1f}%")
        if abs(recommended["t"]) >= 5:
            print(f"    WARNING: {abs(recommended['t'])} semitones is a large shift; the key "
                  f"changes noticeably. Listen before committing.")
        print(f"    NOTE: transposing changes the key by {recommended['t']:+d} semitones; "
              f"the melody is preserved.")

    # A whole-song density optimum is dominated by the bulk of the frames, so it
    # can under-serve a small low/high tail -- which is exactly where the audible
    # defects live. Report the shift that would pull the source's own percentiles
    # inside the model's band, as a second, tail-oriented number.
    def shift_to(source_q, model_edge):
        if source_q <= 0:
            return None
        return 12.0 * np.log2(model_edge / source_q)

    t_p5 = shift_to(np.percentile(fv, 5), p["5"])
    t_p2 = shift_to(np.percentile(fv, 2), p["2"])
    if t_p5 is not None and t_p5 > 0.4:
        print()
        print("  Tail-oriented shift (to pull the low notes into the band):")
        print(f"    source p5 {np.percentile(fv,5):.0f} Hz vs model p5 {p['5']:.0f} Hz"
              f"  ->  {t_p5:+.1f} semitones, i.e. -t {int(np.ceil(t_p5)):+d}")
        if t_p2 is not None and t_p2 > 0.4:
            print(f"    source p2 {np.percentile(fv,2):.0f} Hz vs model p2 {p['2']:.0f} Hz"
                  f"  ->  {t_p2:+.1f}, i.e. -t {int(np.ceil(t_p2)):+d} (only if the very")
            print(f"      lowest notes matter; that shift costs the high end)")
        print(f"    If the low notes are what bothers you, try the p5 value even")
        print(f"    though the whole-song optimum above prefers less.")
    if np.percentile(fv, 95) > p["95"]:
        t_hi = 12.0 * np.log2(p["95"] / np.percentile(fv, 95))
        if t_hi < -0.4:
            print(f"    the high tail would want -t {int(np.floor(t_hi)):+d}; "
                  f"no single shift serves both tails")

    # level advice: the model is weak wherever the coverage density is low
    low_frac = best["zones"][0] + best["zones"][1]
    if low_frac > 0.10:
        print(f"  Also consider -lea 0.5: {100*low_frac:.0f}% of voiced frames sit in")
        print(f"    thin-coverage zones where the output loses level as well as pitch.")

    if best["t"] != 0 and best["above"] > 0.15:
        print("  Caveat: this source spans both ends; no single shift fits both.")

    if args.json:
        json.dump(dict(audio=os.path.abspath(audio), duration_s=dur,
                       model_profile={k: v for k, v in prof.items() if k != "hist"},
                       source=dict(frames=int(fv.size),
                                   p5=float(np.percentile(fv, 5)),
                                   median=float(np.median(fv)),
                                   p95=float(np.percentile(fv, 95))),
                       sweep=rows, recommended_t=int(best["t"])),
                  open(args.json, "w", encoding="utf-8"), indent=2)
        print(f"\n  wrote {args.json}")


if __name__ == "__main__":
    main()
