"""Export the evaluation audio logged in TensorBoard to plain wav files.

Training writes one `gen/audio_i` / `gt/audio_i` pair per validation sample at
every `eval_interval`, so logs/44k/eval already contains a checkpoint-by-
checkpoint record of the model's output. This tool turns that into a directory
tree you can open in any audio editor / AB-compare.

Usage
-----
    python tools/dump_eval_audio.py                      # every eval step
    python tools/dump_eval_audio.py --steps 86000,70000
    python tools/dump_eval_audio.py --last 5             # newest 5 evals
    python tools/dump_eval_audio.py --out my_dump

Output layout:
    <out>/<step>/gen_<i>.wav
    <out>/<step>/gt_<i>.wav
    <out>/index.csv        step,index,kind,path,duration_sec,rms
"""
import argparse
import csv
import io
import os
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EVAL_DIR_DEFAULT = os.path.join("logs", "44k", "eval")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=EVAL_DIR_DEFAULT)
    ap.add_argument("--out", default=os.path.join("results_eval_dump"))
    ap.add_argument("--steps", default=None,
                    help="comma separated list of steps, e.g. 24000,56000,86000")
    ap.add_argument("--last", type=int, default=None,
                    help="only export the newest N evaluation steps")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    if not os.path.isdir(args.eval_dir):
        raise SystemExit(f"no eval directory: {args.eval_dir}")
    ea = EventAccumulator(args.eval_dir, size_guidance={"audio": 0})
    ea.Reload()
    tags = ea.Tags().get("audio", [])
    gen_tags = [t for t in tags if t.startswith("gen/")]
    gt_tags = [t for t in tags if t.startswith("gt/")]
    if not gen_tags:
        raise SystemExit("no 'gen/' audio tags in the eval run")

    # step -> {index: wav bytes}
    data = {"gen": {}, "gt": {}}
    for kind, tl in (("gen", gen_tags), ("gt", gt_tags)):
        for t in tl:
            idx = int(t.split("_")[-1])
            for e in ea.Audio(t):
                data[kind].setdefault(e.step, {})[idx] = e.encoded_audio_string

    steps = sorted(set(data["gen"]) & set(data["gt"]))
    if args.steps:
        want = {int(s) for s in args.steps.split(",") if s.strip()}
        steps = [s for s in steps if s in want]
        missing = want - set(steps)
        if missing:
            print(f"[WARN] requested steps not present: {sorted(missing)}")
    if args.last:
        steps = steps[-args.last:]
    if not steps:
        raise SystemExit("no matching evaluation steps")

    # size estimate
    total = 0
    for st in steps:
        for idx, b in list(data["gen"][st].items()) + list(data["gt"][st].items()):
            total += len(b)
    print(f"eval steps available : {len(set(data['gen']) & set(data['gt']))}")
    print(f"exporting            : {len(steps)} steps "
          f"({steps[0]} .. {steps[-1]})")
    print(f"estimated size       : {total / 2**20:.1f} MB")
    if args.dry_run:
        print("dry-run, nothing written")
        return

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for st in steps:
        d = os.path.join(args.out, str(st))
        os.makedirs(d, exist_ok=True)
        for kind in ("gen", "gt"):
            for idx, b in sorted(data[kind][st].items()):
                path = os.path.join(d, f"{kind}_{idx}.wav")
                with open(path, "wb") as f:
                    f.write(b)
                a, sr = sf.read(io.BytesIO(b), dtype="float32")
                if a.ndim > 1:
                    a = a.mean(1)
                rows.append([st, idx, kind, os.path.relpath(path, args.out),
                             round(len(a) / sr, 3),
                             round(float(np.sqrt((a ** 2).mean())), 5)])
        print(f"  step {st:>7}  {len(data['gen'][st])} pairs")

    with open(os.path.join(args.out, "index.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["step", "index", "kind", "path", "duration_sec", "rms"])
        w.writerows(rows)
    print(f"\nwrote {len(rows)} wav files + index.csv under {args.out}/")


if __name__ == "__main__":
    main()
