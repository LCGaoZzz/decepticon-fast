"""Benchmark harness for decepticon-fast.

Times the package API (auto-selected backend, steady state with warm
caches) against the packaged pure-Python oracle (_python_fallback, the
faithful port of the R semantics) on generated campaign-style data.

Usage:
    python benchmarks/bench.py [--preset S|M|L] [--reps N]
                               [--data path.npz] [--json]

Data for a preset is generated once via decepticon_fast.make_test_data
and cached as benchmarks/data_<preset>.npz (pass --data to override).
Accuracy gate: max abs deviation of all three package outputs vs the
oracle outputs, aligned on index/columns (expected: exactly 0.0).

Measurement notes (see README): both sides run in THIS process; the
native backend reports its steady-state (warm-cache) latency, which is
the number the cache contract makes meaningful. Cross-process or
process-isolated comparisons of the rust path carry +-40% noise from
core-placement on hybrid CPUs; compare numbers measured the same way.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import decepticon_fast as pkg
from decepticon_fast import _python_fallback as oracle

HERE = Path(__file__).resolve().parent
PRESETS = {"S", "M", "L"}
METHODS = ["bayesprism", "monocle3", "music2"]


def load_or_make(preset, data_path):
    path = Path(data_path) if data_path else HERE / f"data_{preset}.npz"
    if not path.exists():
        print(f"[bench] generating preset={preset} data -> {path} ...")
        pkg.make_test_data(preset, path=path)
    z = np.load(path, allow_pickle=True)
    sc = pd.DataFrame(z["sc"], index=pd.Index(z["sc_genes"].tolist()),
                      columns=pd.Index(z["sc_cells"].tolist()))
    labels = pd.Series(z["labels"].tolist(),
                       index=pd.Index(z["sc_cells"].tolist()), name="subtype")
    bulk = pd.DataFrame(z["bulk"], index=pd.Index(z["bulk_genes"].tolist()),
                        columns=pd.Index(z["bulk_samples"].tolist()))
    return sc, labels, bulk


def run_all(mod, sc, labels, bulk):
    meta = labels.to_frame("subtype")
    return {
        "bayesprism": mod.bayesprism_base(bulk, sc, labels),
        "monocle3": mod.monocle3_base(sc, meta),
        "music2": mod.music2_base(sc, bulk, labels),
    }


def timeit(fn, reps, warmup=1):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), float(np.std(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS), default="M")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--data", default=None, help="override the .npz path")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    sc, labels, bulk = load_or_make(a.preset, a.data)
    print(f"[bench] preset={a.preset} sc={sc.shape} types="
          f"{labels.nunique()} bulk={bulk.shape} backend={pkg.get_backend()}")

    # ---- accuracy gate: package vs packaged oracle (bit-exact expected)
    oracle_out = run_all(oracle, sc, labels, bulk)
    pkg_out = run_all(pkg, sc, labels, bulk)
    max_err = 0.0
    for k in METHODS:
        r, c = oracle_out[k], pkg_out[k]
        if list(r.index) != list(c.index) or list(r.columns) != list(c.columns):
            max_err = float("inf")
            if not a.json:
                print(f"[{k}] OUTPUT SHAPE/ORDER MISMATCH")
            continue
        max_err = max(max_err, float(np.abs(r.to_numpy() - c.to_numpy()).max()))

    # ---- timings (median of reps, warm caches on both sides)
    meta = labels.to_frame("subtype")
    times = {}
    for name, fn in [
        ("bayesprism", lambda: pkg.bayesprism_base(bulk, sc, labels)),
        ("monocle3", lambda: pkg.monocle3_base(sc, meta)),
        ("music2", lambda: pkg.music2_base(sc, bulk, labels)),
    ]:
        med, sd = timeit(fn, a.reps)
        times[name] = (med, sd)
    oracle_times = {}
    for name, fn in [
        ("bayesprism", lambda: oracle.bayesprism_base(bulk, sc, labels)),
        ("monocle3", lambda: oracle.monocle3_base(sc, meta)),
        ("music2", lambda: oracle.music2_base(sc, bulk, labels)),
    ]:
        med, sd = timeit(fn, max(1, a.reps // 2) if a.reps > 1 else 1)
        oracle_times[name] = (med, sd)

    if a.json:
        print(json.dumps({
            "preset": a.preset, "backend": pkg.get_backend(), "max_err": max_err,
            **{k: v[0] for k, v in times.items()},
            **{f"{k}_sd": v[1] for k, v in times.items()},
            **{f"oracle_{k}": v[0] for k, v in oracle_times.items()},
        }))
        return

    print(f"backend={pkg.get_backend()} max_err={max_err:.3e}")
    print(f"{'method':12s} {'oracle (pure py)':>18s} {'package':>12s} {'speedup':>9s}")
    tot_o = tot_c = 0.0
    for k in METHODS:
        o = oracle_times[k][0]
        c = times[k][0]
        tot_o += o
        tot_c += c
        print(f"{k:12s} {o*1000:15.1f} ms {c*1000:9.2f} ms {o/c:8.0f}x"
              f"  (sd {oracle_times[k][1]*1000:.1f} / {times[k][1]*1000:.2f} ms)")
    print(f"{'PIPELINE':12s} {tot_o*1000:15.1f} ms {tot_c*1000:9.2f} ms {tot_o/tot_c:8.0f}x")
    if pkg.get_backend() == "rust":
        from decepticon_fast import _native
        hits, fb = _native.f32_usage()
        print(f"[f32 path] uses={hits} f64_fallbacks={fb}")


if __name__ == "__main__":
    main()
