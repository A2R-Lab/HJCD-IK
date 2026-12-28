"""PyRoki baseline (the authors' benchmark/baseline_bench.py solver) on the open-world targets of
collect.py, same tool frame (panda_grasptarget of csrc/urdf/panda.urdf). Batch = number of initial seeds."""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT / "benchmark"))
    bench = importlib.import_module("baseline_bench")
    print("[pyroki] jax", jax.__version__, "devices", jax.devices())
    method = "pyroki-" + jax.default_backend()
    beam = bench.PyrokiIkBeamHelper("panda_grasptarget", urdf_path=str(ROOT / "csrc/urdf/panda.urdf"))
    targets = np.array(json.loads(Path(args.targets).read_text(encoding="utf-8")), dtype=np.float32)
    with open(args.out, "w", encoding="utf-8") as out:
        for batch in (1, 10, 100, 1000, 2000):
            solve = bench.make_batched_pyroki_ik(batch, beam)
            for i, t in enumerate(targets):
                wxyz, pos = jnp.asarray(t[None, 3:7]), jnp.asarray(t[None, :3])
                jax.block_until_ready(solve(wxyz, pos))
                t0 = time.perf_counter()
                q = jax.block_until_ready(solve(wxyz, pos))
                ms = (time.perf_counter() - t0) * 1e3
                out.write(json.dumps({
                    "method": method, "scene": "open", "index": i, "batch": batch, "ms": ms,
                    "target": [float(v) for v in t], "q": [float(v) for v in np.asarray(q)[0]],
                    "pos_mm": None, "ori_rad": None}) + "\n")
            print("[pyroki] seeds", batch, "done", flush=True)


if __name__ == "__main__":
    main()
