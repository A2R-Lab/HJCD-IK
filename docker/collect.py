"""Run the paper's protocol and store every returned joint vector (one JSON line per query).

--api current: the Solver class of this revision; --api paper: the functions of the tag iros-2026.
As in the authors' harness: one target per call, one warm-up call, then one timed call.
"""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BATCHES = (1, 10, 100, 1000, 2000)


def current_api():
    hjcdik = importlib.import_module("hjcdik")
    solver = hjcdik.Solver()

    def world(problem):
        solver.set_world(**hjcdik.worlds.from_mbm_problem(problem))

    def solve(target, batch, collision, _index):
        res = solver.solve(target, batch_size=batch, num_solutions=1, collision="hard" if collision else None)[0]
        if not res.count:
            return None
        return res.q[0], res.pos_err_mm[0], res.ori_err_rad[0]

    return (lambda n: solver.sample_targets(n, seed=0)), world, solve


def paper_api(problems_text):
    hjcdik = importlib.import_module("hjcdik")

    def solve(target, batch, collision, index):
        res = hjcdik.generate_solutions(
            target, batch_size=batch, num_solutions=1, collision_free=collision,
            problems_json_text=problems_text if collision else "", problem_set_name="box_panda",
            problem_idx=index if collision else -1, write_stats=False)
        if not int(res.get("count", 1)):
            return None
        return res["joint_config"][0], res["pos_errors"][0], res["ori_errors"][0]

    return (lambda n: hjcdik.sample_targets(n, seed=0)), (lambda _problem: None), solve


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--api", choices=("current", "paper"), default="current")
    ap.add_argument("--num-targets", type=int, default=100)
    ap.add_argument("--targets", help="JSON list of open-world targets (default: the solver's Halton sampler)")
    ap.add_argument("--targets-out", help="write the open-world targets used")
    ap.add_argument("--out", default="-")
    args = ap.parse_args()

    text = (ROOT / "tests" / "mb_problems.json").read_text(encoding="utf-8")
    sample, set_world, solve = current_api() if args.api == "current" else paper_api(text)
    sys.path.insert(0, str(ROOT / "benchmark"))
    bench = importlib.import_module("hjcd_ik_bench" if args.api == "current" else "ik_benchmark")

    if args.targets:
        targets = json.loads(Path(args.targets).read_text(encoding="utf-8"))[: args.num_targets]
    else:
        targets = [[float(v) for v in t] for t in sample(args.num_targets)]
    if args.targets_out:
        Path(args.targets_out).write_text(json.dumps(targets), encoding="utf-8")

    problems = json.loads(text)["problems"]["box_panda"][: args.num_targets]
    jobs = [("open", i, t, None) for i, t in enumerate(targets)]
    for i, inst in enumerate(problems):
        goal = bench.goal_pose_wxyz(inst)
        jobs.append(("box_panda", i, bench.build_target_cylinder_pose(inst, goal[:3], eps=1e-4), inst))

    out = sys.stdout if args.out == "-" else open(args.out, "w", encoding="utf-8")
    for scene, i, target, inst in jobs:
        if inst is not None:
            set_world(inst)
        for batch in BATCHES:
            solve(target, batch, inst is not None, i)
            t0 = time.perf_counter()
            ans = solve(target, batch, inst is not None, i)
            ms = (time.perf_counter() - t0) * 1e3
            out.write(json.dumps({
                "method": "hjcd-" + args.api, "scene": scene, "index": i, "batch": batch, "ms": ms,
                "target": [float(v) for v in target], "q": None if ans is None else [float(v) for v in ans[0]],
                "pos_mm": None if ans is None else float(ans[1]),
                "ori_rad": None if ans is None else float(ans[2])}) + "\n")
    out.flush()


if __name__ == "__main__":
    main()
