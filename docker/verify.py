"""Independent check of stored IK answers (numpy, float64; nothing of hjcdik or GRiD is used).

Forward kinematics and joint limits come from csrc/urdf/panda.urdf. For the collision scene the foam
spheres of every link except the base are tested against the boxes and (exact, finite) cylinders of
tests/mb_problems.json. Self-collision is not tested.
"""
import argparse
import json
import sys
import xml.etree.ElementTree as ET  # nosec B405 - trusted files of this repository
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOL = "panda_grasptarget"
# Camera-ready mean position errors (mm), Tables I and II; the gate allows ten times these values.
PAPER_MM = {"open": {100: 2.25e-5, 1000: 1.60e-5, 2000: 1.81e-5},
            "box_panda": {100: 8.83e-5, 1000: 2.03e-5, 2000: 1.71e-5}}


def vec(text):
    return np.array([float(v) for v in text.split()])


def rot_axis(axis, a):
    x, y, z = axis / np.linalg.norm(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def rot_quat(w, x, y, z):
    v = np.array([x, y, z])
    n = np.linalg.norm(v)
    return np.eye(3) if n == 0 else rot_axis(v, 2 * np.arctan2(n, w))


def rigid(r, p):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, p
    return t


def load_robot():
    joints = []
    for j in ET.parse(ROOT / "csrc/urdf/panda.urdf").getroot().findall("joint"):  # nosec B314
        o = j.find("origin")
        r, p, y = vec(o.get("rpy", "0 0 0"))
        rot = rot_axis(np.array([0, 0, 1.0]), y) @ rot_axis(np.array([0, 1.0, 0]), p) @ rot_axis(np.array([1.0, 0, 0]), r)
        moving = j.get("type") != "fixed"
        lim = j.find("limit")
        joints.append({"parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
                       "t": rigid(rot, vec(o.get("xyz", "0 0 0"))),
                       "axis": vec(j.find("axis").get("xyz")) if moving else None,
                       "limit": (float(lim.get("lower")), float(lim.get("upper"))) if moving else None})
    return joints


def link_frames(joints, q):
    frames, it = {"panda_link0": np.eye(4)}, iter(q)
    for j in joints:  # the URDF lists the joints from base to tool
        if j["parent"] not in frames:
            continue
        t = frames[j["parent"]] @ j["t"]
        if j["axis"] is not None:
            t = t @ rigid(rot_axis(j["axis"], next(it)), np.zeros(3))
        frames[j["child"]] = t
    return frames


def pose_error(t, target):
    r = rot_quat(*target[3:7]).T @ t[:3, :3]
    s = 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return 1e3 * np.linalg.norm(t[:3, 3] - np.array(target[:3])), np.arctan2(np.linalg.norm(s), (np.trace(r) - 1) / 2)


def load_spheres():
    out = []
    path = ROOT / "external/foam/assets/panda/smaller_panda_spherized.urdf"
    for link in ET.parse(path).getroot().findall("link"):  # nosec B314
        for c in link.findall("collision"):
            o = c.find("origin")
            if link.get("name") != "panda_link0":
                out.append((link.get("name"), vec(o.get("xyz")) if o is not None else np.zeros(3),
                            float(c.find("geometry/sphere").get("radius"))))
    return out


def clearance(frames, spheres, obstacles):
    """Smallest signed distance (m) between a robot sphere and an obstacle surface."""
    centers = np.array([(frames[n] @ np.append(c, 1))[:3] for n, c, _ in spheres])
    radii = np.array([r for _, _, r in spheres])
    best = np.inf
    for kind, shapes in obstacles.items():
        for o in (shapes.values() if isinstance(shapes, dict) else shapes):
            pose = o["pose"]
            local = (centers - np.array(pose[:3])) @ rot_quat(*pose[3:7])
            if kind == "cuboid":
                d = np.abs(local) - np.array(o["dims"]) / 2
            elif kind == "cylinder":
                d = np.stack([np.linalg.norm(local[:, :2], axis=1) - o["radius"],
                              np.abs(local[:, 2]) - o.get("height", o.get("length")) / 2], axis=1)
            else:
                raise ValueError("obstacle type " + kind)
            dist = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(axis=1), 0)
            best = min(best, float((dist - radii).min()))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--gate", action="store_true", help="apply the pass criterion to the hjcd-current rows")
    args = ap.parse_args()
    joints, spheres = load_robot(), load_spheres()
    limits = np.array([j["limit"] for j in joints if j["limit"]])
    problems = json.loads((ROOT / "tests/mb_problems.json").read_text(encoding="utf-8"))["problems"]["box_panda"]

    groups = defaultdict(list)
    for name in args.files:
        for line in Path(name).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            row = {"ms": r["ms"], "got": r["q"] is not None and bool(np.isfinite(r["q"]).all()), "ok": False}
            if row["got"]:
                q = np.array(r["q"])
                frames = link_frames(joints, q)
                row["mm"], row["rad"] = pose_error(frames[TOOL], r["target"])
                row["lim"] = bool(((q >= limits[:, 0] - 1e-6) & (q <= limits[:, 1] + 1e-6)).all())
                row["diff"] = abs(row["mm"] - r["pos_mm"]) if r["pos_mm"] is not None else np.nan
                row["pose"] = row["mm"] < 5 and row["rad"] < 0.05
                row["clear"] = clearance(frames, spheres, problems[r["index"]]["obstacles"]) \
                    if r["scene"] == "box_panda" else np.inf
                row["ok"] = bool(row["pose"] and row["clear"] >= 0)
            groups[r["method"], r["scene"], r["batch"]].append(row)

    print("own check: ok% = pose < 5 mm and < 0.05 rad, and (box_panda) no sphere/obstacle overlap")
    print(f"{'method':13s} {'scene':9s} {'B':>5s} {'n':>4s} {'none':>4s} {'ok%':>6s} {'pose%':>6s} {'mean mm':>9s} "
          f"{'median mm':>9s} {'mean rad':>9s} {'limits%':>7s} {'|own-solver| mm':>15s} {'min clear mm':>12s} "
          f"{'median ms':>9s} {'mean ms':>8s}")
    fails = []
    table = {}
    for (method, scene, batch), rows in sorted(groups.items()):
        got = [r for r in rows if r["got"]]
        n = len(rows)
        s = {"ok": 100 * sum(r["ok"] for r in rows) / n, "pose": 100 * sum(r.get("pose", False) for r in rows) / n,
             "mm": np.mean([r["mm"] for r in got]), "med": np.median([r["mm"] for r in got]),
             "rad": np.mean([r["rad"] for r in got]), "lim": 100 * np.mean([r["lim"] for r in got]),
             "diff": max(r["diff"] for r in got), "clear": 1e3 * min(r["clear"] for r in got),
             "ms": np.median([r["ms"] for r in rows]), "avg": np.mean([r["ms"] for r in rows])}
        table[method, scene, batch] = s
        print(f"{method:13s} {scene:9s} {batch:5d} {n:4d} {n - len(got):4d} {s['ok']:6.1f} {s['pose']:6.1f} {s['mm']:9.2e} "
              f"{s['med']:9.2e} {s['rad']:9.2e} {s['lim']:7.1f} {s['diff']:15.1e} {s['clear']:12.2f} "
              f"{s['ms']:9.2f} {s['avg']:8.2f}")
        if method != "hjcd-current":
            continue
        need = {"open": {1: 90}, "box_panda": {1: 0, 10: 95}}[scene].get(batch, 99 if scene == "open" else 98)
        checks = {f"ok% >= {need}": s["ok"] >= need, "joint limits": s["lim"] == 100, "own-solver <= 1e-3 mm": s["diff"] <= 1e-3}
        if batch in PAPER_MM[scene]:
            checks["mean mm <= 10x paper"] = s["mm"] <= 10 * PAPER_MM[scene][batch]
            if scene == "open":
                checks["mean rad <= 1e-6"] = s["rad"] <= 1e-6
        fails += [f"{scene} B={batch}: {name}" for name, good in checks.items() if not good]
    if args.gate:
        key = ("hjcd-current", "open")
        if not table[(*key, 1)]["mm"] >= 100 * table[(*key, 2000)]["mm"]:
            fails.append("open: error at B=1 not 100x that at B=2000")
        for f in fails:
            print("[demo] missed:", f)
        print("[demo] RESULT:", "FAIL" if fails else "PASS")
        sys.exit(bool(fails))


if __name__ == "__main__":
    main()
