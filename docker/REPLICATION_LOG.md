---
venue: IROS
year: 2026
repo: a2r-lab__HJCD-IK
url: https://github.com/a2r-lab/HJCD-IK
commit: 6f7662e
paper: "HJCD-IK: GPU-Accelerated Inverse Kinematics through Batched Hybrid Jacobian Coordinate Descent"
languages: C++, CUDA, Python
ros: none
upstream_docker: none
replication_files: Dockerfile, Dockerfile.dockerignore, docker/ (REPLICATION.md, run_demo.sh, collect.py, collect_pyroki.py, verify.py)
base_image: ubuntu:24.04 (CUDA 12.5 compiler from NVIDIA's apt repository)
gpu_required: "yes"
data: bundled (100 Halton poses from the solver's own sampler; MotionBenchMaker box_panda, 100 problems)
demo: runs the authors' harness on the Table I (open world) and Table II (box_panda) Panda protocols, then checks every returned joint vector with our own forward kinematics, joint limits and sphere/obstacle test
run_command: docker build -t osrr/a2r-lab__hjcd-ik:demo . && docker run --init --rm --gpus all osrr/a2r-lab__hjcd-ik:demo
result: partial
result_detail: "Current code, checked with our own kinematics: 100 % solved for every batch >= 10 in both scenes, all in joint limits, box_panda free of obstacles; one criterion item missed: mean open-world error at B=1000 is 1.81e-4 mm, over ten times the paper's 1.60e-5 (median 3e-6 mm). The paper's tag gives 90/96/99/99/100 % on box_panda (paper 89/98/100/100/100). On this GPU faster than PyRoki at every batch >= 10"
fixes: "submodules fetched at their pinned commits in the Dockerfile; GPU list fixed to Pascal-Ada because native uses the compiler's default architecture when there is no GPU at build time; tag iros-2026: undeclared yaml-cpp, Eigen3 and nlohmann-json installed, header generated with its own bootstrap script (its committed fallback header gives wrong poses)"
image_size: 354 MB (optional stages, paper tag 1.4 GB, PyRoki 8.2 GB)
build_minutes: 5
work_minutes: 68
date: "2026-12-27"
---

## Summary

HJCD-IK solves inverse kinematics on the GPU: many candidates per target pose, a coordinate-descent phase, then Levenberg-Marquardt. We ran the current code and the paper's tag `iros-2026` on a Quadro P3000 (Pascal, 6 GB; the paper used an RTX 4060) and recomputed every pose error ourselves. The solver does what the paper says: from 10 candidates on, all 200 problems are solved, with errors far below any practical need. The result is `partial` because our criterion, written before the first run, also asked for mean errors within ten times the paper's, and one open-world value missed that.

## Repository

Python package with a CUDA kernel, tests, documentation and a benchmark harness. HEAD is later than the paper: the solver and the collision handling changed. The tag is the authors' "IROS 2026 version". Our notes are in `docker/REPLICATION.md`.

## Steps

1. Criterion saved before the first build.
2. HEAD: CUDA 12.5 (the paper's version, and it still supports Pascal), GPUs 61, 75, 86 and 89. It built and ran the first time, with the committed Panda header. No upstream file changed.
3. The harness reports the solver's own errors, so `docker/collect.py` repeats its loop (one warm-up call, one timed call) and stores the joint vectors. `docker/verify.py` checks them with NumPy in float64: kinematics and limits from `panda.urdf`, foam spheres (base excluded) against the boxes and cylinders. Self-collision is not checked.
4. Tag: CMake stopped on `yaml-cpp`, then on `Eigen3`. Our first build skipped code generation and used the committed fallback header; every pose was wrong (about 1 m). That was our shortcut, not the authors' recipe. With the tag's `scripts/bootstrap.sh` (GRiDCodeGenerator 78312a6) and code generation the tag works.
5. Baseline: PyRoki with JAX 0.7.2 runs on this GPU, through the solver class of the authors' `baseline_bench.py`, on the same targets and tool frame. Its first run failed on the ownership of a cached git folder (fixed in the image). cuRobo and IKFlow were not run.

## Result

First run of HEAD, our own errors (success: under 5 mm and 0.05 rad; for box_panda also free of obstacles):

| B | open: success | mean mm (paper) | median mm | box_panda: success (paper) | mean mm (paper) |
|---|---|---|---|---|---|
| 1 | 95 % | 6.1 (7.04e-2) | 3.5e-6 | 96 % (89) | 6.8e-1 (8.17) |
| 10 | 100 % | 4.3e-4 (1.21e-4) | 2.6e-6 | 100 % (98) | 3.8e-6 (7.11e-4) |
| 100 | 100 % | 1.80e-4 (2.25e-5) | 2.5e-6 | 100 % (100) | 3.2e-6 (8.83e-5) |
| 1000 | 100 % | **1.81e-4** (1.60e-5) | 3.1e-6 | 100 % (100) | 3.5e-6 (2.03e-5) |
| 2000 | 100 % | 1.40e-4 (1.81e-5) | 2.8e-6 | 100 % (100) | 3.5e-6 (1.71e-5) |

- **Missed item:** open world, B=1000, limit 1.6e-4 mm. Targets 53 and 38 of the 100 make up almost all of the mean. The solver is not deterministic: over five runs B=1000 missed the limit three times (0.77e-4 to 1.86e-4) and B=2000 once (2.31e-4). The demo therefore prints `RESULT: FAIL` or `PASS` depending on the run; the last run of the final image printed `FAIL` for this item only.
- All other items passed: joint limits 100 %, mean orientation error at most 1.0e-7 rad for B >= 100, and the solver's own position error equals ours to within 1e-8 mm. The smallest obstacle clearance was 1.05 mm.
- **Tag iros-2026**, same check: open world 96 / 100 / 100 / 100 / 100 %, mean 6.9e-5, 1.26e-4 and 1.30e-4 mm for B = 100, 1000, 2000 (three to eight times the paper). box_panda 90 / 96 / 99 / 99 / 100 % against the paper's 89 / 98 / 100 / 100 / 100. Its mean box_panda error stays near 0.07 mm for B >= 100, far above the paper's 1e-5 to 1e-4 mm, while the median is 4e-6 to 5e-6 mm.
- **Time** (this GPU, not comparable with the paper's milliseconds; load average 0.8 to 2, GPU reserved for this work): HEAD open world, median 2.4 ms at B=10 and 2.9 ms at B=2000 (ratio 1.18, paper 1.14), so nearly flat. box_panda grows more, 2.8 to 4.6 ms (1.6).
- **Against PyRoki**, open world, mean ms and mean mm:

| B | HJCD-IK | PyRoki |
|---|---|---|
| 10 | 3.9 ms, 4.3e-4 mm, 100 % | 8.4 ms, 6.9 mm, 93 % |
| 100 | 4.0 ms, 1.8e-4 mm, 100 % | 9.6 ms, 8.5e-2 mm, 99 % |
| 1000 | 4.4 ms, 1.8e-4 mm, 100 % | 18.2 ms, 1.6e-4 mm, 100 % |
| 2000 | 5.2 ms, 1.4e-4 mm, 100 % | 25.8 ms, 1.3e-4 mm, 100 % |

HJCD-IK is 2.2 to 5 times faster. Its mean error is lower only up to B=100; at 1000 and 2000 the means are about equal, and its median is about 40 times lower (3e-6 against 1.2e-4 mm).

## How to reproduce

    git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/a2r-lab__HJCD-IK.git
    cd a2r-lab__HJCD-IK
    docker build -t osrr/a2r-lab__hjcd-ik:demo .
    docker run --init --rm --gpus all osrr/a2r-lab__hjcd-ik:demo

An NVIDIA GPU is required (Pascal or newer; tested only on Pascal). The run takes about 25 seconds. The commands for the tag and for PyRoki are in `docker/REPLICATION.md`.

## Limitations / notes

- Not run: cuRobo, IKFlow, Fetch, the 12 to 24 DoF arms (Table III) and the diversity comparison with TRAC-IK (Table IV). The speed claim is tested only against PyRoki, open world, and with today's PyRoki, not the paper's version.
- In our PyRoki run "batch" is the number of initial seeds, as in the authors' script. HJCD-IK and PyRoki ran in separate sessions of the same evening.
- The mean at B=1 comes from the few failed targets, so it changes a lot between runs (box_panda 0.006 to 0.7 mm).
- Our obstacle check uses the solver's sphere shapes and finger positions (+/-40 mm). The harness also applied the paper's hand model (+/-65 mm) to HEAD: 100 % free at every batch.

## Reviewer note (2026-12-27)

All pose errors recomputed from the stored joint vectors with forward kinematics from Franka's published dimensions instead of the URDF; success rates, means and medians of HEAD, the tag and PyRoki agree with the tables, and the five runs miss the B=1000 limit three times. Joint limits hold for the URDF, whose joint 5 limit is 2.8975 rad; Franka gives 2.8973 rad, and 8 of the 1000 answers exceed that by at most 0.0002 rad. The obstacle check was not repeated.

## Test of this branch

2026-12-28, on a second computer: RTX 3090 (24 GB, driver 595), 2 CPU cores for the container, upstream `main` still at 6f7662e.
The computer was shared (load average 5 to 15, up to 7 GB of GPU memory used by others), so times are only indicative.
The demo image builds in about 4 minutes (364 MB), the image of the tag in 4.5 minutes (1.4 GB). The PyRoki image was not built again.

**Current code, five runs of the default demo** (own check, mean position error in mm):

| B | open: success | mean mm, runs 1 to 5 | box_panda: success | mean mm, range |
|---|---|---|---|---|
| 1 | 99 % | 1.02 in all | 100 % | 3.3e-5 to 7.1e-5 |
| 10 | 100 % | 4.5e-4 in all | 100 % | 3.8e-6 to 3.9e-6 |
| 100 | 100 % | 2.0e-4 in all | 100 % | 2.7e-6 to 3.0e-6 |
| 1000 | 100 % | 1.34e-4, 1.34e-4, 1.34e-4, 1.27e-4, **1.76e-4** | 100 % | 2.7e-6 to 3.0e-6 |
| 2000 | 100 % | **2.14e-4**, 1.66e-4, 1.65e-4, 1.66e-4, **2.14e-4** | 100 % | 3.1e-6 to 3.2e-6 |

- Two of the five runs ended with `RESULT: FAIL`, for the mean open-world error only (bold: above ten times the paper's value). All other items passed in all runs; the smallest obstacle clearance was 0.41 mm.
- Quietest run: median 1.8 ms at B=10 and 1.9 ms at B=2000 (open world), 2.0 and 2.3 ms (box_panda).
- **Where the mean comes from.** Targets 53 and 38 make up 92 to 98 % of it for B >= 100, as on the first computer. Every such answer with an error above 1e-4 mm belongs to one of five targets (53, 38, 11, 24, 80). In all of them the arm is close to stretched: the smallest singular value of the Jacobian is 0.017 to 0.023 (median of the other answers 0.13), and in the answers we looked at 86 to 98 % of the remaining error lies along the one direction in which the tool can hardly move. A joint limit is not the common property. Other targets with an equally small singular value (4, 60, 73) are solved to 1e-5 mm, so this is a hint, not a full explanation.

**Tag iros-2026, three runs**, same targets: open world 96 / 100 / 100 / 100 / 100 %, box_panda 90 / 100 / 100 / 100 / 100 % (paper 89 / 98 / 100 / 100 / 100) in every run. The mean box_panda error is 1.1e-4 to 1.4e-4 mm at B=100, 1.8e-4 to 4.2e-4 at 1000 (4.0e-5 in a fourth run, with a second build) and about 8e-5 at 2000. The 0.07 mm and the 96 / 99 / 99 % of the first computer did not appear here; we do not know why.

**Generator commit of the tag.** We built the tag twice in the same way, only with another GRiDCodeGenerator commit. With 78312a6, which `scripts/bootstrap.sh` selects, the results are the ones above. With 272f66c, which the submodules pin, both builds finish without an error, but 0 % is solved and the mean error is 0.8 to 1.1 m. The two headers differ in the forward kinematics, where the fixed tool transform is applied.

**Dependencies of the tag.** Without the packages, the build stops on `yaml-cpp` (`CMakeLists.txt`, line 32), then `Eigen3` (line 33), then `nlohmann/json.hpp` (`src/collision/prrtc_env_from_json.hpp`, line 3). The third one was missing in our first notes. The current code needs none of them.

**Fallback header of the tag.** `pip install` generates the header (`HJCDIK_AUTO_CODEGEN=ON` in `pyproject.toml`), and a plain CMake build without it prints a warning. The current code stops with an error.

**Correction: `native` without a GPU.** The build does not fail. `nvcc` warns "Cannot find valid GPU for '-arch=native', default arch is used". That package gives the same results on the RTX 3090, but its first call takes 7.6 s instead of 0.1 to 0.2 s.

**Final test**, both images from a fresh clone of this branch: the demo ended with `RESULT: FAIL` for the same single item (B=1000, 1.71e-4 mm; 1.78e-4 at B=2000), so 3 of 6 runs in total. All success rates of the current code and of the tag were as above.

Not checked here: PyRoki, self-collision, and everything listed above as not run.
