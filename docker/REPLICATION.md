# Docker replication notes

(This file covers only the added Docker files.)

- `Dockerfile` (stage `demo`, default): CUDA 12.5 build of this revision for Pascal to Ada, about 0.35 GB.
  `docker build -t osrr/a2r-lab__hjcd-ik:demo . && docker run --init --rm --gpus all osrr/a2r-lab__hjcd-ik:demo`
  Submodules are fetched at the pinned commits during the build; update the three `*_COMMIT` arguments with them.
- Stage `paper`: tag `iros-2026`, built with its own `scripts/bootstrap.sh` and code generation.
- Stage `baseline`: adds PyRoki (JAX, CUDA 12), 8 GB.
- `docker/run_demo.sh`: the authors' harness (open world, box_panda), then `collect.py` and `verify.py`.
  `OUT_DIR` keeps the results, `NUM_TARGETS` shortens the run. About 25 s on a Quadro P3000.
  Tested on a Quadro P3000 (Pascal) and an RTX 3090 (Ampere).
- `docker/collect.py`: same protocol, stores each joint vector. `--api paper` works with the tag.
- `docker/collect_pyroki.py`: the PyRoki solver of `benchmark/baseline_bench.py` on the same targets and tool frame.
- `docker/verify.py`: own numpy FK, joint limits and sphere/obstacle test. `--gate` prints PASS or FAIL: at least
  99 % (open world) or 98 % (box_panda) solved, and mean error at B >= 100 at most ten times the paper's.
  The mean depends on two or three hard targets and the solver is not deterministic, so that last test can
  change from run to run on the open-world set: on the RTX 3090, 3 of 6 runs ended with FAIL for this item only.
- No CPU path: the solver needs an NVIDIA GPU.

The tag and the baseline on the targets of a first run:

    docker run --init --rm --gpus all --user $(id -u) -e OUT_DIR=/out -v <dir>:/out osrr/a2r-lab__hjcd-ik:demo
    docker run --init --rm --gpus all --user $(id -u) -v <dir>:/out osrr/a2r-lab__hjcd-ik:paper \
      python3 docker/collect.py --api paper --targets /out/targets.json --out /out/tag.jsonl
    docker run --init --rm --gpus all --user $(id -u) -e HOME=/tmp -v <dir>:/out osrr/a2r-lab__hjcd-ik:baseline \
      python3 docker/collect_pyroki.py --targets /out/targets.json --out /out/pyroki.jsonl
    docker run --rm --user $(id -u) -v <dir>:/out osrr/a2r-lab__hjcd-ik:demo \
      python3 docker/verify.py /out/tag.jsonl /out/pyroki.jsonl
