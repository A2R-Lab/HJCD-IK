# HJCD-IK (IROS 2026) - headless replication image. Needs an NVIDIA GPU at run time, not at build time.
#
#   docker build -t osrr/a2r-lab__hjcd-ik:demo .
#   docker run --init --rm --gpus all osrr/a2r-lab__hjcd-ik:demo
#
# Optional stages (see docker/REPLICATION.md):
#   docker build --target paper    -t osrr/a2r-lab__hjcd-ik:paper .      # tag iros-2026, the paper's code
#   docker build --target baseline -t osrr/a2r-lab__hjcd-ik:baseline .   # adds PyRoki (JAX, CUDA 12)
#
# The submodules are fetched here at the commits this revision pins, so a plain clone is enough.
# GPU list: Pascal (61) to Ada (89); newer cards use the PTX of 89. Change it with --build-arg CUDA_ARCHS=...
# (yaml-cpp and nlohmann-json are only needed by the tag iros-2026, not by this revision.)
FROM ubuntu:24.04 AS toolchain
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git g++ make python3 python3-dev python3-venv nlohmann-json3-dev libyaml-cpp-dev \
 && curl -fsSLo /root/keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
 && dpkg -i /root/keyring.deb && rm /root/keyring.deb \
 && apt-get update \
 && apt-get install -y --no-install-recommends cuda-nvcc-12-5 cuda-cudart-dev-12-5 cuda-cccl-12-5 libcurand-dev-12-5 \
 && rm -rf /var/lib/apt/lists/*
ENV PATH=/opt/venv/bin:/usr/local/cuda-12.5/bin:$PATH
ENV CUDA_PATH=/usr/local/cuda-12.5
RUN python3 -m venv /opt/venv \
 && pip install --no-cache-dir "cmake==3.31.6" "ninja==1.11.1.4" "scikit-build-core==0.11.6" "pybind11==3.0.1" "numpy==2.2.6"
ARG CUDA_ARCHS="61-real;75-real;86-real;89"
ENV CUDAARCHS=$CUDA_ARCHS CMAKE_BUILD_PARALLEL_LEVEL=2

FROM toolchain AS build
WORKDIR /opt/hjcd
COPY . .
ARG GRID_COMMIT=712df1c6d91e0c07ff5e482df3c5f703df364fb6
ARG GLASS_COMMIT=9e57178ca146fa1cecae7e27c22260603b993aa6
ARG FOAM_COMMIT=116928f71aaa7c40356d79c84d3c9ff1f4497d90
# Only the Panda sphere file of foam is needed (its mesh assets are large).
RUN rm -rf external && mkdir -p external/foam/assets/panda \
 && for m in GRiD:$GRID_COMMIT GLASS:$GLASS_COMMIT; do \
      d=external/${m%%:*}; git init -q $d \
      && git -C $d fetch -q --depth 1 https://github.com/A2R-Lab/${m%%:*}.git ${m##*:} \
      && git -C $d checkout -q FETCH_HEAD && rm -rf $d/.git || exit 1; done \
 && curl -fsSLo external/foam/assets/panda/smaller_panda_spherized.urdf \
      https://raw.githubusercontent.com/CoMMALab/foam/$FOAM_COMMIT/assets/panda/smaller_panda_spherized.urdf
RUN pip install --no-cache-dir --no-build-isolation --no-deps -v .

FROM toolchain AS paper
RUN apt-get update && apt-get install -y --no-install-recommends libeigen3-dev && rm -rf /var/lib/apt/lists/*
RUN git clone -q https://github.com/A2R-Lab/HJCD-IK.git /opt/hjcd \
 && git -C /opt/hjcd checkout -q --detach 637f4476715ea37c5f89464e2605d4754ea99a21
WORKDIR /opt/hjcd
# The tag's own recipe: its bootstrap script (which picks GRiDCodeGenerator 78312a6), then code generation
# for panda_grasptarget_hand during the build. That generator commit is needed: with the one pinned by the
# submodules (272f66c), or with the committed fallback header, every pose is wrong by about 1 m.
RUN bash scripts/bootstrap.sh \
 && pip install --no-cache-dir "sympy==1.13.3" "beautifulsoup4==4.13.4" "lxml==5.4.0" "packaging==25.0" \
 && pip install --no-cache-dir --no-build-isolation --no-deps -v . \
      -C "cmake.define.CMAKE_CUDA_ARCHITECTURES=$CUDAARCHS"
COPY docker/ docker/
RUN useradd -m demo
USER demo
CMD ["python3", "docker/collect.py", "--api", "paper", "--out", "-"]

FROM ubuntu:24.04 AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv libstdc++6 && rm -rf /var/lib/apt/lists/*
COPY --from=build /usr/local/cuda-12.5/lib64/libcudart.so.12* /usr/local/lib/
RUN ldconfig
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/hjcd /opt/hjcd
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /opt/hjcd
RUN useradd -m demo

FROM runtime AS baseline
RUN apt-get update && apt-get install -y --no-install-recommends git g++ python3-dev && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir "torch==2.7.1" --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir "jax[cuda12]==0.7.2" "numpy==2.2.6" pyyaml scipy tyro jaxtyping loguru robot_descriptions yourdfpy trimesh viser jaxlie jax_dataclasses \
      "jaxls @ git+https://github.com/brentyi/jaxls.git@50a58be88c5ef74532f09e3f55268b4f02c490e3" \
 && pip install --no-cache-dir --no-deps "pyroki @ git+https://github.com/chungmin99/pyroki.git@388e43e1fc0d0ee382968d3dd72970fd62a0450c"
ENV ROBOT_DESCRIPTIONS_CACHE=/opt/robot_descriptions XLA_PYTHON_CLIENT_PREALLOCATE=false
RUN python3 -c "import robot_descriptions.panda_description" && chmod -R a+rX /opt/robot_descriptions
# The cache is owned by root and read by the demo user (or any --user).
RUN git config --system --add safe.directory /opt/robot_descriptions/example-robot-data
USER demo
CMD ["python3", "docker/collect_pyroki.py", "--help"]

FROM runtime AS demo
USER demo
CMD ["bash", "docker/run_demo.sh"]
