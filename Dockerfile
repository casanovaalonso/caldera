# syntax=docker/dockerfile:1
#
# Container image for Basalt: the engine, the Python server and its venv on a
# ROCm HIP runtime.
#
# Build from the repository root:
#   docker build -t basalt .
#
# Override target architectures for a smaller/faster build:
#   docker build --build-arg BASALT_HIP_ARCHES="gfx1201" -t basalt .
#
# The host needs a supported RDNA GPU and the ROCm kernel driver (/dev/kfd,
# /dev/dri). Building needs no GPU: the engine is compiled offline for the
# configured BASALT_HIP_ARCHES. On SELinux-enforcing hosts (Fedora, Bazzite)
# running rootless Podman, pass `--security-opt label=disable` so the container
# can mmap the /dev/kfd doorbell during HSA queue creation.
#
# The tree inside the image is a release archive's, with the venv already
# installed: bin/, serve/, tools/, data/ and .venv/ under one top directory. A
# binary finds its install root as the directory above itself, and reads the
# expert profiles from <install root>/data/profiles, execs the python of
# <install root>/.venv for `basalt serve` and looks for the basalt-vision
# sidecar beside itself. The top directory is the same fixed path in both stages
# because the venv's own scripts name it absolutely.
#
# Mounts:
#   /data    basalt_config.json (v2; tools/migrations/config_v1_to_v2.py converts
#            an older file) and, since HOME is pinned there, the server's folder
#            per model under ~/.cache/basalt: its engine log and, when the
#            conversation disk tier is on, that tier
#   /models  the .basalt model files

ARG ROCM_TAG=10.2.0-full

# ------------------------------------------------------------------ build stage
FROM rocm/dev-ubuntu-24.04:${ROCM_TAG} AS builder

# Models built into the image (cmake -DBASALT_MODELS): "all" builds every model; a semicolon list of
# architecture ids from BASALT_BUILTIN_MODELS (see cmake/models.cmake) builds only those, for hosts that serve a subset.
ARG BASALT_MODELS=all

# Target RDNA architectures passed to CMake (-DBASALT_HIP_ARCHES).
ARG BASALT_HIP_ARCHES="gfx1201;gfx1200;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1030"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates cmake git ninja-build python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/basalt
COPY . /opt/basalt/

RUN cmake -S . -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH="/opt/rocm" \
        -DBASALT_BACKEND=HIP \
        -DBASALT_MODELS="${BASALT_MODELS}" \
        -DBASALT_HIP_ARCHES="${BASALT_HIP_ARCHES}" \
    && cmake --build build -j"$(nproc)" \
    && python3 -m venv .venv \
    && .venv/bin/pip install --no-cache-dir -r requirements.txt

# ----------------------------------------------------------------- final stage
FROM rocm/dev-ubuntu-24.04:${ROCM_TAG}

# python3 is what the venv's python points at; the FFmpeg libraries are loaded at
# run time for video input.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates libavcodec60 libavformat60 libavutil58 libswscale7 python3 \
    && rm -rf /var/lib/apt/lists/* \
    && find /opt/rocm/ -maxdepth 2 -type d -name lib > /etc/ld.so.conf.d/rocm.conf \
    && ldconfig

WORKDIR /opt/basalt

# The runtime tree: the binaries, the server and the tools it imports, the data/
# the engine reads, the venv, and the licences.
COPY --from=builder /opt/basalt/.venv            /opt/basalt/.venv
COPY --from=builder /opt/basalt/bin              /opt/basalt/bin
COPY --from=builder /opt/basalt/serve            /opt/basalt/serve
COPY --from=builder /opt/basalt/tools            /opt/basalt/tools
COPY --from=builder /opt/basalt/data             /opt/basalt/data
COPY --from=builder /opt/basalt/requirements.txt \
                  /opt/basalt/requirements.txt
COPY --from=builder /opt/basalt/LICENSE \
                  /opt/basalt/THIRD_PARTY_LICENSES \
                  /opt/basalt/

ENV HOME=/data \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/basalt/bin:$PATH

# Serve the config from the /data mount, bound to 0.0.0.0 so a mapped port
# reaches the server (loopback is the built-in default). Arguments given after
# the image name follow the entrypoint, e.g. --api-key KEY. The served port is
# server.port (8080) and the host mapping has to match it.
EXPOSE 8080

ENTRYPOINT ["basalt", "serve", "--config", "/data/basalt_config.json", "--host", "0.0.0.0"]
