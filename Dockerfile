FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates git curl wget build-essential cmake ninja-build pkg-config \
    python3 python3-dev python3-venv python-is-python3 util-linux unzip xz-utils \
    libgl1 libx11-6 libxext6 libxrender1 libxt6 libsm6 libice6 zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /demo
COPY scripts/build.sh /demo/scripts/build.sh
CMD ["bash"]
