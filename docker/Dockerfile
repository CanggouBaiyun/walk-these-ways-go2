FROM nvidia/cuda:12.8.0-devel-ubuntu22.04 AS toolchain

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl git ninja-build pkg-config \
        libaio-dev libopenblas-dev libssl-dev \
        libegl1 libgl1 libglib2.0-0 libvulkan1 libx11-6 \
        libxcursor1 libxi6 libxinerama1 libxrandr2 unzip \
    && rm -rf /var/lib/apt/lists/*

# The archived installer contains Python 3.8 directly, avoiding an additional
# conda solve. The checksum is published in https://repo.anaconda.com/miniconda/.
ARG MINICONDA_INSTALLER=Miniconda3-py38_23.11.0-2-Linux-x86_64.sh
ARG MINICONDA_SHA256=cb908ddbd603d789d94076ea4dd3f8517b15866719e007725dca778a8dfab823
RUN curl --fail --show-error --location --retry 3 \
        "https://repo.anaconda.com/miniconda/${MINICONDA_INSTALLER}" \
        --output /tmp/miniconda.sh \
    && echo "${MINICONDA_SHA256}  /tmp/miniconda.sh" | sha256sum --check - \
    && bash /tmp/miniconda.sh -b -p /opt/conda \
    && rm /tmp/miniconda.sh

ENV PATH=/opt/conda/bin:${PATH}
ENV CUDA_HOME=/usr/local/cuda
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements-toolchain.txt /tmp/requirements-toolchain.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements-toolchain.txt \
    && python -c 'import sys; assert sys.version_info[:2] == (3, 8); print(sys.version)' \
    && nvcc --version

COPY cuda_smoke.cu /opt/wtw/cuda_smoke.cu
COPY check_toolchain_env.sh /opt/wtw/check_toolchain_env.sh
WORKDIR /workspace
CMD ["/bin/bash"]
