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

FROM toolchain AS pytorch-build
ARG PYTORCH_COMMIT=63d5e9221bedd1546b7d364b5ce4171547db12a9
COPY requirements-pytorch.txt /tmp/requirements-pytorch.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements-pytorch.txt
RUN git init /opt/pytorch \
    && git -C /opt/pytorch remote add origin https://github.com/pytorch/pytorch.git \
    && git -C /opt/pytorch fetch --depth 1 origin "${PYTORCH_COMMIT}" \
    && git -C /opt/pytorch checkout --detach FETCH_HEAD \
    && test "$(git -C /opt/pytorch rev-parse HEAD)" = "${PYTORCH_COMMIT}" \
    && git -C /opt/pytorch submodule update --init --recursive --depth 1 --jobs 4
COPY pytorch-sm120.patch check_pytorch_arch.py /opt/wtw/
RUN git -C /opt/pytorch apply --check /opt/wtw/pytorch-sm120.patch \
    && git -C /opt/pytorch apply /opt/wtw/pytorch-sm120.patch \
    && python /opt/wtw/check_pytorch_arch.py /opt/pytorch

ARG WTW_MAX_JOBS=4
ENV MAX_JOBS=${WTW_MAX_JOBS}
ENV CMAKE_BUILD_PARALLEL_LEVEL=${WTW_MAX_JOBS}
ENV CMAKE_BUILD_TYPE=Release
ENV TORCH_CUDA_ARCH_LIST=12.0
ENV USE_CUDA=1
ENV USE_CUDNN=0
ENV USE_CUSPARSELT=0
ENV USE_DISTRIBUTED=0
ENV USE_KINETO=0
ENV BUILD_TEST=0
ENV _GLIBCXX_USE_CXX11_ABI=0
ENV PYTORCH_BUILD_VERSION=2.3.1+cu128sm120
ENV PYTORCH_BUILD_NUMBER=1
WORKDIR /opt/pytorch
# Keep partial native build outputs across retries; force CMake to refresh its
# configuration so changed environment flags are not silently ignored.
RUN --mount=type=cache,id=wtw-torch231-${PYTORCH_COMMIT}-cu128-sm120,target=/opt/pytorch/build,sharing=locked \
    python setup.py bdist_wheel --cmake --dist-dir=/opt/wheels
RUN python -c 'import hashlib, json, pathlib, subprocess; p=pathlib.Path("/opt/wtw/pytorch-sm120.patch"); print(json.dumps({"repository":"https://github.com/pytorch/pytorch", "commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(), "patch_sha256":hashlib.sha256(p.read_bytes()).hexdigest(), "version":"2.3.1+cu128sm120", "architecture":"sm_120", "cxx11_abi":False}, indent=2))' \
    > /opt/wtw/pytorch-source.json

FROM toolchain AS pytorch
COPY requirements-pytorch.txt /tmp/requirements-pytorch.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements-pytorch.txt
COPY --from=pytorch-build /opt/wheels /opt/wheels
COPY --from=pytorch-build /opt/wtw/pytorch-source.json /opt/wtw/pytorch-source.json
RUN python -m pip install --no-deps /opt/wheels/torch-*.whl \
    && python -m pip check \
    && python -m pip freeze > /opt/wtw/python-packages.txt
# PyTorch was linked against the system compiler's C++ runtime. The archived
# Miniconda contains an older libstdc++ which shadows it at runtime.
# Fix only the runtime stage, preserving the expensive source-build cache.
RUN wtw_cxx_library="$(readlink -f "$(g++ -print-file-name=libstdc++.so.6)")" \
    && wtw_gcc_library="$(readlink -f "$(gcc -print-file-name=libgcc_s.so.1)")" \
    && test -f "${wtw_cxx_library}" \
    && test -f "${wtw_gcc_library}" \
    && grep -aFq 'GLIBCXX_3.4.30' "${wtw_cxx_library}" \
    && ln -sfn "${wtw_cxx_library}" /opt/conda/lib/libstdc++.so.6 \
    && ln -sfn "${wtw_gcc_library}" /opt/conda/lib/libgcc_s.so.1 \
    && echo "C++ runtime: ${wtw_cxx_library}" \
    && echo "GCC runtime: ${wtw_gcc_library}"
ENV TORCH_CUDA_ARCH_LIST=12.0
ENV MAX_JOBS=2
ENV LD_LIBRARY_PATH=/opt/conda/lib:${LD_LIBRARY_PATH}
RUN python -c 'import torch; assert torch.__version__ == "2.3.1+cu128sm120"; print("PASS: PyTorch import and C++ runtime linkage", torch.__version__)'
COPY check_pytorch.py /opt/wtw/check_pytorch.py
WORKDIR /workspace
CMD ["/bin/bash"]
