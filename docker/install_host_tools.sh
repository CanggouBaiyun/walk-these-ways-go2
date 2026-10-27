#!/usr/bin/env bash
# Host setup for Ubuntu 22.04/24.04 amd64. Run with sudo on the host.
# https://docs.docker.com/engine/install/ubuntu/
# https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
set -euo pipefail

if [[ ${EUID} -ne 0 ]]; then
    echo "Run on the host: sudo bash docker/install_host_tools.sh" >&2
    exit 2
fi

source /etc/os-release
wtw_codename="${UBUNTU_CODENAME:-${VERSION_CODENAME:-}}"
wtw_arch="$(dpkg --print-architecture)"
if [[ ${ID} != ubuntu || ${wtw_arch} != amd64 ]]; then
    echo "This setup targets Ubuntu amd64." >&2
    exit 2
fi
case "${wtw_codename}" in
    jammy|noble) ;;
    *) echo "Supported Ubuntu releases: 22.04 (jammy), 24.04 (noble)." >&2; exit 2 ;;
esac

# Do not remove existing container runtimes or their data automatically.
for wtw_package in docker.io docker-compose docker-compose-v2 docker-doc docker-buildx podman-docker containerd runc; do
    wtw_status="$(dpkg-query -W -f='${db:Status-Status}' "${wtw_package}" 2>/dev/null || true)"
    if [[ ${wtw_status} == installed ]]; then
        echo "Existing conflicting package: ${wtw_package}. Review it before installing Docker CE." >&2
        exit 2
    fi
done

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl gnupg

wtw_work_dir="$(mktemp -d)"
trap 'rm -rf "${wtw_work_dir}"' EXIT
install -m 0755 -d /etc/apt/keyrings
curl --fail --show-error --location --retry 3 \
    https://download.docker.com/linux/ubuntu/gpg \
    --output "${wtw_work_dir}/docker.asc"
install -m 0644 "${wtw_work_dir}/docker.asc" /etc/apt/keyrings/docker.asc

cat > "${wtw_work_dir}/docker.sources" <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: ${wtw_codename}
Components: stable
Architectures: ${wtw_arch}
Signed-By: /etc/apt/keyrings/docker.asc
EOF

if [[ -f /etc/apt/sources.list.d/docker.list ]]; then
    echo "Existing docker.list found; reconcile it before adding docker.sources." >&2
    exit 2
fi
if [[ -f /etc/apt/sources.list.d/docker.sources ]] && \
    ! cmp -s "${wtw_work_dir}/docker.sources" /etc/apt/sources.list.d/docker.sources; then
    echo "Existing Docker apt source differs; review it before replacing it." >&2
    exit 2
fi
install -m 0644 "${wtw_work_dir}/docker.sources" /etc/apt/sources.list.d/docker.sources

curl --fail --show-error --location --retry 3 \
    https://nvidia.github.io/libnvidia-container/gpgkey \
    --output "${wtw_work_dir}/nvidia.asc"
gpg --batch --dearmor --output "${wtw_work_dir}/nvidia.gpg" "${wtw_work_dir}/nvidia.asc"
install -m 0644 "${wtw_work_dir}/nvidia.gpg" /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl --fail --show-error --location --retry 3 \
    https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    --output "${wtw_work_dir}/nvidia.list"
sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    "${wtw_work_dir}/nvidia.list" > "${wtw_work_dir}/nvidia-container-toolkit.list"
if [[ -f /etc/apt/sources.list.d/nvidia-container-toolkit.list ]] && \
    ! cmp -s "${wtw_work_dir}/nvidia-container-toolkit.list" /etc/apt/sources.list.d/nvidia-container-toolkit.list; then
    echo "Existing NVIDIA container apt source differs; review it before replacing it." >&2
    exit 2
fi
install -m 0644 "${wtw_work_dir}/nvidia-container-toolkit.list" /etc/apt/sources.list.d/nvidia-container-toolkit.list

apt-get update
apt-get install -y --no-install-recommends \
    docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

WTW_TOOLKIT_VERSION="${WTW_TOOLKIT_VERSION:-1.20.1-1}"
apt-get install -y --no-install-recommends \
    "nvidia-container-toolkit=${WTW_TOOLKIT_VERSION}" \
    "nvidia-container-toolkit-base=${WTW_TOOLKIT_VERSION}" \
    "libnvidia-container-tools=${WTW_TOOLKIT_VERSION}" \
    "libnvidia-container1=${WTW_TOOLKIT_VERSION}"

nvidia-ctk runtime configure --runtime=docker
systemctl enable docker
systemctl restart docker
docker --version
nvidia-ctk --version
docker info --format 'Available runtimes: {{range $name, $runtime := .Runtimes}}{{$name}} {{end}}'
echo "Host tools installed. Next: sudo bash docker/check_gpu.sh"
