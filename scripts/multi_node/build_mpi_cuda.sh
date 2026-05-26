#!/bin/bash
# build_mpi_cuda.sh — Permanent source build of UCX 1.15.0 + OpenMPI 5.0.10 on a CUDA node.
# Mirrors the exact build process used on the ROCm nodes, substituting --with-cuda for --with-rocm.
#
# Usage: bash build_mpi_cuda.sh [sudo_password]
# If sudo_password is omitted, you will be prompted.
set -euo pipefail

SUDO_PASS="${1:-}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-11.8}"
UCX_PREFIX=/opt/ucx
OMPI_PREFIX=/opt/openmpi
BUILD_DIR=/tmp/mpi_src_build
NPROC=$(nproc)

log() { echo "[$(date '+%H:%M:%S')] $*"; }

run_sudo() {
    if [[ -n "$SUDO_PASS" ]]; then
        echo "$SUDO_PASS" | sudo -S "$@"
    else
        sudo "$@"
    fi
}

# ────────────────────────────────────────────────────
# Phase 1: Remove apt OpenMPI / UCX packages
# ────────────────────────────────────────────────────
log "Phase 1: Removing apt OpenMPI, libpmix, libucx packages..."
run_sudo apt-get remove --purge -y \
    openmpi-bin openmpi-common openmpi-doc \
    libopenmpi-dev libopenmpi3 \
    libpmix-dev libpmix2 \
    libucx-dev libucx0 \
    || true          # some may not be installed — that's OK
run_sudo apt-get autoremove -y || true
log "Phase 1: Done."

mkdir -p "$BUILD_DIR"

# ────────────────────────────────────────────────────
# Phase 2a: Build UCX 1.15.0
# ROCm nodes were built with: --prefix=/opt/ucx --with-rocm=/opt/rocm-7.2.1
# CUDA equivalent:             --prefix=/opt/ucx --with-cuda=<cuda_home>
# ────────────────────────────────────────────────────
log "Phase 2a: Downloading UCX 1.15.0..."
cd "$BUILD_DIR"
if [[ ! -f ucx-1.15.0.tar.gz ]]; then
    wget -q https://github.com/openucx/ucx/releases/download/v1.15.0/ucx-1.15.0.tar.gz
fi
rm -rf ucx-1.15.0
tar xf ucx-1.15.0.tar.gz
cd ucx-1.15.0

log "Phase 2a: Configuring UCX (--prefix=$UCX_PREFIX --with-cuda=$CUDA_HOME)..."
./configure \
    --prefix="$UCX_PREFIX" \
    --with-cuda="$CUDA_HOME" \
    2>&1 | tail -8

log "Phase 2a: Building UCX with $NPROC cores..."
make -j"$NPROC" 2>&1 | tail -5

log "Phase 2a: Installing UCX to $UCX_PREFIX..."
run_sudo make install 2>&1 | tail -5
log "Phase 2a: UCX install done."

# ────────────────────────────────────────────────────
# Phase 2b: Build OpenMPI 5.0.10
# ROCm nodes: --prefix=/opt/openmpi --with-rocm=/opt/rocm-7.2.1 --with-ucx=/opt/ucx
# CUDA equiv: --prefix=/opt/openmpi --with-cuda=<cuda_home>     --with-ucx=/opt/ucx
# ────────────────────────────────────────────────────
log "Phase 2b: Downloading OpenMPI 5.0.10..."
cd "$BUILD_DIR"
if [[ ! -f openmpi-5.0.10.tar.gz ]]; then
    wget -q https://download.open-mpi.org/release/open-mpi/v5.0/openmpi-5.0.10.tar.gz
fi
rm -rf openmpi-5.0.10
tar xf openmpi-5.0.10.tar.gz
cd openmpi-5.0.10

log "Phase 2b: Configuring OpenMPI (--prefix=$OMPI_PREFIX --with-cuda=$CUDA_HOME --with-ucx=$UCX_PREFIX)..."
./configure \
    --prefix="$OMPI_PREFIX" \
    --with-cuda="$CUDA_HOME" \
    --with-ucx="$UCX_PREFIX" \
    2>&1 | tail -8

log "Phase 2b: Building OpenMPI with $NPROC cores..."
make -j"$NPROC" 2>&1 | tail -5

log "Phase 2b: Installing OpenMPI to $OMPI_PREFIX..."
run_sudo make install 2>&1 | tail -5
log "Phase 2b: OpenMPI install done."

# ────────────────────────────────────────────────────
# Phase 3: Fix PATH
# ────────────────────────────────────────────────────
log "Phase 3: Ensuring /opt/openmpi/bin and /opt/ucx/lib are first in PATH/LD_LIBRARY_PATH..."

BASHRC=~/.bashrc
for line in \
    'export PATH=/opt/openmpi/bin:/opt/ucx/bin:$PATH' \
    'export LD_LIBRARY_PATH=/opt/openmpi/lib:/opt/ucx/lib:$LD_LIBRARY_PATH'; do
    if ! grep -qF "$line" "$BASHRC" 2>/dev/null; then
        echo "$line" >> "$BASHRC"
    fi
done

# Apply immediately for this session
export PATH=/opt/openmpi/bin:/opt/ucx/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/lib:/opt/ucx/lib:${LD_LIBRARY_PATH:-}

# ────────────────────────────────────────────────────
# Cleanup
# ────────────────────────────────────────────────────
log "Cleanup: removing $BUILD_DIR..."
rm -rf "$BUILD_DIR"

# ────────────────────────────────────────────────────
# Verification
# ────────────────────────────────────────────────────
log "=== VERIFICATION ==="
echo -n "mpirun version: "; /opt/openmpi/bin/mpirun --version 2>&1 | head -1
echo -n "prted md5:      "; md5sum /opt/openmpi/bin/prted
echo -n "ucx_info ver:   "; /opt/ucx/bin/ucx_info -v 2>/dev/null | grep "Library version"
echo -n "which mpirun:   "; which mpirun

log "Build complete on $(hostname)!"
