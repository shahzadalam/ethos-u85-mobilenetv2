#!/usr/bin/env bash
# Maintainer route. Use a dedicated working directory, including for the patches.
set -eo pipefail
if [[ ${1:-} != --accept-arm-eula || $# != 1 ]]; then
    echo "Review Arm's included terms before running: bash scripts/build.sh --accept-arm-eula" >&2
    exit 2
fi
work=${DEMO_WORK:-$PWD/work}
mkdir -p "$work"
work=$(cd "$work" && pwd)
exec > >(tee -a "$work/build.log") 2>&1
exec 9>"$work/build-job.lock"
flock -n 9 || { echo "A build already uses $work"; exit 1; }
repo="$work/executorch"
if [[ ! -e "$repo" ]]; then git clone https://github.com/pytorch/executorch.git "$repo"; fi
cd "$repo"
if [[ ! -f "$work/reference-commit" ]]; then
    if [[ -n $(git status --porcelain --untracked-files=no) ]]; then
        echo "Use a fresh work directory; this checkout has local changes"; exit 1
    fi
    git checkout --detach 7b220c6
    git rev-parse HEAD > "$work/reference-commit"
fi
[[ $(git rev-parse HEAD) == 7b220c6* ]] || { echo "Unexpected ExecuTorch revision"; exit 1; }
git submodule sync --recursive
git submodule update --init --recursive
python3 -m venv "$work/venv"
source "$work/venv/bin/activate"
python -c 'import sys; assert sys.version_info[:2] == (3,12), "Use Python 3.12 or the Ubuntu 24.04 container"'
header=third-party/flatcc/include/flatcc/portable/grisu3_print.h
sed -i 's/hexdigits\[16\] = "0123456789ABCDEF"/hexdigits[] = "0123456789ABCDEF"/' "$header"
header=backends/apple/coreml/runtime/inmemoryfs/memory_buffer.hpp
grep -qF '#include <cstdint>' "$header" || sed -i '/^#include "range.hpp"/i #include <cstdint>' "$header"
grep -qF '#include <cstdint>' "$header" || { echo "Unexpected header layout"; exit 1; }
export CMAKE_BUILD_PARALLEL_LEVEL=1
export CMAKE_CXX_COMPILER_LAUNCHER="flock;$work/cxx.lock"
./install_executorch.sh
cd examples/arm
# The TOSA build can explicitly pass -j11 and replace CXXFLAGS.
CXX="/usr/bin/c++ -include cstdint" PIP_VERBOSE=1 ./setup.sh --i-agree-to-the-contained-eula
source "$repo/examples/arm/ethos-u-scratch/setup_path.sh"
cd "$repo"
./examples/arm/run.sh --model_name=mv2 --target=ethos-u85-128 --output="$work/mv2_u85" \
    --aot_arm_compiler_flags="--delegate --quantize --intermediates $work/mv2_u85/ --debug --evaluate" \
    2>&1 | tee "$work/npu.log"
./examples/arm/run.sh --model_name=mv2 --target=ethos-u85-128 --no_delegate --output="$work/mv2_cpu_only" \
    2>&1 | tee "$work/cpu.log"
# Save reproducibility evidence locally. Review package URLs and paths before sharing.
python -m pip list --format=freeze > "$work/python-versions.txt"
git submodule status --recursive > "$work/submodules.txt"
