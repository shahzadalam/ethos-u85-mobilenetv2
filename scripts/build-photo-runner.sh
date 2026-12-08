#!/usr/bin/env bash
# Reuse the libraries from the author's existing ExecuTorch Arm build.
set -eo pipefail
demo=$(cd "$(dirname "$0")/.." && pwd)
et=${EXECUTORCH_ROOT:-$HOME/executorch}
build_root=${ET_BUILD_ROOT:-$et/arm_test}
if [[ ! -d "$build_root/cmake-out" || ! -f "$et/examples/arm/ethos-u-scratch/setup_path.sh" ]]; then
    echo "Set EXECUTORCH_ROOT and ET_BUILD_ROOT to your completed Arm source build." >&2
    exit 1
fi
if [[ $(git -C "$et" rev-parse HEAD) != 7b220c6f4ecc0a8b504a9c516e5643a2cf2d4376 ]]; then
    echo "This recipe targets the ExecuTorch revision recorded in assets/versions.txt." >&2
    exit 1
fi
# Portable kernels in the CPU PTE. The Arm build separately links the Cortex-M
# and quantized kernel libraries. The same runner also loads the delegated PTE.
ops='aten::convolution.out,aten::hardtanh.out,aten::add.out,aten::mean.out,dim_order_ops::_clone_dim_order.out,aten::permute_copy.out,aten::addmm.out'
cd "$et"
bash backends/arm/scripts/build_executor_runner.sh \
    --target=ethos-u85-128 --pte=semihosting --select_ops_list="$ops" \
    --et_build_root="$build_root" --output="$demo/work/photo-runner"
mkdir -p "$demo/runners"
install -m 755 "$demo/work/photo-runner/arm_executor_runner" "$demo/runners/mv2-photo.elf"
