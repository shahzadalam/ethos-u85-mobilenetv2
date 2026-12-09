# Troubleshooting MobileNet V2 on Corstone-320

Start with the failing stage. A Python wheel error comes from the build host; `E549` came from the simulator loader; delegation and PMU counters come from the simulated target. If you have the runner ELFs, start with live inference in the README and skip the source-build sections.

## Verify the photo run first

Download the [verified coffee report](examples/result.html) and open it in a browser. Look for **espresso** at the top of both rows, **0** CPU-path NPU calls, **1** delegated-path call and **5,834,683** NPU PMU cycles. The measured host times were **95.5918 s** and **53.2636 s** on this workstation. Host times vary between runs. Keep the UART logs, input tensor and HTML from the same output folder together when comparing results.

If the report shows an unavailable CPU timer or cites 389 idle events from the default-input replay, check the filename. The verified photo report includes both CPU timer values (248,889,347 and 447,789) and 385 NPU idle events. [Reading the measurements](PERFORMANCE.md)

## First five minutes

1. Open a terminal in the downloaded demo folder. Run `python3 scripts/compare.py examples/cpu.log examples/npu.log`. Expect **0 CPU-run delegations and 1 NPU-run delegation**. This exercise works before installing the simulator.
2. For live replay, run `command -v FVP_Corstone_SSE-320` in Ubuntu. An empty result means this shell cannot find the simulator. Load the FVP environment, then unpack the runners using the [README](README.md#live-inference).
3. Use `bash scripts/replay.sh npu runners/mv2-ethos-u85-128.elf`. Look for `Program complete, exiting.` and a positive NPU delegation count. For the CPU baseline, select `cpu` and `runners/mv2-cpu.elf`.
4. If a step fails, record the command, first error, and the last successful step. This tells your instructor whether to investigate Windows, the Ubuntu build, the simulator, or the model.

| Common classroom question | What to do |
|---|---|
| “Which file do I run?” | For default-input replay, the ELF embeds its PTE model. For a real photo, use the photo exercise in the README. Its semihosting ELF loads the PTE and input tensor from the run folder. |
| “I see 100% and then Error 2.” | Read the target name beside 100%. One target can finish while a different target fails. Search the full log using the commands below. |
| “The checksum fails.” | From the demo root run `(cd assets && sha256sum -c mv2-corstone320-runners.tar.gz.sha256)`. If it fails, obtain a fresh copy of the runner archive before unpacking. |
| “Can I report a 555.8× hardware speedup?” | Label it a simulated CPU-timer ratio. The FVP models functional execution. Use measured on-board latencies for a hardware speedup. |
| “My two outputs differ.” | Record the input tensor and its checksum, preprocessing, weights and quantization settings. Replay both paths with the same tensor and compare all scores with your reference. See the [worked example](LAB-DESIGN.md). |

## What happened on the original workstation

| Stage and symptom | Evidence and response | Success check |
|---|---|---|
| Ubuntu first launch failed with `0x80370102` | Virtual Machine Platform and Windows Subsystem for Linux were enabled. Task Manager → Performance → **CPU** showed virtualization disabled. Enable Intel VT-x/VMX or AMD SVM in firmware, save and restart. | CPU shows virtualization enabled and Ubuntu opens. |
| `flatcc` rejected the hex-digit lookup table | In `third-party/flatcc/include/flatcc/portable/grisu3_print.h`, the 16-character initializer lacked room for its terminator under the compiler warning policy. Change `hexdigits[16]` to `hexdigits[]` on that declaration. | The flatcc runtime compiles. |
| CoreML in-memory filesystem reported unknown `uint8_t` | Add `#include <cstdint>` to `backends/apple/coreml/runtime/inmemoryfs/memory_buffer.hpp`. This host component was built as part of the wheel. | `python -m pip show executorch` reported `1.0.1a0+7b220c6` in the venv. |
| Installed version differed from Arm's sample | The learning path checked out `release/1.0`; its displayed example was `0.8.0a0+92fb0cc`. Record the real source revision and interpreter used. | `python -m pip show executorch` and `git rev-parse HEAD` identify your build. |
| TOSA wheel appeared stuck; a second WSL window timed out with `Wsl/Service/WSAETIMEDOUT` | `Building wheel ... /` can represent native compilation. Task Manager showed high CPU, RAM and disk activity. Timeout alone cannot establish OOM. Check the Linux kernel log while it is still available. If WSL stays unreachable, save other work before `wsl --shutdown` in PowerShell; that stops all WSL sessions. | A new Ubuntu shell opens. A timestamped OOM kill identifies the memory failure. |
| TOSA compilation still killed `cc1plus` with a one-job environment setting | The build invoked `cmake --build . -j11`; explicit parallelism overrode the default. A shared `flock` CMake C++ compiler launcher serialized compilation. More swap was suggested as a fallback; the recorded output showed 2 GiB swap. | A generated C++ recipe contains `flock ... /usr/bin/c++`. Check actual compiler processes and kernel messages if a kill recurs. |
| `Failed building reference_model` even after `Built target unit_tests` | The end of the log obscured an earlier target failure. The Ninja probe failed, but the Make generator configured successfully. Earlier lines showed `cxxopts.hpp: uint8_t does not name a type`. Passing `CXXFLAGS` did not reach the target. On a fresh configuration, the working command used `CXX="/usr/bin/c++ -include cstdint"` alongside the compiler lock. | `tosa_verify.dir/build.make` showed both the lock and `-include cstdint`; setup installed Vela 4.4.1 and printed `[main] success!`. |
| FVP reported `E549 ... libarmctmodel.so: cannot enable executable stack` | The Arm runner ELF had built. Ubuntu failed to load the host simulation library. A later run completed. The exact repair command was not captured. A reversible workaround for affected builds is described below. | Rerunning the existing ELF produced target UART output and completed inference. |
| Softmax ran but NPU counters were zero | The smoke test completed one inference with zero delegate calls. The quantized, delegated MobileNet V2 build on `ethos-u85-128` produced one invocation and nonzero PMU cycles. | For the reference MobileNet pair, CPU has 0 delegations and NPU has 1. |
| `99.93% CPU` seemed inconsistent with NPU activity | The runner recorded 334 simulated CPU wait cycles out of 447,798. That fraction rounds to the displayed 0.07%. Use partition and PMU evidence to identify offload. | The archived default-input log records one invocation and 5,834,679 NPU cycles. |
| Corstone GUI appeared mostly black | The panel shows the simulated board, push buttons and instruction counter. This runner sends model scores to UART. On WSLg the local display worked; the guest Ethernet IP was unnecessary. | Board window shows an instruction count; Ubuntu prints the scores. |
| Ubuntu closed, or `mv2-npu.log` was missing | Reopening a shell requires reactivating the venv and FVP paths. A missing capture file can be regenerated from the existing ELF. | See the replay commands below. |

## Capture the first useful failure

In Ubuntu, save the complete run with `set -o pipefail` and `2>&1 | tee build.log`. Retain the exit status. Search the saved file before retrying:

```bash
grep -nEi -m 6 'fatal error:|: error:|killed signal|undefined reference|no space left' build.log
free -h
sudo dmesg -T | grep -Ei 'out of memory|oom-kill|killed process' | tail -10
```

Match kernel timestamps to the current attempt. Available RAM after the failed build reflects released compiler memory. In the upstream pip build, temporary directories can disappear after failure. During compilation, check the command applied to the previously failing target:

```bash
find /tmp -user "$USER" -path '*/tosa_verify.dir/build.make' -print \
  -exec grep -m 1 -F -- ' -c ' {} \; 2>/dev/null
```

The source recipe already applies the compiler lock and the header workaround. The standalone equivalent, from the original machine after activation, is:

```bash
cd ~/executorch/examples/arm
set -o pipefail
CXX="/usr/bin/c++ -include cstdint" \
CMAKE_CXX_COMPILER_LAUNCHER="flock;$HOME/tosa-compile.lock" \
CMAKE_BUILD_PARALLEL_LEVEL=1 PIP_VERBOSE=1 \
  ./setup.sh --i-agree-to-the-contained-eula 2>&1 | tee ~/tosa-compiler-build.log
```

Run this only after reviewing the Arm terms. If one compiler still exhausts memory, inspect available host RAM, WSL swap and free disk space. WSL2 swap can be configured in the Windows user profile's `.wslconfig`; apply changes after saving work and shutting down WSL. [Microsoft WSL settings](https://learn.microsoft.com/windows/wsl/wsl-config)

## If the simulator host library fails to load

Prefer a supported FVP host/version. This workaround matched one locally installed x86-64 simulator. Arm contributors documented a related FVP library that was incorrectly marked as requiring an executable stack. Check the actual library named by your error. [Technical background](https://patchwork.yoctoproject.org/project/arm/patch/20250404173445.3901440-2-ross.burton%40arm.com/)

```bash
lib="$HOME/executorch/examples/arm/ethos-u-scratch/FVP-corstone320/models/Linux64_GCC-9.3/libarmctmodel.so"
readelf -lW "$lib" | grep GNU_STACK
```

If the library shows `RWE` and this is the same loader failure, use a local reversible change. With a newer or different library, use the supplier's guidance. In the activated Python environment:

```bash
python -m pip install 'patchelf>=0.19' &&
  cp -np -- "$lib" "$lib.orig" &&
  "$VIRTUAL_ENV/bin/patchelf" --clear-execstack "$lib" &&
  readelf -lW "$lib" | grep GNU_STACK
```

Expect `RW`. Retry the built ELF. Restore the backup if needed with `cp -p -- "$lib.orig" "$lib"`. Keep distributor binaries and patched copies on the local machine.

## Resume on the author's original WSL setup

```bash
cd ~/executorch
source ~/executorch-venv/bin/activate
source examples/arm/ethos-u-scratch/setup_path.sh
elf="$PWD/mv2_u85/mv2_arm_delegate_ethos-u85-128/cmake-out/arm_executor_runner"
set -o pipefail
bash backends/arm/scripts/run_fvp.sh --elf="$elf" --target=ethos-u85-128 2>&1 | tee ~/mv2-npu.log
```

For the optional GUI, follow Arm’s GUI guide to enable visualization in a local copy of the launcher. Under WSLg check `echo "$DISPLAY"` and `ls -l /tmp/.X11-unix/X0`. Use the UART completion message and profiler output to judge success; one observed loader failure still printed “Simulation complete, 0” before its log check found the error. [Arm GUI guide](https://learn.arm.com/learning-paths/embedded-and-microcontrollers/visualizing-ethos-u-performance/7-configure-fvp-gui/)

## If CPU-only still invokes the NPU

Inspect the printed AOT compiler command. The CPU build requested `--no_delegate`; confirm `--delegate` is absent and check the quantization setting. Use the same input, precision and model for a fair comparison. Point the runner at the ELF under the CPU-only output directory. Reusing the accelerated ELF changes the comparison. A missing CPU kernel is a separate build issue: capture the named operator before changing the selective build options.

## Coffee photo has many tied CPU scores

On the old CPU path 147 classes shared the top score. PyTorch and the NPU selected espresso. A layer-by-layer check passed image quantization, image dequantization and weight dequantization. The first mismatch was 16 of 32 first-convolution biases. Each bias applied to a 112 × 112 output channel. Those 16 channels account for all 200,704 convolution outputs outside tolerance, with the same maximum absolute difference of 12.0638.

The pinned kernel reads bias zero points as 64-bit integers while this export supplied 32-bit zero points. That read reproduced all 32 observed values. The photo runner now prepares a checksum-validated CPU PTE in its run folder, using equal-valued 64-bit zero points for the 53 bias operations. On the same runner and input the corrected CPU picked espresso with a unique top score and zero NPU calls. Use the standard [photo exercise](README.md#classify-a-real-photo-on-both-paths) to apply this correction to the bundled export. A fresh run writes its own result.html. The corrected CPU scored espresso 6.917, cup 3.953 and consomme 3.851. [Verified output](examples/result.html)

[Kernel implementation at the pinned revision](https://github.com/pytorch/executorch/blob/7b220c6f4ecc0a8b504a9c516e5643a2cf2d4376/kernels/quantized/cpu/op_dequantize.cpp#L385-L430)
