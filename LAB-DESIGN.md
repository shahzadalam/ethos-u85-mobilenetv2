# A practical lab on MobileNet V2 and Arm Ethos-U85

**Learner outcome.** Given two executables and their logs, a student can identify which run used the NPU, show the evidence, and design a fair test of inference latency. The recorded exercise works on a laptop. Live replay adds a simulated Arm board.

## 1. What tools, frameworks, environments and Arm assets would I use?

| Activity | What the student needs | What it does |
|---|---|---|
| Read the results | Python 3, the two logs in `examples/` and `scripts/compare.py` | Reproduces the comparison with the Python standard library. Start here during a class. |
| Run inference | Linux x86-64 or Ubuntu on WSL2, Bash, the Arm Corstone-320 Fixed Virtual Platform (FVP), and the two supplied Arm executables | The FVP models a Cortex-M85 CPU and an Ethos-U85 NPU. Both runs use the same 128-MAC target. The runner writes results to the simulated board's serial console (UART). |
| Inspect the models | Two ExecuTorch program files (`.pte`) in `assets/models/` | The CPU and delegated programs are distinct. Each is also embedded in its corresponding executable (ELF). |
| Rebuild or modify the model | PyTorch and torchvision, ExecuTorch with its Arm backend, TOSA tools, the Vela compiler, CMake and the Arm GNU embedded toolchain | PyTorch supplies the model. ExecuTorch exports it and groups supported operations for delegation. Vela compiles the delegated work for Ethos-U. The cross-compiler links the runner for the simulated board. |
| Establish a hardware speedup | Access to a representative FPGA or board with CPU and NPU, a timing source and documented clocks and memory configuration | Measures end-to-end latency under controlled conditions. The FVP alone is sufficient for the delegation exercise. |

The author's environment used Python 3.12.16, PyTorch 2.9.0+cpu, torchvision 0.24.0+cpu, ExecuTorch 1.0.1a0+7b220c6, TOSA tools 2025.7.1 and Vela 4.4.1. The export records the full ExecuTorch commit. The installed FVP version was not captured. [Recorded environment](assets/versions.txt) · [Arm’s model deployment example](https://learn.arm.com/learning-paths/embedded-and-microcontrollers/visualizing-ethos-u-performance/6-run-model/)

## 2. How would I benchmark, profile and characterize the workload?

**Start with a prediction.** Ask students which log field should become nonzero when the CPU hands work to Ethos-U. Then run `python3 scripts/compare.py examples/cpu.log examples/npu.log` from the project root and check the prediction.

| Single inference per run | CPU baseline | Ethos-U85 enabled | Interpretation |
|---|---:|---:|---|
| NPU delegations | 0 | 1 | One invocation can execute an entire group of model operations. |
| NPU performance-monitor cycles | 0 | 5,834,679 | The accelerator's performance monitoring unit (PMU) observed activity. |
| End-to-end simulated CPU timer cycles | 248,889,346 | 447,798 | The ratio is 555.8× in these captures. The FVP does not establish physical inference latency. |
| External read / write data beats | 0 / 0 | 446,258 / 98,063 | The NPU generated more external reads than writes. A beat is one bus transfer. Converting to bytes requires its width. Zero on the baseline describes the NPU counters only. |

**Check correctness before interpreting timing.** Each log contains 1,000 class scores. For output index 0 the CPU reports −1.771925 and the NPU reports −0.272604. Even the highest-scoring classes differ. The captures do not document identical input tensor bytes or a shared calibration dataset. Save one preprocessed tensor, feed its exact bytes to both builds, record the weights and quantization parameters, then compare both outputs against a trusted reference. Use a tolerance appropriate to the quantized model and check top‑1/top‑5 agreement on labelled samples. One default input cannot establish accuracy.

**Characterize the work.** MobileNet V2 includes depthwise convolutions and 1×1 pointwise convolutions. Pick one block and use the compiler’s partition report to see which operations were grouped for the NPU and which ran on the CPU. Compare SRAM and external read/write events alongside the Vela estimates. High read counts alone cannot establish a memory bottleneck. Test that hypothesis by changing one memory setting on a supported target and measuring the effect with the same workload. [Arm’s guide to evaluating output](https://learn.arm.com/learning-paths/embedded-and-microcontrollers/visualizing-ethos-u-performance/8-evaluate-output/)

**Measure a hardware gain.** On the same board, fix the input, precision policy, clocks, memory placement, batch size and measurement boundary. Time from invoking the already-loaded model to output readiness. Record cold start separately. For a classroom experiment, warm up five times and time 100 inferences in each mode. Report the sample count, median and p95 latency in milliseconds, plus delegation and accuracy checks. Divide median CPU-only latency by median accelerated latency to obtain speedup. Keep host build time, Vela estimates, the simulated CPU timer and the NPU cycle counter labelled separately.

## 3. What delivery issues would I expect and how would I troubleshoot them?

| What a student sees | My first diagnostic step | How the student can continue |
|---|---|---|
| Ubuntu fails to open, or a second shell times out | Check Windows Task Manager → Performance → CPU for virtualization; for a timeout during a build, check memory and kernel OOM messages. | Use the recorded exercise while restoring WSL access. |
| A wheel builds for an hour and ends with a generic pip error | Save the log and find the first compiler error. A killed compiler and an unknown type need different fixes. | Use the prebuilt runner for class. The build guide covers memory limits, the compiler lock and `<cstdint>`. |
| The simulator opens a black panel, or a loader exception appears | Read UART and look for `Program complete, exiting.`. For a loader exception, identify the host library named in the error. | Use headless replay. Retry the existing ELF after fixing the host setup. |
| Both logs show zero NPU calls | Check the chosen ELF and 128-MAC target, then inspect the compiler’s delegation report. | Replay the labelled NPU ELF and verify positive delegate and PMU counts. |
| The result looks like a huge speedup or the scores disagree | Check whether measurements came from FVP or hardware, and whether both runs received the same input bytes. | Report verified offload. Record what is still needed for accuracy and latency claims. |

**Student exit ticket.** Hand in the two delegation counts, one piece of independent evidence that the NPU ran, and one change needed to publish a hardware speedup. A satisfactory answer identifies 0 versus 1 calls, cites the nonzero NPU PMU count and proposes a matched-input hardware timing experiment. [Step-by-step troubleshooting](TROUBLESHOOTING.md)
