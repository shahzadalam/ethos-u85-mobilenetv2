# MobileNet V2 performance on Corstone-320

Both the Cortex-M85 CPU and the Ethos-U85-enabled path classified the coffee photo as **espresso**. Every observed value in the next two tables comes from the same batch-one WSL run, `photo-4kla8h52`. Download the HTML and open it locally to see the original photo, the crop, the predictions and the counters together. [Verified coffee report](examples/result.html)

## One image, two execution paths

| Measurement | Cortex-M85 CPU | Ethos-U85 enabled |
|---|---:|---:|
| Top three labels, in order | espresso, cup, consomme | espresso, consomme, cup |
| Top raw score | 6.917 | 6.917 |
| NPU delegate calls | 0 | 1 |
| FVP CPU timer around inference, simulated cycles | 248,889,347 | 447,789 |
| Ethos-U PMU cycles | 0 | 5,834,683 |
| Host time for one FVP replay | 95.5918 s | 53.2636 s |
| Host replay throughput | 0.0104612 images/s | 0.0187746 images/s |

The host clock starts when the launcher invokes the FVP and stops when the process returns. This includes startup, inference, semihosting file I/O and shutdown. For one completed image, throughput is the reciprocal of elapsed seconds. Dividing 95.5918 by 53.2636 gives **1.79× host replay throughput**. Host elapsed time fell by **44.3%** for this pair. The runner’s simulated CPU timer covers a different window, and its clock model limits its use for predicting device latency.

## Profile the delegated work

The runtime recorded one delegate invocation. The ExecuTorch partition report explains how much work that call represents. In this build, 419 graph nodes, including all 52 convolution nodes, went into one delegated subgraph. Three nodes remained outside it (quantization, dequantization and result selection). Vela counted 65 NPU operators inside the compiled network. The graph node count, compiled operator count and runtime invocation count describe three different stages. [Compiler transcript and operator table](examples/vela-mv2.txt)

| Ethos-U PMU event | Count on the coffee photo |
|---|---:|
| SRAM read data beats | 1,133,418 |
| SRAM write data beats | 411,145 |
| External memory read data beats | 446,258 |
| External memory write data beats | 98,063 |
| NPU idle event | 385 |

Read events exceeded write events in both memory regions. A data beat is one transfer on the monitored interface. Converting beats to bytes requires the interface width. The event counts alone leave open whether memory limits this workload. To test that hypothesis, vary memory placement or bandwidth while holding the model, input, precision and clocks fixed.

The archived default-input replay recorded 5,834,679 PMU cycles and 389 idle events. Use those values only when reproducing that earlier example. [Archived UART log](examples/npu.log)

## Characterize the workload and the Vela estimate

The runner reads one normalized RGB image in float32 channel-first layout, shape 1 × 3 × 224 × 224. Its 150,528 values occupy 602,112 bytes (588 KiB). An int8 tensor of the same shape occupies 147 KiB. MobileNet V2 uses depthwise convolutions to filter channels spatially and pointwise convolutions to combine them.

Vela estimated **300,987,520 MACs per image** for the Ethos-U85-128 configuration with DRAM Mid and 384 KiB dedicated SRAM. The build reported 376.61 KiB SRAM and 4,291.05 KiB DRAM used, with estimated traffic of 28.70 MB SRAM and 16.78 MB DRAM per inference. At the configured **1 GHz NPU clock**, Vela's **11,172,527 total modeled cycles** give **11.17 ms/image**, or **89.51 inferences/s**. The **9,636,030 NPU cycles** in the transcript are a component estimate. Use the total for Vela’s batch time. [Full build summary](examples/vela-mv2.txt)

## Measure inference throughput on hardware

1. On the same board, load the corrected CPU program and the corresponding NPU program. Use the same image sequence, preprocessing, batch size, precision policy, clocks and memory configuration. Check the predictions and delegation for each path.
2. Warm up each path. Use one device timer around repeated forward calls, through output readiness, for both paths. Keep setup and file I/O outside that interval. Record cold start separately if it matters to the application.
3. Divide completed images by elapsed seconds for each path. Divide the NPU-enabled rate by the CPU rate for throughput gain. For latency, record individual durations and report median and p95 with the sample count. Repeat each run to show variability.

The verified report includes a calculator for paired hardware measurements. The hardware comparison remains an extension to the lab. [Arm performance walkthrough](https://learn.arm.com/learning-paths/embedded-and-microcontrollers/visualizing-ethos-u-performance/8-evaluate-output/)
