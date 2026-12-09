# Reading the MobileNet V2 performance report

[Download the standalone coffee report](examples/coffee-report.html) and open it in a browser. Each fresh photo run also writes a standalone report. The sample contains the corrected coffee predictions, the compiler profile, and a separately labeled set of counters from the recorded default-input run.

## Compare rates with the same clock and workload

| Question | Measurement | Result available here |
|---|---|---|
| How quickly does this computer replay the CPU and NPU-enabled simulations? | Count one completed photo and time each FVP process with the same host monotonic clock. | In the timed WSL coffee replay the CPU completed 0.0104612 images/s (95.5918 s) and the NPU-enabled path completed 0.0187746 images/s (53.2636 s). |
| What batch-one throughput does Vela predict at the configured NPU clock? | 1,000,000,000 Hz / 11,172,527 modeled total cycles. | 89.51 inferences/s, or 11.17 ms/image. The 1 GHz value belongs to this compiler configuration. |
| What throughput does the Arm device sustain? | For each path divide completed images by elapsed device seconds, using the same timer around repeated forward calls. | Requires a paired hardware run. |

Both paths picked espresso in run `photo-4kla8h52`. For this single pair, dividing the two elapsed times gives a **1.79× host replay throughput ratio** and a **44.3% reduction in host elapsed time**. The timed window includes simulator startup, inference, semihosting I/O and shutdown. A hardware inference throughput comparison needs the separate device procedure below.

### Measure the device comparison

Use the corrected CPU model and the same NPU model, image sequence, preprocessing, batch size 1, clocks and memory configuration. Verify the expected predictions and 0 versus 1 NPU calls per image. Warm up both paths. Time a loop of completed inferences, including waiting for delegated work to finish. Keep file loading, console logging and image preprocessing outside both windows. Repeat and report the spread.

For N completed images, CPU images/s = N / CPU elapsed seconds and NPU-enabled images/s = N / NPU-enabled elapsed seconds. The throughput gain is the second rate divided by the first. For a device timer that returns ticks, first divide elapsed ticks by its documented frequency. The device timer must cover the complete forward call on both paths. Dividing a simulated CPU count by the Vela NPU clock mixes two different measurements.

## Observe test batch performance

The archived embedded-input replay and the real-photo exercise use different inputs. The photo runner reads normalized RGB float32, shape [1, 3, 224, 224], 588 KiB. A single-byte int8 representation of that shape takes 147 KiB.

The original Vela transcript records an Ethos-U85-128, DRAM Mid, 384 KiB dedicated SRAM build. Vela reports 376.61 KiB SRAM and 4,291.05 KiB DRAM used, with estimated traffic of 28.70 MB SRAM and 16.78 MB DRAM per inference. It estimates 9,636,030 NPU cycles and 11,172,527 total cycles. Use total cycles for the compiler’s batch rate. See the [complete build summary and delegation table](examples/vela-mv2.txt).

## Observe operator delegation

ExecuTorch formed one delegated subgraph containing 419 nodes, including all 52 convolution nodes. Three nodes remained outside it: quantization, dequantization and result selection. Vela counts operators at a different compilation stage and reports 65 NPU operators and zero CPU operators within its compiled network. The photo runner recorded one runtime delegate call.

## Observe the performance monitoring unit

| Counter | Default-input NPU replay |
|---|---:|
| CPU timer around forward | 447,798 simulated CPU cycles |
| CPU timer for the ethos-u operator | 87,712 simulated CPU cycles |
| CPU wait counter | 334 simulated CPU cycles |
| Ethos-U PMU cycles | 5,834,679 |
| SRAM read / write data beats | 1,133,418 / 411,145 |
| External read / write data beats | 446,258 / 98,063 |
| NPU idle event | 389 |

The coffee report recorded 5,834,683 NPU PMU cycles. The table above comes from a different input. New photo reports read the named PMU events from that photo’s own UART log. The reported FVP CPU/NPU ratios cannot establish silicon utilization or latency. Increasing the number of simulator repetitions does not make its CPU model cycle accurate.

[Recorded FVP output](examples/npu.log) · [Arm performance walkthrough](https://learn.arm.com/learning-paths/embedded-and-microcontrollers/visualizing-ethos-u-performance/8-evaluate-output/)
