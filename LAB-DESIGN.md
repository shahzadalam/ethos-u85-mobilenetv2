# Lab guide · Classify a photo on Cortex-M85 and Ethos-U85

Start with the photo on the left of the report. The model sees only the square crop on the right. Predict its label, then compare what MobileNet V2 produced when it ran on the CPU and when the CPU delegated work to the NPU. By the end of the lab you will be able to verify a prediction, identify which processor did the work, and explain what a measured rate means. [Open the verified coffee run](examples/result.html)

## 1. Tools, frameworks, environments and Arm assets

| Part of the lab | What we used | Role in the experiment |
|---|---|---|
| Host and image preparation | Ubuntu on WSL2, Python 3.12, Pillow and NumPy | Resize the RGB image, take the center crop, normalize the pixels and write one input tensor for both paths. |
| Model and host reference | MobileNet V2, torchvision 0.24 and PyTorch 2.9 | Supply the pretrained classifier and check its prediction on the saved tensor before examining target output. |
| Export and compilation | ExecuTorch 1.0.1a0+7b220c6, its Arm backend, TOSA tools and Vela 4.4.1 | Prepare a CPU program and a delegated program. The Arm backend groups supported operations. Vela compiles the delegated work for the 128-MAC Ethos-U85 configuration. |
| Target executable | CMake and the Arm GNU embedded toolchain | Build the runner ELF. For photos, the runner uses semihosting to read the selected ExecuTorch program and image tensor from the host, then writes output scores. |
| Simulated board | Arm Corstone-320 Fixed Virtual Platform (FVP), Cortex-M85 and Ethos-U85 | Run both paths on the same system configuration. The UART log records progress and delegate calls. The NPU performance monitoring unit (PMU) counts accelerator events. |

**Two ways to take the lab.** The standalone HTML contains the images and results and opens in a browser. For hands-on delivery, prepare the photo runner once, start the FVP environment and run a photo from WSL. The original embedded-input executables are useful for a separate replay exercise. [Photo exercise](README.md#classify-a-real-photo-on-both-paths) · [Recorded environment](assets/versions.txt)

## 2. Benchmarking, profiling and characterizing the workload

### Prepare one input and check the predictions

The runner receives one 224 × 224 RGB crop with channels first. There are 150,528 pixel-channel values. The normalized float32 input occupies 588 KiB. Both paths read these same bytes. The output is a score for each of 1,000 ImageNet classes.

On the coffee photo, PyTorch selected **espresso**. The corrected CPU path ranked espresso, cup and consomme. The delegated path ranked espresso, consomme and cup. Both recovered the reference winner. For a second exercise, use a different image and inspect the crop before interpreting a surprising label. Dataset accuracy would require repeating this check on a labeled set.

### Trace a convolution from the model to the NPU

MobileNet V2 uses depthwise convolutions to filter individual channels and pointwise convolutions to mix information across channels. Find the 52 convolution nodes in the partition table. They are part of **419 nodes** grouped into **one delegated subgraph**. Vela reports **65 NPU operators** after compilation. At runtime the CPU invoked the delegate **once** for the photo. These counts describe the graph before compilation, the compiled network, and execution respectively. [Compiler and delegation transcript](examples/vela-mv2.txt)

### Read a benchmark alongside its timing window

| Batch size 1, same coffee tensor | CPU only | NPU enabled |
|---|---:|---:|
| NPU delegate calls | 0 | 1 |
| NPU PMU cycles | 0 | 5,834,683 |
| Host time for a complete FVP replay | 95.5918 s | 53.2636 s |
| Images per second of host replay | 0.0104612 | 0.0187746 |

One image divided by elapsed host seconds gives each replay rate. The **1.79×** ratio describes this single pair on the WSL host, including simulator startup and shutdown. Vela separately predicts **11.17 ms per image** at its configured 1 GHz NPU clock. For an on-board throughput claim, warm up each path and time repeated forward calls to output readiness using the same device timer. Record the number of completed images, measured throughput and latency spread. [Measurement guide](PERFORMANCE.md)

### Characterize compute and memory demand

Vela estimates about **301 million multiply-accumulate operations** per image. In the timed coffee run, the NPU counted **446,258 external read beats** and **98,063 external write beats**. This gives a learner a testable hypothesis. Placing frequently read data closer to the NPU may reduce external traffic. A follow-up experiment would vary one memory setting, keep the model and input fixed, and compare both traffic and latency. A read count by itself cannot establish a bottleneck.

## 3. Delivery issues we encountered and how we resolved them

| Observed symptom | How we localized it | Resolution or verification |
|---|---|---|
| Ubuntu failed at first launch | Virtual Machine Platform was enabled in Windows. Task Manager showed CPU virtualization disabled. | Enable firmware virtualization and restart. Verify Ubuntu opens before starting the build. |
| Native dependency builds appeared stuck or failed late | The build used 11 parallel jobs, and the kernel log showed an out-of-memory kill of the C++ compiler. A separate attempt showed a missing integer type in a dependency header. | Serialize C++ compilation with a shared lock and include the required header in the actual compiler invocation. The Arm setup completed and installed Vela 4.4.1. |
| A compiled runner failed before model loading | The FVP loader named a host shared library in error E549. The ELF had already built. | Retry the existing ELF after resolving host library loading. A later run reached UART output and completed inference. The exact workstation repair was not recorded. |
| The first smoke test showed zero NPU calls | The softmax example completed successfully on the CPU. The delegated MobileNet build supplied a positive control. | Check the chosen model and its partition report. For the coffee run the CPU made zero delegate calls and the accelerated path made one. |
| The CPU ranked 147 classes jointly first on the coffee photo | Host FP32 and quantized reference runs both picked espresso. The image and weights passed the target probe. Sixteen of 32 biases failed at the first convolution. | The pinned kernel read 32-bit bias zero points as 64-bit values. That read reproduced all 32 observed biases. Supplying equivalent 64-bit zero points restored espresso as the unique CPU winner on the same runner. |

**Learner hand-in.** Submit the cropped input, both top labels and one counter that shows NPU activity. Report one timing result with its unit and measurement window. For feedback, identify the first step where the evidence was hard to interpret. An instructor can use that response to improve the setup instructions, counter descriptions or hardware measurement exercise. [Step-by-step troubleshooting](TROUBLESHOOTING.md)
