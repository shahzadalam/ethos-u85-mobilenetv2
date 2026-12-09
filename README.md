# MobileNet V2 on Arm Ethos-U85

Run MobileNet V2 on the simulated Cortex-M85, then repeat with Ethos-U85 delegation on the same Corstone-320 configuration. Compare delegation and performance counters. Start with the recorded run, then replay it on the simulator. [Learner lab guide](LAB-DESIGN.md) · [Student troubleshooting guide](TROUBLESHOOTING.md)

| Goal | What you need | Start here |
|---|---|---|
| Understand the result in under a minute | Python 3 standard library | Recorded demo |
| Execute the actual model | Linux x86-64 or Ubuntu WSL2, Arm FVP and the two compiled ELFs | Live inference |
| Change the model or rebuild the runners | Docker or a compatible Ubuntu development host, downloads and build time | Source build |

[Verified coffee run (HTML)](examples/result.html) · [How to compare CPU and NPU throughput](PERFORMANCE.md)

Download the HTML and open it in a browser to see the photo, its center crop and the measurements from the same run. Both paths classified the image as **espresso**.

## Recorded demo

This replay uses the original embedded input and CPU executable. For the corrected real-photo comparison, use the [verified coffee run](examples/result.html).

From the root of this repository:

```bash
python3 scripts/compare.py examples/cpu.log examples/npu.log
```

These are the simulator logs from the two uploaded runs, including the 1,000 scores for each run. The CPU build transcript was trimmed and local home paths were shortened. To run the executables yourself, continue below.

| Observed metric, one inference | Cortex-M85 CPU | Ethos-U85 enabled |
|---|---:|---:|
| Delegate invocations | 0 | 1 |
| Simulated CPU timer cycles | 248,889,346 | 447,798 |
| Simulated NPU PMU cycles | 0 | 5,834,679 |

The ratio of the two CPU timer counts is 555.8×. The FVP is functional and its CPU timing does not establish a hardware speedup. The two runs have different highest-scoring classes. Validate matched inputs, weights and quantization before comparing accuracy. The [lab guide](LAB-DESIGN.md) explains what is measured and how to design a hardware benchmark.

## Live inference

1. Download or clone this project and open its root directory. The compressed CPU and NPU runners, both PTE models and the environment manifest are in `assets/`.
2. Install the **Linux x86-64 Corstone-320 FVP** from Arm following its installer instructions and terms. The [standalone installer guide](https://learn.arm.com/learning-paths/embedded-and-microcontrollers/mlek/fvp/) shows the download, runtime environment and PATH. On a machine already set up with the original ExecuTorch lab, run `source ~/executorch/examples/arm/ethos-u-scratch/setup_path.sh` instead. Check `command -v FVP_Corstone_SSE-320` in this same shell.
3. Verify and unpack the supplied runners from the repository root. Allow about 270 MB for the unpacked executables.

```bash
(cd assets && sha256sum -c mv2-corstone320-runners.tar.gz.sha256) &&
  mkdir -p runners &&
  tar -xzf assets/mv2-corstone320-runners.tar.gz -C runners &&
  (cd runners && sha256sum -c SHA256SUMS)
```

After both checks pass:

```bash
bash scripts/replay.sh npu runners/mv2-ethos-u85-128.elf
bash scripts/replay.sh cpu runners/mv2-cpu.elf
python3 scripts/compare.py logs/latest-cpu.log logs/latest-npu.log
```

The target ELF embeds the model and ExecuTorch runner. This path needs the FVP's own host libraries; it skips installing Python ML packages, building ExecuTorch, running Vela and cross-compiling. The launcher runs headless, sets 128 MACs for both runs, records UART output and checks completion plus delegation. It targets the embedded-model, default-input runner used here. Other runner types may need semihosting and explicit input files. Compare [Arm's reference FVP launch](https://learn.arm.com/courses/executorch-on-arm/ethos-u-acceleration/run-mobilenetv2-on-corstone-320-fvp/build-and-run-the-executor-runner/).

## Source build

The original successful workstation flow used ExecuTorch `1.0.1a0+7b220c6`, Python 3.12, Vela 4.4.1 and target `ethos-u85-128`. The source-build recipe reconstructs that flow in a dedicated workspace. Ubuntu 24.04 is the chosen container baseline. The base image tag, Ubuntu packages and transitive pip dependencies can move. Promote a specific image digest and package snapshot after your first successful clean-room build.

Docker on x86-64 with Linux containers:

```bash
docker build -t mv2-u85-builder:local .
docker volume create mv2-u85-work
docker run --rm -it -v mv2-u85-work:/work -e DEMO_WORK=/work mv2-u85-builder:local
```

Inside the container, after reviewing Arm's terms, run:

```bash
bash scripts/build.sh --accept-arm-eula
```

The same script can run from the repository root on Ubuntu 24.04 with the packages listed in the Dockerfile. Keep the working path free of spaces. The first build needs network access, substantial disk space and time. A named volume retains downloads, checkout, logs and ELFs after the container exits. A retry can rerun upstream install steps. The image contains only build prerequisites and the recipe. Arm's setup and its license acceptance happen at runtime. See [Arm's setup guide](https://learn.arm.com/learning-paths/embedded-and-microcontrollers/visualizing-ethos-u-performance/5-env-setup-fvp/).

To export the built ELFs and logs from that Docker volume, run this in the host repository directory after the build completes:

```bash
mkdir -p runners
docker run --rm -v mv2-u85-work:/work:ro -v "$PWD/runners:/out" mv2-u85-builder:local bash -ec '
  for mode in cpu npu; do
    if [[ $mode == cpu ]]; then tree=/work/mv2_cpu_only; name=mv2-cpu.elf
    else tree=/work/mv2_u85; name=mv2-ethos-u85-128.elf; fi
    mapfile -t found < <(find "$tree" -type f -name arm_executor_runner)
    [[ ${#found[@]} == 1 ]] || { echo "Expected exactly one runner in $tree"; exit 1; }
    cp "${found[0]}" "/out/$name"
    cp "/work/$mode.log" "/out/$mode.log"
  done'
python3 scripts/compare.py runners/cpu.log runners/npu.log
```

Validation status: the author completed both inference modes on WSL. The recorded comparison and local script checks were exercised while preparing this repository. A clean Docker build and the packaged headless run on a second host are pending. Track those checks in the release notes before describing the demo as independently reproduced.

## Files from the original experiment

- `assets/models/` contains both exported PTE programs and their SHA-256 checksums.
- `assets/versions.txt` records the author’s Python and package versions and the full ExecuTorch commit.
- `examples/cpu.log` and `examples/npu.log` contain the recorded UART output. Each uploaded PTE was found byte-for-byte in its corresponding runner ELF.

[Student troubleshooting](TROUBLESHOOTING.md) · [Learner lab guide](LAB-DESIGN.md)

## Classify a real photo on both paths

The photo exercise prepares a validated CPU PTE with 64-bit bias zero points and reuses the bundled NPU PTE. A
separate semihosting runner reads files from the simulator host. Build it once
on the original WSL setup with the ExecuTorch venv active. Start from this
demo's root directory. If your existing Arm build is elsewhere, set
`EXECUTORCH_ROOT` and `ET_BUILD_ROOT` first.

```bash
source ~/executorch-venv/bin/activate
source ~/executorch/examples/arm/ethos-u-scratch/setup_path.sh
bash scripts/build-photo-runner.sh
```

With the FVP on PATH and the photo runner in `runners/`, a learner needs
Python, NumPy and Pillow on the host. Select one photo per run.

```bash
python scripts/classify-photo.py assets/photos/coffee.png
python scripts/classify-photo.py assets/photos/clock_motion.png
# Or use your own JPEG or PNG, including a drone photo.
```

Open the printed HTML report. It shows the original, the exact center crop,
top three ImageNet labels and raw scores for each run, plus delegate and PMU
counts. It also shows both host simulator replay rates, named PMU events and the Vela compiler estimate. Both programs read the same normalized float32 input file. Predict
the labels before looking at the report. Check whether the subject survived
the crop. A general person-presence decision is outside this classifier's
label set. Simulator timing cannot establish hardware speedup.

The author verified the corrected CPU and delegated paths on the coffee photo in WSL. Both selected espresso. The historical CPU ELF in the default-input replay predates the bias correction. See the [measurement guide](PERFORMANCE.md) for timing scope and the [bias diagnosis](TROUBLESHOOTING.md#coffee-photo-has-many-tied-cpu-scores).

Sample photographs from scikit-image are public domain: coffee by Rachel
Michetti, courtesy of Pikolo Espresso Bar (CC0), and motion-blurred clock by
Stefan van der Walt. [Photo credits](https://scikit-image.org/docs/stable/api/skimage.data.html).
Class names follow [torchvision v0.24.0](https://github.com/pytorch/vision/blob/v0.24.0/torchvision/models/_meta.py).
