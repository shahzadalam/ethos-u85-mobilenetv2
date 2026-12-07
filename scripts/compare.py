"""Compare single-inference Corstone runner logs (Python standard library)."""
import argparse
import re
from pathlib import Path


def read_run(path, accelerated):
    raw = path.read_text(errors="replace")
    if re.search(r"Found ERROR|Error: \(E\d+\)|(?:fatal error|uncaught exception):", raw, re.I):
        raise ValueError(f"{path}: simulator reported an error")
    if "No problems found!" not in raw and "Program complete, exiting." not in raw:
        raise ValueError(f"{path}: missing successful completion marker")

    def field(pattern):
        matches = re.findall(pattern, raw)
        if len(matches) != 1:
            raise ValueError(f"{path}: expected one matching report for {pattern}")
        return int(matches[0])

    delegations = field(r"NPU delegations:\s*(\d+)\s+\(")
    cpu = field(r"Inference runtime:\s*(\d+) CPU cycles total")
    pmu = field(r"ethosu_pmu_cycle_cntr\s*:\s*(\d+)\s+\(")
    counts = re.findall(r"Starting running (\d+) inferences", raw)
    if counts and counts != ["1"]:
        raise ValueError(f"{path}: this comparison expects one inference")
    if cpu < 1 or (accelerated and min(delegations, pmu) < 1):
        raise ValueError(f"{path}: missing expected execution activity")
    if not accelerated and (delegations or pmu):
        raise ValueError(f"{path}: CPU baseline shows NPU activity")
    return cpu, pmu, delegations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu_log", type=Path)
    parser.add_argument("npu_log", type=Path)
    args = parser.parse_args()
    try:
        cpu = read_run(args.cpu_log, False)
        npu = read_run(args.npu_log, True)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"{'Run':<14}{'CPU timer cycles':>18}{'NPU PMU cycles':>18}{'Delegations':>14}")
    for name, result in [("CPU only", cpu), ("Ethos-U85", npu)]:
        print(f"{name:<14}{result[0]:>18,}{result[1]:>18,}{result[2]:>14}")
    print(f"Simulated CPU-timer ratio: {cpu[0] / npu[0]:.1f}x")
    print("Hardware latency and speedup require a matched on-target benchmark.")
