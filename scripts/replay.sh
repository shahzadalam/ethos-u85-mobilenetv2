#!/usr/bin/env bash
# Run one already-compiled MobileNet V2 executable on Corstone-320.
set -euo pipefail
if [[ $# != 2 || ( $1 != cpu && $1 != npu ) ]]; then
    echo "Usage: bash scripts/replay.sh cpu|npu path/to/runner.elf" >&2
    exit 2
fi
mode=$1
elf=$2
[[ -s "$elf" ]] || { echo "Missing ELF: $elf" >&2; exit 1; }
fvp=${FVP_BIN:-FVP_Corstone_SSE-320}
command -v "$fvp" >/dev/null || { echo "Source Arm's FVP runtime and add the simulator to PATH. See README.md." >&2; exit 1; }
mkdir -p logs
runlog=$(mktemp "logs/${mode}-XXXXXX.log")
echo "Writing UART and simulator output to $runlog"
"$fvp" -a "$elf" \
    -C mps4_board.subsystem.ethosu.num_macs=128 \
    -C mps4_board.visualisation.disable-visualisation=1 \
    -C vis_hdlcd.disable_visualisation=1 \
    -C mps4_board.telnetterminal0.start_telnet=0 \
    -C mps4_board.uart0.out_file=- \
    -C mps4_board.uart0.shutdown_on_eot=1 \
    --timelimit 600 2>&1 | tee "$runlog"
if grep -aqE 'Error: \(E[0-9]+\)|Found ERROR|uncaught exception' "$runlog" || ! grep -aqF 'Program complete, exiting.' "$runlog"; then
    echo "Simulator did not finish inference successfully; inspect $runlog" >&2
    exit 1
fi
if [[ $mode == cpu ]]; then
    count='0'
else
    count='[1-9][0-9]*'
fi
grep -aqE "NPU delegations:[[:space:]]*$count[[:space:]]+\(" "$runlog" ||
    { echo "Unexpected delegation count for $mode; inspect $runlog" >&2; exit 1; }
ln -sfn "$(basename "$runlog")" "logs/latest-$mode.log"
