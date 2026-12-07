#!/usr/bin/env bash
# Package the two target ELFs from a working workstation for a GitHub Release.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: bash scripts/package-runners.sh CPU_ELF NPU_ELF" >&2
    exit 2
fi
for elf in "$@"; do
    [[ -s "$elf" ]] && LC_ALL=C readelf -h "$elf" | grep -Eq 'Machine:[[:space:]]+ARM$' ||
        { echo "Expected an Arm target ELF: $elf" >&2; exit 1; }
done
if cmp -s "$1" "$2"; then echo 'CPU and NPU runners are identical' >&2; exit 1; fi
mkdir -p dist
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cp "$1" "$stage/mv2-cpu.elf"
cp "$2" "$stage/mv2-ethos-u85-128.elf"
(cd "$stage" && sha256sum *.elf > SHA256SUMS)
tar -C "$stage" -czf "$stage/runners.tar.gz" SHA256SUMS mv2-cpu.elf mv2-ethos-u85-128.elf
mv "$stage/runners.tar.gz" dist/mv2-corstone320-runners.tar.gz
(cd dist && sha256sum mv2-corstone320-runners.tar.gz > mv2-corstone320-runners.tar.gz.sha256)
