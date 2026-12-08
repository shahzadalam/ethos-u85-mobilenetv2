"""Compare the two bundled MobileNet V2 programs on one real photo."""
import argparse
import hashlib
import html
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageOps

from compare import read_run

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "cpu": "mv2_arm_ethos-u85-128.pte",
    "npu": "mv2_arm_delegate_ethos-u85-128.pte",
}


def prepare(photo, folder):
    with Image.open(photo) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
    # Torchvision MobileNet_V2_Weights.DEFAULT (V2) evaluation transform.
    w, h = rgb.size
    size = (232, 232*h//w) if w <= h else (232*w//h, 232)
    resized = rgb.resize(size, Image.Resampling.BILINEAR)
    x, y = (round((n - 224) / 2) for n in resized.size)
    crop = resized.crop((x, y, x+224, y+224))
    crop.save(folder / "crop.png")
    rgb.thumbnail((800, 800))
    rgb.save(folder / "original.jpg", quality=85)
    pixels = np.asarray(crop, dtype=np.float32) / 255
    mean = np.array([.485, .456, .406], dtype=np.float32)
    std = np.array([.229, .224, .225], dtype=np.float32)
    ((pixels-mean)/std).transpose(2, 0, 1).astype("<f4").tofile(folder / "input.bin")


def run(mode, folder, fvp, elf):
    # The simulated program sees simple relative paths, including when the
    # user's photo or project path contains spaces.
    (folder / f"{mode}.pte").symlink_to(ROOT / "assets/models" / MODELS[mode])
    prefix = "mps4_board.subsystem.cpu0.semihosting-"
    settings = [
        "mps4_board.subsystem.ethosu.num_macs=128",
        "mps4_board.visualisation.disable-visualisation=1",
        "vis_hdlcd.disable_visualisation=1",
        "mps4_board.telnetterminal0.start_telnet=0",
        "mps4_board.uart0.out_file=-",
        "mps4_board.uart0.unbuffered_output=1",
        "mps4_board.uart0.shutdown_on_eot=1",
        prefix+"enable=1", prefix+"stack_base=0", prefix+"heap_limit=0",
        prefix+f"cmd_line=executor_runner -m {mode}.pte -i input.bin -o {mode}",
    ]
    cmd = [fvp, "-a", str(elf), "--timelimit", "600"]
    for setting in settings:
        cmd.extend(["-C", setting])
    log = folder / f"{mode}.log"
    print(f"Running {mode.upper()} on Corstone-320. Log: {log}", flush=True)
    with log.open("w") as out:
        result = subprocess.run(cmd, cwd=folder, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError(f"FVP exited with status {result.returncode}. See {log}")
    counters = read_run(log, mode == "npu")
    output = folder / f"{mode}-0.bin"
    if not output.exists() or output.stat().st_size != 4000:
        raise ValueError(f"Expected 1,000 float32 scores. See {log}")
    scores = np.fromfile(output, dtype="<f4")
    if not np.isfinite(scores).all():
        raise ValueError(f"Nonfinite {mode} scores. See {log}")
    return scores, counters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--elf", type=Path, default=ROOT / "runners/mv2-photo.elf")
    args = parser.parse_args()
    fvp = shutil.which(os.environ.get("FVP_BIN", "FVP_Corstone_SSE-320"))
    if not fvp or not args.elf.is_file():
        parser.error("Load the FVP environment and build the photo runner. See README.")
    labels = (ROOT / "assets/imagenet-labels.txt").read_text().splitlines()
    if len(labels) != 1000:
        parser.error("Expected 1,000 ImageNet labels")
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="photo-", dir=logs))
    prepare(args.photo, folder)
    digest = hashlib.sha256((folder / "input.bin").read_bytes()).hexdigest()
    rows = []
    for mode in MODELS:
        scores, (_, cycles, calls) = run(mode, folder, str(Path(fvp).resolve()), args.elf.resolve())
        top = np.argsort(-scores, kind="stable")[:3]
        names = [f"{html.escape(labels[i])} ({scores[i]:.3f})" for i in top]
        print(f"{mode.upper()}: " + ", ".join(labels[i] for i in top))
        cells = [mode.upper(), *names, f"{calls:,}", f"{cycles:,}"]
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    report = folder / "result.html"
    report.write_text(f"""<!doctype html><meta charset="utf-8"><title>MobileNet V2 photo comparison</title>
<style>body{{font:18px system-ui;max-width:64em;margin:2em auto;padding:0 1em}}figure{{display:inline-block;margin:0 1em 1em 0}}img{{max-height:224px;max-width:100%}}th,td{{text-align:left;padding:.55em;border-bottom:1px solid #ccc}}</style>
<h1>MobileNet V2 photo comparison</h1>
<figure><img src="original.jpg" alt="Original photograph"><figcaption>Original photo</figcaption></figure>
<figure><img src="crop.png" alt="Center crop"><figcaption>224 × 224 input to both models</figcaption></figure>
<table><tr><th>Run</th><th>First label</th><th>Second</th><th>Third</th><th>NPU calls</th><th>NPU cycles</th></tr>
{''.join(rows)}</table><p>Values in parentheses are raw model scores. Equal scores appear in class-index order.</p>
<p>Input tensor SHA-256: <code>{digest}</code></p>""", encoding="utf-8")
    print(f"Open {report} in your browser.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc))
