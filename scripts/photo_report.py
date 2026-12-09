"""Offline HTML for the batch-one photo exercise."""
import base64
from html import escape
from pathlib import Path
import re

ARM_GUIDE = "https://learn.arm.com/learning-paths/embedded-and-microcontrollers/visualizing-ethos-u-performance/8-evaluate-output/"
ROOT = Path(__file__).resolve().parents[1]


def table(headings, rows):
    header = "".join(f"<th>{escape(str(col))}</th>" for col in headings)
    body = []
    for row in rows:
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in row)
        body.append(f"<tr>{cells}</tr>")
    return f"<div class='scroll'><table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def pmu_events(text):
    names = re.search(r"Ethos-U PMU Events:\s*\[([^\]]+)\]", text)
    if not names:
        return []
    rows = []
    for index, event in enumerate(names[1].split(",")):
        match = re.search(rf"ethosu_pmu_cntr{index}\s*:\s*(\d+)", text)
        if match:
            rows.append((event.strip().removeprefix("ETHOSU_PMU_"), f"{int(match[1]):,}"))
    return rows


def figure(path, mime, caption):
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<figure><img src="data:image/{mime};base64,{data}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'


def write_report(path, images, digest, predictions, timings, event_rows, event_source):
    original, crop = images
    pmu = table(["Configured PMU event", "Count"], event_rows) if event_rows else "<p>No indexed PMU events were recorded in this log.</p>"
    build_report = escape((ROOT / "examples/vela-mv2.txt").read_text())
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>MobileNet V2 on Corstone-320</title>
<style>
*{{box-sizing:border-box}}body{{font:16px/1.55 system-ui,sans-serif;color:#172b36;background:#f7f9fa;margin:auto;max-width:68rem;padding:2rem}}
h1,h2{{line-height:1.2}}h2{{margin:2.3rem 0 .65rem}}h1{{font-size:2.2rem}}.photos{{display:flex;flex-wrap:wrap;gap:1rem}}
figure{{margin:0}}img{{display:block;height:180px;max-width:100%;object-fit:contain}}figcaption{{font-size:.9rem}}
.scroll,pre{{overflow:auto}}table{{width:100%;border-collapse:collapse;background:white}}td,th{{padding:.6rem;text-align:left;border-bottom:1px solid #c7d4d7}}
th{{background:#124d55;color:white}}code{{overflow-wrap:anywhere}}pre{{padding:1rem;background:white}}summary{{cursor:pointer}}
</style><main><h1>MobileNet V2 on Corstone-320</h1>
<p>Cortex-M85 CPU and Ethos-U85-128 delegation · one image per inference</p>
<div class="photos">{figure(original,"jpeg","Original photograph")}{figure(crop,"png","224 × 224 center crop")}</div>
<p>The runner receives 150,528 normalized float32 values in [1, 3, 224, 224] order, or 602,112 bytes (588 KiB).
An int8 tensor of the same shape occupies 150,528 bytes (147 KiB).</p>
<h2>Classification</h2>{table(["Path","First label","Second","Third","NPU calls","NPU PMU cycles"],predictions)}
<p>Parentheses show raw scores. Input SHA-256 <code>{escape(digest)}</code></p>
<h2>CPU versus NPU-enabled throughput</h2>{table(["Path","FVP CPU timer cycles","Host elapsed (s)","Host simulator replay (images/s)"],timings)}
<p>Host rate = one completed image / elapsed seconds around the FVP process. Time includes simulator startup, inference, semihosting I/O and shutdown.
The CPU timer column is a functional simulation counter. For device throughput, time repeated forward calls on the same board after warm-up and divide completed images by elapsed seconds for each path.</p>
<details><summary>Calculate device throughput from a paired hardware run</summary>
<p>Use the same number of completed images and a common end-to-end timing window on the board.</p>
<form id="rates"><label>Images per path <input name="images" type="number" min="1" step="1" required></label>
<label>CPU elapsed seconds <input name="cpu" type="number" step="any" min="0" required></label>
<label>NPU-enabled elapsed seconds <input name="npu" type="number" step="any" min="0" required></label>
<p><output aria-live="polite"></output></p></form></details>
<script>
const form = document.getElementById("rates");
form.addEventListener("input", () => {{
  const [images, cpu, npu] = ["images", "cpu", "npu"].map(name => form.elements[name].valueAsNumber);
  const valid = Number.isInteger(images) && images > 0 && cpu > 0 && npu > 0;
  form.querySelector("output").textContent = valid
    ? `CPU: ${{(images/cpu).toFixed(2)}} images/s · NPU-enabled: ${{(images/npu).toFixed(2)}} images/s · Throughput ratio: ${{(cpu/npu).toFixed(2)}}×`
    : "";
}});
</script>
<h2>Vela test batch estimate</h2>
<p>The compiler estimates <strong>11.17 ms per batch · 89.51 inferences/s</strong> at batch size 1, with a 1 GHz NPU,
384 KiB dedicated SRAM and the DRAM Mid configuration. It reports 11,172,527 total cycles, 300,987,520 MACs and
28.70 MB SRAM / 16.78 MB DRAM traffic per inference. This estimate describes the bundled NPU compilation.</p>
<h2>Operator delegation</h2><p>ExecuTorch partitions 419 nodes into one delegated subgraph and leaves 3 outside it.
These include CPU-side quantization, dequantization and a graph result selection. Vela counts 65 NPU operators inside the compiled network.
The runtime NPU call count above shows how often the delegate was invoked.</p>
<details><summary>Full compiler report and operator-by-operator delegation</summary><pre>{build_report}</pre></details>
<h2>Ethos-U performance counters</h2><p>{escape(event_source)}</p>{pmu}
<p>Read/write events count bus data beats. A byte conversion needs the transfer width.
The NPU PMU cycle counter covers accelerator activity. Its scope differs from end-to-end inference and Vela’s modeled total.</p>
<p><a href="{ARM_GUIDE}">Arm learning path · Evaluate Ethos-U performance</a></p></main></html>""", encoding="utf-8")
