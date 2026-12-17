"""Print a Markdown summary table (and JSON) from one or more evaluation JSON files.

Example
-------
    python scripts/summarize_eval.py \
        --groups "PPO, anpassad belöning=results/eval/dtc_shaped_s1.json,results/eval/dtc_shaped_s2.json,results/eval/dtc_shaped_s3.json" \
                 "PPO, native belöning=results/eval/dtc_native_s1.json,results/eval/dtc_native_s2.json,results/eval/dtc_native_s3.json" \
                 "Slumpmässig policy=results/eval/random.json" \
        --out results/eval/summary_table.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

METRICS = [
    ("kills", "Dödade fiender", "{:.2f}"),
    ("accuracy", "Träffsäkerhet", "{:.1%}"),
    ("steps", "Episodlängd (beslut)", "{:.1f}"),
    ("native_reward", "Native-avkastning", "{:.2f}"),
    ("reward", "Träningsavkastning (egen belöning)", "{:.2f}"),
    ("shots", "Skott per episod", "{:.1f}"),
    ("damage_dealt", "Utdelad skada", "{:.1f}"),
    ("damage_taken", "Mottagen skada", "{:.1f}"),
]


def _parse_group(spec: str) -> tuple[str, list[Path]]:
    if "=" not in spec:
        raise SystemExit(f"Group must look like 'Label=file1.json,file2.json': got {spec!r}")
    label, raw = spec.split("=", 1)
    paths = [Path(p.strip()) for p in raw.split(",") if p.strip()]
    for p in paths:
        if not p.is_file():
            raise SystemExit(f"Evaluation JSON not found: {p}")
    return label.strip(), paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize evaluation JSON files as a Markdown table.")
    parser.add_argument("--groups", nargs="+", required=True, help="'Label=json[,json...]' entries")
    parser.add_argument("--out", default=None, help="Optional JSON output with the aggregated numbers")
    parser.add_argument("--md-out", default=None, help="Optional path for the Markdown table (UTF-8)")
    args = parser.parse_args(argv)

    rows: list[dict[str, Any]] = []
    for spec in args.groups:
        label, paths = _parse_group(spec)
        episodes: list[dict[str, Any]] = []
        runs = 0
        for path in paths:
            payload = json.loads(path.read_text(encoding="utf-8"))
            episodes.extend(payload.get("episodes", []))
            runs += 1
        row: dict[str, Any] = {"label": label, "runs": runs, "episodes": len(episodes)}
        for key, _, _ in METRICS:
            vals = np.asarray([float(e.get(key, 0.0)) for e in episodes], dtype=np.float64)
            row[key] = {"mean": float(vals.mean()), "std": float(vals.std())}
        row["death_rate"] = float(np.mean([1.0 if e.get("died") else 0.0 for e in episodes]))
        rows.append(row)

    header = "| Policy | " + " | ".join(name for _, name, _ in METRICS) + " | Dödsfrekvens |"
    align = "|---|" + "|".join(["---:"] * (len(METRICS) + 1)) + "|"
    lines = [header, align]
    for row in rows:
        cells = []
        for key, _, fmt in METRICS:
            cells.append(f"{fmt.format(row[key]['mean'])} ± {fmt.format(row[key]['std'])}")
        cells.append(f"{row['death_rate']*100:.0f}%")
        lines.append(f"| {row['label']} ({row['runs']} körn., {row['episodes']} ep.) | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print(table)

    if args.md_out:
        md_path = Path(args.md_out)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(table + "\n", encoding="utf-8")
        print(f"\n[summary] Wrote {md_path.resolve()}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[summary] Wrote {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
