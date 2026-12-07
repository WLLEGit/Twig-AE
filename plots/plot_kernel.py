
import argparse
import csv
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from results import read_results, read_report, write_table, table_preview
from server import sha256, write_json


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--allow-missing-counters", action="store_true")
    return p.parse_args(argv)


def ncu_values(path, method=None):
    lines = path.read_text().splitlines()
    start = next(
        (
            i
            for i, line in enumerate(lines)
            if {"Metric Name", "Metric Value"} <= set(next(csv.reader([line])))
        ),
        None,
    )
    if start is None:
        raise ValueError("No NCU metric header at " + str(path))
    metrics = {}
    for row in csv.DictReader(lines[start:]):
        name = row.get("Metric Name")
        if name not in (
            "sm__warps_active.avg.pct_of_peak_sustained_active",
            "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
        ):
            continue
        if method:
            pattern = (
                "fused_sigmoid_gating_delta_rule_update_kernel"
                if method == "tree"
                else r"_wy_solve3[cd]"
            )
            if not re.search(pattern, row.get("Kernel Name", "")):
                raise ValueError(
                    "NCU report does not contain the selected solve kernel"
                )
        if name in metrics:
            raise ValueError("Expected exactly one solve-kernel launch per NCU report")
        if row.get("Metric Unit") not in ("%", "pct"):
            raise ValueError(
                "Unexpected NCU metric unit: " + str(row.get("Metric Unit"))
            )
        value = float(row["Metric Value"].replace(",", ""))
        if not 0 <= value <= 100:
            raise ValueError("Invalid NCU percentage")
        metrics[name] = value
    if len(metrics) != 2:
        raise ValueError("Incomplete occupancy/L1-shared metrics at " + str(path))
    return dict(
        occupancy_percent=metrics["sm__warps_active.avg.pct_of_peak_sustained_active"],
        l1_shared_percent=metrics[
            "l1tex__throughput.avg.pct_of_peak_sustained_elapsed"
        ],
    )


def main(argv=None):
    a = parse(argv)
    rows = read_results(a.results, "kernel", a.allow_missing)
    a.output.mkdir(parents=True, exist_ok=False)
    table = []
    for platform in sorted({p for p, _ in rows}):
        report = read_report(rows, platform, "kernel-core-9b")
        for r in report["rows"]:
            entry = dict(
                platform=platform,
                batch=r["batch"],
                tree_us=r["tree_us"],
                twig_us=r["twig_us"],
                speedup=r["tree_us"] / r["twig_us"],
            )
            for method in ["tree", "twig"]:
                label = f"kernel-counter-b{r['batch']}-{method}"
                evidence = rows.get((platform, label))
                if evidence is None:
                    if a.allow_missing_counters:
                        continue
                    raise ValueError("Missing NCU case: " + label)
                counter = Path(evidence["path"]).parent.parent / (label + ".csv")
                check = read_report(rows, platform, label)
                if (
                    len(check["rows"]) != 1
                    or check["rows"][0]["batch"] != r["batch"]
                    or check["rows"][0]["counter_method"] != method
                ):
                    raise ValueError("NCU batch/method mismatch")
                entry.update(
                    {
                        method + "_" + k: v
                        for k, v in ncu_values(counter, method).items()
                    }
                )
                evidence.setdefault("reports", []).append(
                    dict(path=str(counter), sha256=sha256(counter))
                )
            table.append(entry)
    write_table(a.output, "kernel", table)
    display = []
    for r in table:
        display.append([
            r["platform"].upper(), str(r["batch"]), f"{r['tree_us']:.0f}",
            f"{r['twig_us']:.3g}", f"<b>{r['speedup']:.1f}×</b>",
            *[f"{r[method + '_' + metric]:.1f}%"
              for metric in ["occupancy_percent", "l1_shared_percent"]
              for method in ["tree", "twig"]],
        ])
    table_preview(a.output / "kernel.pdf",
                  ["Plat.", "<i>B</i>", "Serial", "Twig", "Speedup", "Serial", "Twig", "Serial", "Twig"],
                  display, groups=[("Latency (µs)", 2, 4), ("Occupancy", 5, 6), ("L1/shared", 7, 8)], font_size=8, padding=4.5, caption=('TABLE VII', 'Per-layer Gated DeltaNet tree-verification efficiency on Qwen3.5-9B.'))
    write_json(
        a.output / "plot-provenance.json",
        dict(
            inputs=[
                {k: v for k, v in r.items() if k != "result"} for r in rows.values()
            ],
            script_sha256=sha256(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
