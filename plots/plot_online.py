
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from results import read_results, metric
from server import sha256, write_json


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-missing", action="store_true")
    return p.parse_args(argv)


def draw(csv_path, gb_ttft, gb_tpot, output):
    import csv, os
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    HERE = os.path.dirname(os.path.abspath(__file__))
    OUT = str(output)
    CSV = str(csv_path)
    SYSTEM_NAME = os.environ.get("SYSTEM_NAME", "Twig")

    METHODS = ["SGLang-AR", "SGLang-Tree", "AdaServe", SYSTEM_NAME]
    CSV_KEY = {"SGLang-AR": "V", "SGLang-Tree": "T", "AdaServe": "A", SYSTEM_NAME: "WY"}
    COL = ["#9AA3AF", "#4C78A8", "#F2A900", "#D6455B"]
    EDGE = "#33373D"
    STATS = ["mean", "p50", "p99"]

    def a100_panel(cols, div=1.0):
        rows = {r["method"]: r for r in csv.DictReader(open(CSV, encoding="utf-8"))}
        return {m: [float(rows[CSV_KEY[m]][c]) / div for c in cols] for m in METHODS}

    DGX_TTFT = gb_ttft
    DGX_TPOT = gb_tpot

    PANELS = [
        (
            "A100  TTFT",
            "TTFT (s)",
            a100_panel(["ttft_mean_ms", "ttft_p50_ms", "ttft_p99_ms"], div=1000.0),
        ),
        (
            "A100  TPOT",
            "TPOT (ms)",
            a100_panel(["tpot_request_mean_ms", "tpot_p50_ms", "tpot_p99_ms"]),
        ),
        ("GB10  TTFT", "TTFT (s)", DGX_TTFT),
        ("GB10  TPOT", "TPOT (ms)", DGX_TPOT),
    ]

    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "axes.edgecolor": "#333333",
        }
    )

    gx = np.arange(len(STATS))
    nb = len(METHODS)
    bw = 0.18
    fig, axes = plt.subplots(1, 4, figsize=(14.0, 2.7))
    for ax, (title, ylabel, data) in zip(axes, PANELS):
        ax.set_box_aspect(0.6)
        for ci, (name, col) in enumerate(zip(METHODS, COL)):
            ax.bar(
                gx + (ci - (nb - 1) / 2) * bw,
                data[name],
                bw,
                color=col,
                label=name,
                edgecolor=EDGE,
                linewidth=0.5,
                zorder=3,
            )
        ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
        ax.set_ylabel(ylabel)
        ax.set_xticks(gx)
        ax.set_xticklabels(STATS)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(5))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        fontsize=11,
        columnspacing=1.8,
        handlelength=1.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(os.path.join(OUT, "online.pdf"), bbox_inches="tight")
    print("wrote online.pdf")


def main(argv=None):
    a = parse(argv)
    rows = read_results(a.results, "online", a.allow_missing)
    a.output.mkdir(parents=True, exist_ok=False)
    methods = ["ar", "tree", "adaserve", "twig"]
    names = ["SGLang-AR", "SGLang-Tree", "AdaServe", "Twig"]
    fields = [
        "method",
        "ttft_mean_ms",
        "ttft_p50_ms",
        "ttft_p99_ms",
        "tpot_request_mean_ms",
        "tpot_p50_ms",
        "tpot_p99_ms",
    ]
    csv_path = a.output / "a100_online.csv"
    with csv_path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for method, key in zip(methods, ["V", "T", "A", "WY"]):
            label = "online-main-" + method
            if ("a100", label) not in rows and method in ("tree", "twig"):
                label = "online-load-r125-g10-" + method
            row = dict(method=key)
            for field, prefix in [("ttft_ms", "ttft"), ("tpot_ms", "tpot")]:
                for stat in ["mean", "p50", "p99"]:
                    column = (
                        "tpot_request_mean_ms"
                        if field == "tpot_ms" and stat == "mean"
                        else prefix + "_" + stat + "_ms"
                    )
                    row[column] = metric(
                        rows, "a100", label, field + "." + stat, a.allow_missing
                    )
            writer.writerow(row)
    ttft = {
        name: [
            metric(
                rows,
                "gb10",
                "online-main-" + method,
                "ttft_ms." + stat,
                a.allow_missing,
            )
            / 1000
            for stat in ["mean", "p50", "p99"]
        ]
        for method, name in zip(methods, names)
    }
    tpot = {
        name: [
            metric(
                rows,
                "gb10",
                "online-main-" + method,
                "tpot_ms." + stat,
                a.allow_missing,
            )
            for stat in ["mean", "p50", "p99"]
        ]
        for method, name in zip(methods, names)
    }
    draw(csv_path, ttft, tpot, a.output)
    write_json(
        a.output / "plot-provenance.json",
        dict(
            inputs=[
                {k: v for k, v in row.items() if k != "result"} for row in rows.values()
            ],
            script_sha256=sha256(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
