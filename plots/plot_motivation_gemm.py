
import argparse
import csv
import io
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from results import read_results, read_report
from server import sha256, write_json


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--allow-missing-counters", action="store_true")
    return p.parse_args(argv)


def gemm_csv(report):
    if report["status"] != "completed" or report["task"] != "gemm":
        raise ValueError("Incomplete GEMM report")
    if report["shapes"] != dict(hidden=4096, intermediate=12288):
        raise ValueError("The original plot uses Qwen3.5-9B MLP dimensions")
    rows = report["rows"]
    ns = [row["n"] for row in rows]
    if ns != [
        1,
        8,
        16,
        32,
        48,
        64,
        80,
        96,
        112,
        128,
        144,
        160,
        176,
        192,
        208,
        224,
        240,
        256,
        320,
        384,
        512,
        768,
        1024,
        1536,
        2048,
    ]:
        raise ValueError("Require the complete measured 25-point row sweep")
    buffer = io.StringIO()
    fields = ["n", "us_gateup", "us_down", "us_mlp"]
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        if min(row[k] for k in fields[1:]) <= 0:
            raise ValueError("Unmeasured or invalid GEMM latency")
        if abs(row["us_gateup"] + row["us_down"] - row["us_mlp"]) > 1e-6:
            raise ValueError("GEMM total does not match its components")
        writer.writerow({k: row[k] for k in fields})
    return buffer.getvalue()


def draw(data_dir, output):
    import csv, os
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    HERE = os.path.dirname(os.path.abspath(__file__))
    DATA = str(data_dir)
    OUTPUT = str(output)
    os.makedirs(OUTPUT, exist_ok=True)
    ORG, GRN, BLU = "#ED7D31", "#70AD47", "#4472C4"
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "figure.dpi": 150,
        }
    )
    W = 3.35

    def load_gemm(path):
        ns, us = [], []
        with open(path) as fh:
            for r in csv.DictReader(fh):
                ns.append(int(r["n"]))
                us.append(float(r["us_mlp"]))
        return np.array(ns), np.array(us)

    fig, ax = plt.subplots(figsize=(W, 2.0))
    curves = [("gemm_rows_a100.csv", "A100", ORG, "o", "-")]
    if os.path.exists(os.path.join(DATA, "gemm_rows_gb10.csv")):
        curves.append(("gemm_rows_gb10.csv", "GB10", BLU, "^", "--"))

    KNEE = {"A100": 128, "GB10": 256}
    for fn, lab, col, mk, ls in curves:
        ns, us = load_gemm(os.path.join(DATA, fn))
        ax.plot(ns, us / 1000, marker=mk, ls=ls, color=col, ms=3.5, lw=1.4, label=lab)
        ax.axvline(KNEE.get(lab, 128), color=col, lw=1.0, ls="--", alpha=0.85)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=10)
    xt = [1, 4, 16, 64, 256, 1024]
    ax.set_xticks(xt)
    ax.set_xticklabels(xt)
    ax.set_xlabel("input rows $n$ ($=B \\times T$ verify tokens)")
    ax.set_ylabel("MLP GEMM time / layer (ms)")
    ax.grid(alpha=0.25, lw=0.5, which="both")
    ax.annotate(
        "weight-bound:\ntokens $\\approx$ free",
        (3.2, 0.30),
        fontsize=7,
        color="#555555",
        ha="center",
    )
    ax.annotate(
        "compute-bound:\npay per token",
        (700, 0.42),
        fontsize=7,
        color="#555555",
        ha="center",
    )
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(os.path.join(OUTPUT, "fig3c.pdf"), bbox_inches="tight")
    print("wrote output/fig3c.pdf")


def main(argv=None):
    a = parse(argv)
    rows = read_results(a.results, "motivation_gemm", a.allow_missing)
    a.output.mkdir(parents=True, exist_ok=False)
    data = a.output / "data"
    data.mkdir()
    for platform in ["a100", "gb10"]:
        report = read_report(rows, platform, "kernel-gemm-9b")
        (data / f"gemm_rows_{platform}.csv").write_text(gemm_csv(report))
    draw(data, a.output)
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
