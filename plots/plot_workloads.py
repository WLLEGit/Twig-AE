
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from results import read_results, metric, write_table, pooled_acceptance, table_preview, average_mat
from server import sha256, write_json


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-missing", action="store_true")
    return p.parse_args(argv)


def draw(csv_path, gb10, output):
    import csv, os
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    HERE = os.path.dirname(os.path.abspath(__file__))
    OUT = str(output)
    SYSTEM_NAME = os.environ.get("SYSTEM_NAME", "Twig")

    METHODS = ["SGLang-AR", "SGLang-Tree", "AdaServe", SYSTEM_NAME]
    COLORS = ["#9AA3AF", "#4C78A8", "#F2A900", "#D6455B"]
    EDGE = "#33373D"
    DSETS = ["mbpp", "gsm8k", "sharegpt", "cnn_dailymail"]
    DISP = {
        "mbpp": "MBPP",
        "gsm8k": "GSM8K",
        "sharegpt": "ShareGPT",
        "cnn_dailymail": "CNN/DailyMail",
    }

    rows = list(csv.DictReader(open(csv_path, encoding="utf-8", errors="replace")))

    def a100(ds):
        for r in rows:
            if r["model"] == "27b" and r["dataset"] == ds and int(r["bs"]) == 2:

                def g(k):
                    v = (r.get(k) or "").strip()
                    return float(v) if v else None

                return [
                    g("v_tok_s"),
                    g("t_tok_s"),
                    g("adaserve_tok_s"),
                    g("twig_tok_s"),
                ]
        return None

    GB10 = gb10

    PANELS = [("A100", a100), ("GB10", lambda ds: GB10[ds])]

    plt.rcParams.update(
        {
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "axes.edgecolor": "#333333",
        }
    )

    x = np.arange(len(DSETS))
    bw = 0.20

    fig, axes = plt.subplots(1, 2, figsize=(8.3, 2.24))
    for pi, (ax, (title, getvals)) in enumerate(zip(axes, PANELS)):
        for mi, (name, col) in enumerate(zip(METHODS, COLORS)):
            vals = [getvals(ds)[mi] for ds in DSETS]
            ax.bar(
                x + (mi - 1.5) * bw,
                vals,
                bw,
                color=col,
                edgecolor=EDGE,
                linewidth=0.4,
                label=name,
                zorder=3,
            )
        ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels([DISP[d] for d in DSETS], fontsize=8.5)
        if pi == 0:
            ax.set_ylabel("Throughput (tok/s)")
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
        fontsize=10,
        columnspacing=1.8,
        handlelength=1.5,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(os.path.join(OUT, "dataset_sensitivity.pdf"), bbox_inches="tight")
    print("wrote dataset_sensitivity.pdf")


def main(argv=None):
    a = parse(argv)
    rows = read_results(a.results, "workloads", a.allow_missing)
    a.output.mkdir(parents=True, exist_ok=False)
    methods = ["ar", "tree", "adaserve", "twig"]
    datasets = ["mbpp", "gsm8k", "sharegpt", "cnn_dailymail"]
    fields = [
        "model",
        "dataset",
        "nsamples",
        "bs",
        "q",
        "total_tree_tokens",
        "v_tok_s",
        "t_tok_s",
        "adaserve_tok_s",
        "twig_tok_s",
    ]
    csv_path = a.output / "a100_offline.csv"
    with csv_path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for dataset in datasets:
            evidence = rows.get(("a100", f"workloads-27b-{dataset}-tree-bs2"))
            if evidence is None and not a.allow_missing:
                raise ValueError("Missing tree metadata: " + dataset)
            nodes = evidence["result"]["configuration"]["nodes"] if evidence else 0
            row = dict.fromkeys(fields, "")
            row.update(
                model="27b",
                dataset=dataset,
                bs=2,
                q=nodes,
                total_tree_tokens=2 * nodes,
                nsamples=evidence["result"].get("summary", {}).get("requests", 0)
                if evidence
                else 0,
            )
            for method, column in zip(
                methods, ["v_tok_s", "t_tok_s", "adaserve_tok_s", "twig_tok_s"]
            ):
                row[column] = metric(
                    rows,
                    "a100",
                    f"workloads-27b-{dataset}-{method}-bs2",
                    "decode_tok_s",
                    a.allow_missing,
                )
            writer.writerow(row)
    gb10 = {
        dataset: [
            metric(
                rows,
                "gb10",
                f"workloads-27b-{dataset}-{method}-bs2",
                "decode_tok_s",
                a.allow_missing,
            )
            for method in methods
        ]
        for dataset in datasets
    }
    mats = pooled_acceptance(rows, lambda label: label.split("-")[2])
    write_table(a.output, "workloads-mat", mats)
    means = average_mat(mats, "dataset")
    write_table(a.output, "workloads-mat-mean", means)
    indexed = {r["dataset"]: r for r in means}
    names = {"mbpp": "MBPP", "gsm8k": "GSM8K", "sharegpt": "ShareGPT", "cnn_dailymail": "CNN/DailyMail"}
    table_preview(a.output / "workloads-mat.pdf", ["Dataset", "SGLang-\nTree", "AdaServe", "Twig"],
                  [[names[dataset]] + [f"{indexed[dataset][method]:.2f}" for method in ["tree", "adaserve", "twig"]]
                   for dataset in datasets], font_size=7, padding=1.5, table_width=140, caption=('TABLE V', 'MAT across generation workloads.'))
    draw(csv_path, gb10, a.output)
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
