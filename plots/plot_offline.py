import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from results import read_results, metric, write_table, table_preview, average_mat
from server import sha256, write_json


def draw_a100(csv_path, output):
    import csv, os
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    HERE = os.path.dirname(os.path.abspath(__file__))
    OUT = str(output)
    CSV = str(csv_path)
    SYSTEM_NAME = os.environ.get("SYSTEM_NAME", "Twig")

    MODELS = [("4b", "4B"), ("9b", "9B"), ("27b", "27B"), ("122b", "122B")]
    BS_ALL = [1, 2, 4, 8]
    METHODS = ["SGLang-AR", "SGLang-Tree", "AdaServe", SYSTEM_NAME]
    COLS_CSV = ["v_tok_s", "t_tok_s", "adaserve_tok_s", "twig_tok_s"]
    COLORS = ["#9AA3AF", "#4C78A8", "#F2A900", "#D6455B"]
    EDGE = "#33373D"
    bar_w = 0.20

    def fnum(s):
        s = (s or "").strip()
        try:
            v = float(s)
            return v if v > 0 else None
        except ValueError:
            return None

    def load():
        rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
        data = {}
        for key, disp in MODELS:
            tbl = {}
            for bs in BS_ALL:
                cand = [
                    r
                    for r in rows
                    if r["model"] == key
                    and r["dataset"] == "mbpp"
                    and int(r["bs"]) == bs
                ]
                if bs == 1:
                    cand = [r for r in cand if int(r["q"]) == 64] or cand
                r = cand[0] if cand else None
                tbl[bs] = [fnum(r[c]) if r else None for c in COLS_CSV]
            data[disp] = tbl
        return data

    def main():
        DATA = load()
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
        fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.0))
        for ax, (model, table) in zip(axes, DATA.items()):
            ax.set_box_aspect(0.6)
            for mi, (name, col) in enumerate(zip(METHODS, COLORS)):
                xs, vals = [], []
                for xi, bs in enumerate(BS_ALL):
                    v = table[bs][mi]
                    if v is not None:
                        xs.append(xi + (mi - 1.5) * bar_w)
                        vals.append(v)
                ax.bar(
                    xs,
                    vals,
                    bar_w,
                    label=name,
                    color=col,
                    edgecolor=EDGE,
                    linewidth=0.5,
                    zorder=3,
                )
            ax.set_xticks(np.arange(len(BS_ALL)))
            ax.set_xticklabels([str(b) for b in BS_ALL])
            ax.set_xlabel("Batch size")
            ax.set_title(f"Qwen3.5-{model}", fontsize=11, fontweight="bold", pad=6)
            ax.grid(axis="y", color="#DDDDDD", linewidth=0.6, zorder=0)
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ytop = ax.get_ylim()[1]
            for xi, bs in enumerate(BS_ALL):
                missing = [mi for mi in range(len(METHODS)) if table[bs][mi] is None]
                groups = []
                for mi in missing:
                    if groups and mi == groups[-1][-1] + 1:
                        groups[-1].append(mi)
                    else:
                        groups.append([mi])
                for group in groups:
                    xpos = xi + (np.mean(group) - 1.5) * bar_w
                    ax.text(
                        xpos,
                        ytop * 0.03,
                        "OOM",
                        rotation=90,
                        ha="center",
                        va="bottom",
                        fontsize=10 if len(group) > 1 else 8,
                        color="#B00020",
                        fontweight="bold",
                        clip_on=True,
                        zorder=5,
                    )
        axes[0].set_ylabel("Decode throughput (tok/s)")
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
        fig.savefig(os.path.join(OUT, "a100_offline.pdf"), bbox_inches="tight")
        print("wrote a100_offline.pdf")

    main()


def draw_gb10(data, output):
    import numpy as np
    import os
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    HERE = os.path.dirname(os.path.abspath(__file__))
    OUT = str(output)
    SYSTEM_NAME = os.environ.get("SYSTEM_NAME", "Twig")
    DATA = data

    BS_ALL = [1, 2, 4, 8]
    METHODS = ["SGLang-AR", "SGLang-Tree", "AdaServe", SYSTEM_NAME]
    COLORS = ["#9AA3AF", "#4C78A8", "#F2A900", "#D6455B"]
    EDGE = "#33373D"
    bar_w = 0.20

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

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.1))

    for ax, (model, table) in zip(axes, DATA.items()):
        ax.set_box_aspect(0.6)
        for mi, (name, col) in enumerate(zip(METHODS, COLORS)):
            xs, vals = [], []
            for xi, bs in enumerate(BS_ALL):
                v = table[bs][mi]
                if v is not None:
                    xs.append(xi + (mi - 1.5) * bar_w)
                    vals.append(v)
            ax.bar(
                xs,
                vals,
                bar_w,
                label=name,
                color=col,
                edgecolor=EDGE,
                linewidth=0.5,
                zorder=3,
            )

        ax.set_xticks(np.arange(len(BS_ALL)))
        ax.set_xticklabels([f"{b}" for b in BS_ALL])
        ax.set_xlabel("Batch size")
        ax.set_title(f"Qwen3.5-{model}", fontsize=11, fontweight="bold", pad=6)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(5))

        ytop = ax.get_ylim()[1]
        for xi, bs in enumerate(BS_ALL):
            missing = [mi for mi in range(len(METHODS)) if table[bs][mi] is None]
            groups = []
            for mi in missing:
                if groups and mi == groups[-1][-1] + 1:
                    groups[-1].append(mi)
                else:
                    groups.append([mi])
            for group in groups:
                xpos = xi + (np.mean(group) - 1.5) * bar_w
                ax.text(
                    xpos,
                    ytop * 0.03,
                    "OOM",
                    rotation=90,
                    ha="center",
                    va="bottom",
                    fontsize=10 if len(group) > 1 else 8,
                    color="#B00020",
                    fontweight="bold",
                    clip_on=True,
                    zorder=5,
                )

    axes[0].set_ylabel("Decode throughput (tok/s)")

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
    fig.savefig(os.path.join(OUT, "gb10_offline.pdf"), bbox_inches="tight")
    print("wrote gb10_offline.pdf")


def acceptance_table(rows, out):
    table = []
    for (platform, label), evidence in sorted(rows.items()):
        result = evidence["result"]
        config = result["configuration"]
        if config["method"] == "ar":
            continue
        item = dict(
            platform=platform,
            model=Path(config["model"]).name,
            batch=config["batch"],
            method=config["method"],
            status=result["status"],
        )
        root = Path(evidence["path"]).parent
        provenance = root / "input-provenance.json"
        if provenance.exists():
            item["input_sha256"] = json.loads(provenance.read_text()).get(
                "prompt_sha256"
            )
        if result["status"] != "completed":
            if not evidence["failure_kind"]:
                raise ValueError("Incomplete MAT result: " + label)
            item.update(
                dataset=label,
                pooled_mat=None,
                requests=0,
                completion_tokens=0,
                verify_rounds=0,
            )
        else:
            data = json.loads((root / "measured-requests.json").read_text())
            if not data or any(
                row.get("error") or row.get("spec_verify_ct", 0) <= 0 for row in data
            ):
                raise ValueError("Missing acceptance counts: " + label)
            tokens = sum(row["completion_tokens"] for row in data)
            rounds = sum(row["spec_verify_ct"] for row in data)
            item.update(
                dataset="mbpp",
                requests=len(data),
                completion_tokens=tokens,
                verify_rounds=rounds,
                pooled_mat=tokens / rounds,
            )
        table.append(item)
    write_table(out, "offline-mat", table)
    means = average_mat(table, "model")
    write_table(out, "offline-mat-mean", means)
    indexed = {r["model"]: r for r in means}
    models = ["Qwen3.5-" + name for name in ["4B", "9B", "27B", "122B-A10B"]]
    table_preview(out / "offline-mat.pdf", ["Model", "SGLang-\nTree", "AdaServe", "Twig"],
                  [[model] + [f"{indexed[model][method]:.2f}" for method in ["tree", "adaserve", "twig"]]
                   for model in models if model in indexed], font_size=7, padding=1.5, table_width=140, caption=('TABLE III', 'Mean accepted tokens (MAT) on MBPP.'))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-missing", action="store_true")
    a = p.parse_args(argv)
    rows = read_results(a.results, "offline", a.allow_missing)
    a.output.mkdir(parents=True, exist_ok=False)
    acceptance_table(rows, a.output)
    methods = ["ar", "tree", "adaserve", "twig"]
    if any(platform == "a100" for platform, _ in rows):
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
            for model in ["4B", "9B", "27B", "122B-A10B"]:
                for batch in [1, 2, 4, 8]:
                    label = f"a100-{model.lower()}-tree-bs{batch}"
                    evidence = rows.get(("a100", label))
                    if evidence is None and not a.allow_missing:
                        raise ValueError("Missing tree metadata: " + label)
                    nodes = (
                        evidence["result"]["configuration"]["nodes"] if evidence else 0
                    )
                    count = (
                        evidence["result"].get("summary", {}).get("requests", 0)
                        if evidence
                        else 0
                    )
                    row = dict(
                        model=model.lower().replace("-a10b", ""),
                        dataset="mbpp",
                        bs=batch,
                        q=nodes,
                        total_tree_tokens=batch * nodes,
                        nsamples=count,
                    )
                    for method, column in zip(methods, fields[-4:]):
                        row[column] = metric(
                            rows,
                            "a100",
                            f"a100-{model.lower()}-{method}-bs{batch}",
                            "decode_tok_s",
                            a.allow_missing,
                        )
                    writer.writerow(row)
        draw_a100(csv_path, a.output)
    if any(platform == "gb10" for platform, _ in rows):
        data = {}
        for model in ["4B", "9B", "27B"]:
            data[model] = {}
            for batch in [1, 2, 4, 8]:
                values = []
                for method in methods:
                    label = f"gb10-{model.lower()}-{method}-bs{batch}"
                    evidence = rows.get(("gb10", label))
                    value = metric(rows, "gb10", label, "decode_tok_s", a.allow_missing)
                    values.append(
                        None if evidence and evidence["failure_kind"] else value
                    )
                data[model][batch] = values
        draw_gb10(data, a.output)
    write_json(
        a.output / "plot-provenance.json",
        dict(
            inputs=[
                {k: v for k, v in row.items() if k != "result"} for row in rows.values()
            ],
            plot_script_sha256=sha256(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
