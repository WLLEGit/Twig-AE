
import argparse
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from results import read_results, metric, read_report
from server import sha256, write_json


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--allow-missing-counters", action="store_true")
    return p.parse_args(argv)


def draw(measured, output):
    import math
    from pathlib import Path
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HERE = Path(__file__).resolve().parent
    OUT = output

    def plot(points, xkey, xlabel, name):
        fig, ax = plt.subplots(figsize=(3.6, 2.3))
        right = ax.twinx()
        fig.subplots_adjust(left=0.16, right=0.84, bottom=0.21, top=0.77)
        xs = [r[xkey] for r in points]
        handles = []
        for axis, metric, color, marker, field in [
            (ax, "Kernel", "#4C78A8", "s", "kernel_us"),
            (right, "Throughput", "#D6455B", "o", "decode_tok_s"),
        ]:
            for method, style in [("twig", "-"), ("tree", "--")]:
                handles += axis.plot(
                    xs,
                    [r[f"{method}_{field}"] for r in points],
                    color=color,
                    marker=marker,
                    linestyle=style,
                    linewidth=1.3,
                    markersize=4,
                    markeredgewidth=0.75,
                    markerfacecolor=color if method == "twig" else "white",
                    label=f"{metric}: {'SGLang-Tree' if method == 'tree' else 'Twig'}",
                )
        ax.set_xticks(xs)
        pad = (max(xs) - min(xs)) * 0.08
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        maximum = max(
            r[f"{method}_kernel_us"] for r in points for method in ("tree", "twig")
        )
        if maximum <= 165:
            ax.set_ylim(0, 180)
            ax.set_yticks([0, 40, 80, 120, 160])
        else:
            step = math.ceil(maximum * 1.1 / 4 / 50) * 50
            ax.set_ylim(0, step * 4)
            ax.set_yticks([step * i for i in range(5)])
        right.set_ylim(0, 800)
        right.set_yticks([0, 200, 400, 600, 800])
        ax.set_ylabel(r"Kernel time ($\mu$s)", labelpad=3, color="#4C78A8")
        right.set_ylabel("Decode throughput (tok/s)", labelpad=3, color="#D6455B")
        ax.set_xlabel(xlabel, labelpad=3)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.55)
        ax.set_axisbelow(True)
        for axis in (ax, right):
            axis.tick_params(length=2.5, width=0.65, pad=2)
            axis.tick_params(axis="y", colors="#4C78A8" if axis is ax else "#D6455B")
            axis.spines["top"].set_visible(False)
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1),
            ncol=2,
            frameon=False,
            columnspacing=0.6,
            handlelength=1.2,
            fontsize=7.5,
        )
        fig.savefig(OUT / name)
        plt.close(fig)

    def main():
        plt.rcParams.update(
            {
                "font.family": "DejaVu Sans",
                "font.size": 9,
                "pdf.fonttype": 42,
                "axes.linewidth": 0.7,
                "axes.edgecolor": "#333333",
                "xtick.labelsize": 8,
                "ytick.labelsize": 8,
                "legend.fontsize": 8,
            }
        )
        OUT.mkdir(parents=True, exist_ok=True)
        data = measured
        nodes = data["nodes"]
        nodes = [
            dict(r, total_nodes=data["batch_size"] * r["nodes_per_request"])
            for r in nodes
        ]
        plot(
            nodes,
            "total_nodes",
            "Batch-wide verification budget",
            "tree_node_sensitivity.pdf",
        )
        for group in (nodes,):
            for r in group:
                print(
                    f"d={r['depth']} k={r['topk']} N={r['nodes_per_request']}: kernel={(r['tree_kernel_us'] / r['twig_kernel_us']):.4f}x decode={(r['twig_decode_tok_s'] / r['tree_decode_tok_s']):.4f}x"
                )

    main()


def main(argv=None):
    a = parse(argv)
    rows = read_results(a.results, "tree_shape", a.allow_missing)
    a.output.mkdir(parents=True, exist_ok=False)
    kernel = read_report(rows, "a100", "kernel-shape-9b")

    def point(depth, topk, nodes):
        selected = [
            r
            for r in kernel["rows"]
            if (r["config"]["depth"], r["config"]["topk"], r["config"]["nodes"])
            == (depth, topk, nodes)
        ]
        if len(selected) != 4:
            raise ValueError("Require all four measured captures per shape")
        r = dict(depth=depth, topk=topk, nodes_per_request=nodes)
        for m in ["tree", "twig"]:
            r[m + "_kernel_us"] = statistics.mean(p[m + "_us"] for p in selected)
            r[m + "_decode_tok_s"] = metric(
                rows,
                "a100",
                f"shape-d{depth}-k{topk}-n{nodes}-{m}",
                "decode_tok_s",
                a.allow_missing,
            )
        return r

    data = dict(
        batch_size=4,
        nodes=[point(8, 4, n) for n in [8, 16, 32, 64]],
    )
    write_json(a.output / "tree_sensitivity.json", data)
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
