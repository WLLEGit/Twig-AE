
import argparse
from pathlib import Path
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


def draw(decode_data, kernel_data, output):
    import os
    from pathlib import Path
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    HERE = Path(__file__).resolve().parent
    OUT = output

    def main():
        data = decode_data
        assert data["metric"] == "decode_tok_s", "Do not relabel E2E data"
        plt.rcParams.update(
            {
                "font.size": 8,
                "font.family": "DejaVu Sans",
                "pdf.fonttype": 42,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.linewidth": 0.9,
                "axes.edgecolor": "#333333",
            }
        )
        fig, ax = plt.subplots(figsize=(1.8, 1.1))
        x = np.arange(3)
        for i, (method, color) in enumerate(
            zip(["AR", "Tree", "Twig"], ["#9AA3AF", "#4C78A8", "#D6455B"])
        ):
            ax.bar(
                x + (i - 1) * 0.23,
                [m[method] for m in data["models"]],
                0.23,
                color=color,
                edgecolor="#33373D",
                linewidth=0.5,
                zorder=3,
                label=os.environ.get("SYSTEM_NAME", "Twig")
                if method == "Twig"
                else f"SGLang-{method}",
            )
        ax.set_xticks(
            x,
            [m["name"].replace("Kimi Linear", "Kimi") for m in data["models"]],
            fontsize=7,
        )
        ax.set_xlim(-0.55, 2.65)
        maximum = max(
            m[method] for m in data["models"] for method in ["AR", "Tree", "Twig"]
        )
        upper = np.ceil(maximum * 1.05 / 100) * 100
        ax.set_ylim(0, upper)
        ax.set_yticks(np.arange(0, upper + 1, 300))
        ax.set_ylabel("Throughput\n(tok/s)", fontsize=7, labelpad=2)
        ax.tick_params(axis="both", labelsize=7, length=2, width=0.7)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
        ax.set_axisbelow(True)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            ncol=3,
            loc="upper center",
            frameon=False,
            fontsize=6,
            columnspacing=0.4,
            handlelength=0.7,
            handletextpad=0.3,
            bbox_to_anchor=(0.5, 1.01),
        )
        fig.subplots_adjust(left=0.31, right=0.99, bottom=0.28, top=0.77)
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / "model_generality_throughput.pdf")
        plt.close(fig)
        kernel = kernel_data
        fig, ax = plt.subplots(figsize=(1.8, 1.1))
        for i, (method, color) in enumerate(
            zip(["Tree", "Twig"], ["#4C78A8", "#D6455B"])
        ):
            ax.bar(
                x + (i - 0.5) * 0.30,
                [m[method] for m in kernel["models"]],
                0.30,
                color=color,
                edgecolor="#33373D",
                linewidth=0.5,
                zorder=3,
                label=os.environ.get("SYSTEM_NAME", "Twig")
                if method == "Twig"
                else "SGLang-Tree",
            )
        ax.set_xticks(
            x,
            [m["name"].replace("Kimi Linear", "Kimi") for m in kernel["models"]],
            fontsize=7,
        )
        ax.set_xlim(-0.55, 2.65)
        ax.set_ylim(0, 180)
        ax.set_yticks([0, 80, 160])
        ax.set_ylabel("Kernel time\n($\\mu$s)", fontsize=7, labelpad=2)
        ax.tick_params(axis="both", labelsize=7, length=2, width=0.7)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
        ax.set_axisbelow(True)
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            ncol=2,
            loc="upper center",
            frameon=False,
            fontsize=6.5,
            columnspacing=0.7,
            handlelength=0.9,
            handletextpad=0.3,
            bbox_to_anchor=(0.55, 1.01),
        )
        fig.subplots_adjust(left=0.31, right=0.99, bottom=0.28, top=0.77)
        fig.savefig(OUT / "model_generality_kernel.pdf")
        plt.close(fig)

    main()


def main(argv=None):
    a = parse(argv)
    rows = read_results(a.results, "models", a.allow_missing)
    a.output.mkdir(parents=True, exist_ok=False)
    kernel = read_report(rows, "a100", "kernel-models")
    if kernel["status"] != "complete" or len(kernel["rows"]) != 3:
        raise ValueError("Incomplete model kernels")
    decode = dict(
        metric='decode_tok_s',
        models=[],
    )
    timing = dict(
        metric='kernel_us', models=[]
    )
    for name, tag in [
        ("Kimi Linear", "kimi"),
        ("Ling", "ling"),
        ("Nemotron", "nemotron"),
    ]:
        measured = next(r for r in kernel["rows"] if tag in r["model"].lower())
        decode["models"].append(
            dict(
                name=name,
                **{
                    m: metric(
                        rows,
                        "a100",
                        f"model-{tag}-{m.lower()}",
                        "decode_tok_s",
                        a.allow_missing,
                    )
                    for m in ["AR", "Tree", "Twig"]
                },
            )
        )
        timing["models"].append(
            dict(name=name, **{m: measured[m]["mean_us"] for m in ["Tree", "Twig"]})
        )
    write_json(a.output / "model_generality.json", decode)
    write_json(a.output / "model_generality_kernel.json", timing)
    draw(decode, timing, a.output)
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
