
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


def draw(measured, output):
    import os
    from pathlib import Path
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    HERE = Path(__file__).resolve().parent
    OUT = output
    SYSTEM_NAME = os.environ.get("SYSTEM_NAME", "Twig")
    ORDER = [
        "tree",
        "levelsync",
        "prefill_replay",
        "levelsync_compact",
        "prefill_compact",
        "twig_compact",
    ]
    COLORS = ["#9AA3AF", "#4C78A8", "#F2A900", "#4C78A8", "#F2A900", "#D6455B"]
    EDGE = "#33373D"

    def main():
        data = measured["methods"]
        OUT.mkdir(parents=True, exist_ok=True)
        plt.rcParams.update(
            {
                "font.size": 11,
                "font.family": "DejaVu Sans",
                "pdf.fonttype": 42,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.linewidth": 0.9,
                "axes.edgecolor": "#333333",
                "hatch.linewidth": 0.45,
            }
        )
        for kind, key, xlabel, xmax, ticks in [
            ("kernel", "kernel_us", r"Latency ($\mu$s)", 360, [0, 150, 300]),
            ("decode", "decode_tok_s", "Throughput (tok/s)", 700, [0, 300, 600]),
        ]:
            suffix = "S" if kind == "kernel" else "S/R"
            labels = ["Tree", "LS", "AM", f"LS+{suffix}", f"AM+{suffix}", SYSTEM_NAME]
            layout = os.environ.get("VERIFICATION_LAYOUT", "horizontal")
            if layout == "wrapped":
                labels[3:5] = [f"Level-sync\n+ {suffix}", f"Anc-mask\n+ {suffix}"]
            fig, ax = plt.subplots(
                figsize=(1.8, 1.35 if layout == "horizontal" else 1.8)
            )
            y = np.arange(len(ORDER))
            for i, name in enumerate(ORDER):
                values = np.array(data[name][key])
                mean = values.mean()
                if layout == "vertical":
                    ax.bar(
                        i,
                        mean,
                        0.62,
                        color=COLORS[i],
                        edgecolor=EDGE,
                        linewidth=0.5,
                        zorder=3,
                        hatch="///" if i in (3, 4) else None,
                    )
                else:
                    ax.barh(
                        i,
                        mean,
                        0.62,
                        color=COLORS[i],
                        edgecolor=EDGE,
                        linewidth=0.5,
                        zorder=3,
                        hatch="///" if i in (3, 4) else None,
                    )
            if layout == "vertical":
                ax.set_xticks(y, labels, fontsize=7.2, rotation=55, ha="right")
                ax.set_ylim(0, xmax)
                ax.set_yticks(ticks)
                ax.set_ylabel(xlabel, fontsize=7.2, labelpad=2)
                ax.tick_params(axis="y", labelsize=7, length=2, width=0.6)
            else:
                ax.set_yticks(y, labels, fontsize=7.2)
                ax.set_ylim(5.5, -0.5)
                ax.set_xlim(0, xmax)
                ax.set_xticks(ticks)
                ax.tick_params(axis="x", labelsize=7, length=2, width=0.6)
                ax.tick_params(axis="y", length=0, pad=2)
                ax.set_xlabel(xlabel, fontsize=7.2, labelpad=2)
            ax.grid(
                axis="y" if layout == "vertical" else "x",
                color="#DDDDDD",
                linewidth=0.6,
                zorder=0,
            )
            ax.set_axisbelow(True)
            if layout == "horizontal":
                fig.subplots_adjust(left=0.29, right=0.985, bottom=0.255, top=0.98)
            else:
                fig.tight_layout(pad=0.35)
            filename = (
                "tree_verification_latency.pdf"
                if kind == "kernel"
                else "tree_verification_decode_throughput.pdf"
            )
            fig.savefig(OUT / filename)
            plt.close(fig)

    main()


def main(argv=None):
    a = parse(argv)
    rows = read_results(a.results, "alternatives", a.allow_missing)
    a.output.mkdir(parents=True, exist_ok=False)
    kernel = read_report(rows, "a100", "kernel-alternatives-9b")
    mapping = dict(
        tree="tree",
        levelsync="ls",
        prefill_replay="am",
        levelsync_compact="ls-compact",
        prefill_compact="am-compact",
        twig_compact="twig",
    )
    data = dict(
        methods={
            key: dict(
                kernel_us=[kernel["methods"][key]["kernel_us"]],
                decode_tok_s=[
                    metric(
                        rows,
                        "a100",
                        "alternatives-" + method,
                        "decode_tok_s",
                        a.allow_missing,
                    )
                ],
            )
            for key, method in mapping.items()
        }
    )
    write_json(a.output / "tree_verification_reference.json", data)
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
