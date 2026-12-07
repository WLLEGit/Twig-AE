
import argparse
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
    p.add_argument("--allow-missing-counters", action="store_true")
    return p.parse_args(argv)


def draw(values, output):
    import os
    import numpy as np
    import matplotlib.pyplot as plt

    HERE = os.path.dirname(os.path.abspath(__file__))
    OUT = str(output)

    A100_ROWMEAN = "tpot_request_mean_ms"
    A100_KEYS = {"q48": "T-q48", "q32": "T", "wylim": "WY-lim", "wyfull": "WY"}
    a100_rows = {}
    TPOT = values

    STEPS = ["q48", "q32", "wylim", "wyfull"]

    SEG_LABELS = [
        "SGLang-Tree",
        "+ Hardware-aware budget",
        "+ Parallel tree solver",
        "+ Factorized state lifecycle",
    ]
    SEG_COLORS = ["#B7BDC6", "#8FBFE0", "#4C78A8", "#D6455B"]
    EDGE = "#33373D"
    PLATFORMS = ["GB10", "A100"]

    def norm_segments(tpot):
        tp = [1000.0 / tpot[s] for s in STEPS]
        base = tp[0]
        cum = [v / base for v in tp]
        segs = [cum[0], cum[1] - cum[0], cum[2] - cum[1], cum[3] - cum[2]]
        return segs, cum[-1]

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
    fig, ax = plt.subplots(figsize=(4.0, 1.75))
    y = np.arange(len(PLATFORMS))
    bh = 0.6
    for pi, plat in enumerate(PLATFORMS):
        segs, total = norm_segments(TPOT[plat])
        left = 0.0
        for si in range(4):
            ax.barh(
                y[pi],
                segs[si],
                bh,
                left=left,
                color=SEG_COLORS[si],
                edgecolor=EDGE,
                linewidth=0.5,
                zorder=3,
                label=SEG_LABELS[si] if pi == 0 else None,
            )
            left += segs[si]

    ax.set_yticks(y)
    ax.set_yticklabels(PLATFORMS)
    ax.invert_yaxis()
    ax.set_xlabel("Decode throughput (norm. to SGLang-Tree)", fontsize=9)
    ax.set_xlim(0, 2.35)
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(
        fontsize=7.5,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        columnspacing=1.0,
        handlelength=1.0,
        handletextpad=0.4,
        labelspacing=0.3,
        labelcolor="#000000",
    )
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ablation.pdf"), bbox_inches="tight")
    print("wrote output/ablation.pdf")
    for plat in PLATFORMS:
        segs, total = norm_segments(TPOT[plat])
        print(
            f"{plat}: base={segs[0]:.2f} +C3={segs[1]:.3f} +C1={segs[2]:.3f} +C2={segs[3]:.3f} total={total:.2f}x"
        )


def main(argv=None):
    a = parse(argv)
    rows = read_results(a.results, "ablation", a.allow_missing)
    a.output.mkdir(parents=True, exist_ok=False)
    values = {
        p.upper(): {
            key: metric(rows, p, "ablation-" + stage, "tpot_ms.mean", a.allow_missing)
            for stage, key in [
                ("initial", "q48"),
                ("budget", "q32"),
                ("solver", "wylim"),
                ("full", "wyfull"),
            ]
        }
        for p in ["a100", "gb10"]
    }
    write_json(a.output / "ablation.json", values)
    draw(values, a.output)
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
