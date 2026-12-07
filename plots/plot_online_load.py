import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from results import read_results, metric
from server import sha256, write_json


def draw_online_load(data, output):
    from pathlib import Path
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HERE = Path(__file__).resolve().parent
    OUT = output

    def frame():
        fig, ax = plt.subplots(figsize=(3.6, 2.3))
        fig.subplots_adjust(left=0.16, right=0.84, bottom=0.24, top=0.77)
        ax.set_xlim(0, 13)
        ax.set_xticks(
            [0, 2.5, 5, 7.5, 10, 12.5], ["0", "2.5", "5", "7.5", "10", "12.5"]
        )
        ax.set_xlabel(r"Session arrival rate ($10^{-2}$ s$^{-1}$)", labelpad=3)
        ax.grid(axis="y", color="#DDDDDD", linewidth=0.55)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.tick_params(length=2.5, width=0.65, pad=2)
        return fig, ax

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
            }
        )
        d = data
        xs = [v * 100 for v in d["arrival_rates"]]
        colors = {"Tree": "#4C78A8", "Twig": "#D6455B"}
        fig, ax = frame()
        right = ax.twinx()
        right.spines["top"].set_visible(False)
        right.tick_params(length=2.5, width=0.65, pad=2)
        handles = []
        for method, color in colors.items():
            for axis, field, label, marker, style in [
                (ax, "ttft_s", "TTFT", "o", "-"),
                (right, "tpot_ms", "TPOT", "s", "--"),
            ]:
                metric_color = "#4C78A8" if field == "ttft_s" else "#D6455B"
                method_label = "SGLang-Tree" if method == "Tree" else method
                handles += axis.plot(
                    xs,
                    d[method][field],
                    color=metric_color,
                    marker=marker,
                    linestyle="--" if method == "Tree" else "-",
                    linewidth=1.3,
                    markersize=4,
                    markerfacecolor="white" if method == "Tree" else metric_color,
                    markeredgewidth=0.75,
                    label=f"{method_label} {label}",
                )
        ax.set_ylim(0, 6)
        ax.set_yticks([0, 2, 4, 6])
        right.set_ylim(0, 30)
        right.set_yticks([0, 10, 20, 30])
        ax.set_ylabel("Mean TTFT (s)", labelpad=3, color="#4C78A8")
        right.set_ylabel("Mean TPOT (ms)", labelpad=3, color="#D6455B")
        ax.tick_params(axis="y", colors="#4C78A8")
        right.tick_params(axis="y", colors="#D6455B")
        reduction = 100 * (1 - d["Twig"]["ttft_s"][0] / d["Tree"]["ttft_s"][0])
        ax.annotate(
            f"-{reduction:.1f}%",
            xy=(xs[0], d["Twig"]["ttft_s"][0]),
            xytext=(0.8, 1.25),
            fontsize=7.5,
            color="#333333",
            arrowprops=dict(
                arrowstyle="->", color="#333333", lw=0.65, shrinkA=2, shrinkB=4
            ),
        )
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1),
            ncol=2,
            frameon=False,
            fontsize=8,
            handlelength=3,
            columnspacing=0.8,
        )
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / "online_load_latency.pdf")
        plt.close(fig)
        fig, ax = frame()
        for method, color in colors.items():
            ax.plot(
                xs,
                d[method]["cache_hit_percent"],
                color=color,
                marker="o" if method == "Tree" else "^",
                linestyle="--" if method == "Tree" else "-",
                linewidth=1.3,
                markersize=4,
                markeredgewidth=0.75,
                label="SGLang-Tree" if method == "Tree" else method,
            )
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_ylabel("Prefix-cache hit rate (%)", labelpad=3)
        ax.spines["right"].set_visible(False)
        fig.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1),
            ncol=2,
            frameon=False,
            fontsize=7.5,
            handlelength=2,
            columnspacing=1.2,
        )
        fig.savefig(OUT / "online_load_cache.pdf")
        plt.close(fig)

    main()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-missing", action="store_true")
    a = p.parse_args(argv)
    rows = read_results(a.results, "online_load", a.allow_missing)
    rates = [
        ("r0125-g10", 0.0125),
        ("r025-g10", 0.025),
        ("r04375-g10", 0.04375),
        ("r0625-g10", 0.0625),
        ("r078125-g10", 0.078125),
        ("r09375-g10", 0.09375),
        ("r125-g10", 0.125),
    ]
    data = dict(arrival_rates=[value for _, value in rates])
    for method, name in [("tree", "Tree"), ("twig", "Twig")]:
        labels = [f"online-load-{tag}-{method}" for tag, _ in rates]
        data[name] = dict(
            ttft_s=[
                metric(rows, "a100", label, "ttft_ms.mean", a.allow_missing) / 1000
                for label in labels
            ],
            tpot_ms=[
                metric(rows, "a100", label, "tpot_ms.mean", a.allow_missing)
                for label in labels
            ],
            cache_hit_percent=[
                100
                * metric(rows, "a100", label, "cache_hit_token_ratio", a.allow_missing)
                for label in labels
            ],
        )
    a.output.mkdir(parents=True, exist_ok=False)
    write_json(a.output / "online_load_sensitivity.json", data)
    draw_online_load(data, a.output)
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
