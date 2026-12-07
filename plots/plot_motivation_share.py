
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from results import read_results
from server import sha256, write_json


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--allow-missing-counters", action="store_true")
    return p.parse_args(argv)


def draw(data_dir, output):
    import csv, os
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HERE = os.path.dirname(os.path.abspath(__file__))
    DATA = str(data_dir)
    OUTPUT = str(output)
    SYSTEM_NAME = os.environ.get("SYSTEM_NAME", "Twig")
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

    GDN_STOCK = [
        "fused_sigmoid_gating_delta_rule",
        "_causal_conv1d",
        "causal_conv1d",
        "fused_recurrent",
        "fused_gdn_gating",
    ]
    GDN_WY = GDN_STOCK + [
        "_wy_",
        "_gdn_",
        "_tree_conv",
        "_anc_mask",
        "_path_compact",
        "lts_",
    ]

    def gdn_share(path, pats):
        tot = gdn = 0.0
        with open(path, errors="ignore") as fh:
            for row in csv.reader(fh):
                if len(row) < 9 or not row[1].strip().replace(",", "").isdigit():
                    continue
                t = float(row[1].replace(",", ""))
                tot += t
                if any(p in row[-1] for p in pats):
                    gdn += t
        return gdn / tot * 100 if tot else float("nan")

    drs = [8, 16, 32, 64]
    stock = [
        gdn_share(os.path.join(DATA, f"kernsum_motivstock_dr{d}.csv"), GDN_STOCK)
        for d in drs
    ]
    ours = [
        gdn_share(os.path.join(DATA, f"kernsum_motivwy_dr{d}.csv"), GDN_WY) for d in drs
    ]

    fig, ax = plt.subplots(figsize=(W, 1.9))
    ax.plot(
        drs, stock, "o-", color=ORG, lw=1.6, ms=4.5, label="SGLang (Sequential Solve)"
    )
    ax.plot(
        drs,
        ours,
        "s--",
        color=BLU,
        lw=1.4,
        ms=4,
        label=f"{SYSTEM_NAME} (Parallel Solve)",
    )
    for x, y in zip(drs, stock):
        ax.annotate(
            f"{y:.0f}%",
            (x, y),
            textcoords="offset points",
            xytext=(0, 5),
            ha="center",
            fontsize=7,
            color=ORG,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(drs)
    ax.set_xticklabels(drs)
    ax.set_xlabel("tree tokens per request $T$")
    ax.set_ylabel("linear-layer share of\nforward GPU time (%)")
    ax.set_ylim(0, 50)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(os.path.join(OUTPUT, "fig3a.pdf"), bbox_inches="tight")
    print("wrote output/fig3a.pdf")


def main(argv=None):
    a = parse(argv)
    rows = read_results(a.results, "motivation_share", a.allow_missing)
    a.output.mkdir(parents=True, exist_ok=False)
    data = a.output / "data"
    data.mkdir()
    import shutil

    for nodes in [8, 16, 32, 64]:
        for method, tag in [("tree", "stock"), ("twig", "wy")]:
            root = Path(rows[("a100", f"motivation-n{nodes}-{method}")]["path"]).parent
            path = root / "ae.target.target_verify.kernsum.csv"
            attribution = json.loads((root / "attributed-profile.json").read_text())
            mode = attribution["modes"]["ae.target.target_verify"]
            with path.open() as stream:
                total = sum(int(r["Total Time (ns)"]) for r in csv.DictReader(stream))
            if (
                not attribution["graph_kernel_nodes"]
                or mode["forwards"] <= 0
                or total <= 0
                or total != mode["summed_kernel_ns"]
            ):
                raise ValueError("Invalid target-only profile attribution")
            shutil.copyfile(path, data / f"kernsum_motiv{tag}_dr{nodes}.csv")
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
