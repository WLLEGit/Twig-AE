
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


def draw(csv_path, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import os

    HERE = os.path.dirname(os.path.abspath(__file__))
    DATA = str(csv_path)
    OUT = str(output)
    DATASET, MODEL, BS = "mbpp", "9B", 8

    def load():
        rows = []
        with open(DATA, encoding="utf-8", errors="replace") as f:
            for ln in f:
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                plat, model, ds, dtn, bs, tok, mat, vr = ln.split(",")[:8]
                rows.append(
                    dict(
                        plat=plat,
                        model=model,
                        ds=ds,
                        bs=int(bs),
                        tok=float(tok),
                        vr=int(float(vr)),
                    )
                )
        return rows

    def series(rows, plat):
        s = [
            r
            for r in rows
            if r["plat"] == plat
            and r["ds"] == DATASET
            and r["model"] == MODEL
            and r["bs"] == BS
            and r["tok"] > 0
        ]
        s.sort(key=lambda r: r["vr"])
        return s

    def main():
        rows = load()
        plt.rcParams.update(
            {
                "font.family": "DejaVu Sans",
                "font.size": 8,
                "pdf.fonttype": 42,
                "axes.linewidth": 0.7,
                "axes.edgecolor": "#333333",
                "xtick.labelsize": 7.5,
                "ytick.labelsize": 7.5,
            }
        )
        fig, axL = plt.subplots(figsize=(3.6, 2.3))
        axR = axL.twinx()
        fig.subplots_adjust(left=0.16, right=0.84, bottom=0.21, top=0.77)
        cA, cG = "#4C78A8", "#D6455B"

        CAP = 384
        sA = [r for r in series(rows, "A100") if r["vr"] <= CAP]
        xA = [r["vr"] for r in sA]
        yA = [r["tok"] for r in sA]
        xpkA = sA[max(range(len(sA)), key=lambda i: sA[i]["tok"])]["vr"]
        (lA,) = axL.plot(
            xA, yA, marker="o", color=cA, lw=1.9, ms=5, label="A100", zorder=3
        )

        sG = [r for r in series(rows, "GB10") if r["vr"] <= CAP]
        xG = [r["vr"] for r in sG]
        yG = [r["tok"] for r in sG]
        xpkG = sG[max(range(len(sG)), key=lambda i: sG[i]["tok"])]["vr"]
        (lG,) = axR.plot(
            xG, yG, marker="s", color=cG, lw=1.9, ms=5, label="GB10", zorder=3
        )

        axL.axvline(xpkA, color=cA, ls="--", lw=1.1, alpha=0.7, zorder=1)
        axL.axvline(xpkG, color=cG, ls="--", lw=1.1, alpha=0.7, zorder=1)

        axL.set_xlabel("Batch-wide verification budget", labelpad=3)
        axL.set_ylabel("A100 (tok/s)", labelpad=3, color=cA)
        axR.set_ylabel("GB10 (tok/s)", labelpad=3, color=cG)
        for axis in (axL, axR):
            axis.tick_params(length=2.5, width=0.65, pad=2)
            axis.tick_params(axis="y", colors=cA if axis is axL else cG)
            axis.spines["top"].set_visible(False)

        xt = list(range(64, 385, 64))
        axL.set_xticks(xt)
        axL.set_xticklabels([str(t) for t in xt], fontsize=7.5)
        axL.set_xlim(40, 400)
        axL.minorticks_off()
        axR.minorticks_off()
        axL.grid(True, which="both", ls=":", alpha=0.35)
        fig.legend(
            handles=[lA, lG],
            fontsize=7.5,
            loc="upper center",
            bbox_to_anchor=(0.5, 1),
            ncol=2,
            frameon=False,
            columnspacing=1.2,
            handlelength=2,
        )
        fig.savefig(os.path.join(OUT, "dtn_sensitivity.pdf"))
        print(f"A100 peak @ {xpkA} tok, GB10 peak @ {xpkG} tok")
        print("saved dtn_sensitivity.pdf")

    main()


def main(argv=None):
    a = parse(argv)
    rows = read_results(a.results, "budget", a.allow_missing)
    a.output.mkdir(parents=True, exist_ok=False)
    csv_path = a.output / "dtn_sensitivity_raw.csv"
    with csv_path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        for platform in ["a100", "gb10"]:
            for nodes in [8, 10, 12, 14, 16, 20, 24, 32, 40, 48]:
                value = metric(
                    rows,
                    platform,
                    f"budget-9b-bs8-n{nodes}",
                    "decode_tok_s",
                    a.allow_missing,
                )
                writer.writerow(
                    [platform.upper(), "9B", "mbpp", nodes, 8, value, "", nodes * 8]
                )
    draw(csv_path, a.output)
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
