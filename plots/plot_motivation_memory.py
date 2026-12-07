
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from server import sha256, write_json
from results import write_table, table_preview


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-missing", action="store_true")
    return p.parse_args(argv)


def draw(data, output):
    import os
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HERE = os.path.dirname(os.path.abspath(__file__))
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

    CAP = data["CAP"]
    Wt = data["Wt"]
    Tn = data["Tn"]
    SNAP = data["SNAP"]
    FACT = data["FACT"]
    rows = [
        ("SGLang\n$B{=}8$", 8 * Tn * SNAP, ORG, "//", "snapshots"),
        ("SGLang\n$B{=}16$", 16 * Tn * SNAP, ORG, "//", "snapshots"),
        (f"{SYSTEM_NAME}\n$B{{=}}8$", 8 * Tn * FACT, BLU, None, "factors"),
        (f"{SYSTEM_NAME}\n$B{{=}}16$", 16 * Tn * FACT, BLU, None, "factors"),
    ]

    fig, (axL, axR) = plt.subplots(
        1,
        2,
        figsize=(W, 1.6),
        sharey=True,
        gridspec_kw={"width_ratios": [1, 18], "wspace": 0.0},
    )
    labels_done = set()
    for i, (name, trans, c, h, lab) in enumerate(rows):
        kv = max(CAP - Wt - trans, 0)
        segs = [(Wt, "#BBBBBB", None, "weights"), (trans, c, h, lab)]
        if kv > 0:
            segs.append((kv, GRN, None, "KV + state"))
        for ax in (axL, axR):
            x0 = 0
            for w_, cc, hh, ll in segs:
                lg = ll if (ax is axR and ll not in labels_done) else None
                ax.barh(
                    i,
                    w_,
                    left=x0,
                    color=cc,
                    hatch=hh,
                    edgecolor="white",
                    lw=0.4,
                    height=0.66,
                    label=lg,
                )
                if ax is axR:
                    labels_done.add(ll)
                x0 += w_
        if Wt + trans > CAP:
            axR.annotate(
                "does not fit",
                (Wt + trans / 2, i),
                va="center",
                ha="center",
                fontsize=7.5,
                color="white",
                fontweight="bold",
            )
    axR.axvline(CAP, color="black", lw=1.1, ls="-")
    axL.set_xlim(0, 14)
    axL.set_xticks([0])
    axR.set_xlim(160, 326)
    axR.set_xticks([200, 240, 280, 320])
    axL.invert_yaxis()
    axL.set_yticks(range(len(rows)))
    axL.set_yticklabels([r[0] for r in rows])
    axL.spines["right"].set_visible(False)
    axR.spines["left"].set_visible(False)
    axR.tick_params(left=False)

    dm = 0.6
    mk = dict(
        marker=[(-1, -dm), (1, dm)],
        markersize=6,
        linestyle="none",
        color="k",
        mec="k",
        mew=1,
        clip_on=False,
    )
    axL.plot([1, 1], [0, 1], transform=axL.transAxes, **mk)
    axR.plot([0, 0], [0, 1], transform=axR.transAxes, **mk)
    axR.legend(
        frameon=False,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        fontsize=6.6,
        handlelength=0.95,
        columnspacing=0.8,
        handletextpad=0.35,
    )
    fig.supxlabel("HBM (GiB)", fontsize=8, y=-0.13)
    fig.savefig(os.path.join(OUTPUT, "fig3b.pdf"), bbox_inches="tight")
    print("wrote output/fig3b.pdf")


def main(argv=None):
    a = parse(argv)
    if len(a.results) != 1:
        raise ValueError("One analytic geometry input is required")
    path = a.results[0] / "memory-geometry.json"
    data = json.loads(path.read_text())
    for key in ["CAP", "Wt", "Tn", "SNAP", "FACT"]:
        if not isinstance(data[key], (int, float)) or data[key] <= 0:
            raise ValueError("Invalid memory geometry: " + key)
    a.output.mkdir(parents=True, exist_ok=False)
    draw(data, a.output)
    table = a.results[0] / "storage-table.json"
    storage = json.loads(table.read_text())["rows"]
    write_table(a.output, "transient-state-memory", storage)
    table_preview(a.output / "transient-state-memory.pdf",
                  ["Model", "state", "<i>T</i>=100", "<i>T</i>=200", "<i>T</i>=100", "<i>T</i>=200"],
                  [[r["model"], f"{r['linear_state_MiB']:.0f} MB",
                    f"{r['tree_100_GiB']:.1f} GB", f"{r['tree_200_GiB']:.1f} GB",
                    f"{r['twig_100_MiB']:.0f} MB", f"{r['twig_200_MiB']:.0f} MB"] for r in storage],
                  groups=[("Linear", 1, 1), ("SGLang", 2, 3), ("Twig", 4, 5)], font_size=9, padding=1.5, caption=('TABLE I', 'Transient state memory per request.'))
    write_json(
        a.output / "plot-provenance.json",
        dict(
            inputs=[dict(path=str(item), sha256=sha256(item)) for item in [path, table]],
            script_sha256=sha256(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
