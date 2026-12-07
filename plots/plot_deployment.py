
import argparse
import json
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from results import write_table, table_preview
from server import sha256, write_json


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-missing", action="store_true")
    return p.parse_args(argv)


def export_deployment(roots, out, provenance=None):
    rows, seen = [], set()
    for root in roots:
        path = root / "checkpoint-inventory.json"
        if provenance is not None:
            provenance.append(
                dict(
                    path=str(path),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
        for row in json.loads(path.read_text())["rows"]:
            if row["model"] in seen:
                raise ValueError("Duplicate checkpoint inventory: " + row["model"])
            seen.add(row["model"])
            mtp = row["mtp_weights"]
            if mtp["parameters"] <= 0 or mtp["stored_bytes"] <= 0:
                raise ValueError("No stored MTP tensors at " + row["checkpoint"])
            large = "122B" in row["model"]
            rows.append(
                dict(
                    model=row["model"],
                    mtp_parameters=mtp["parameters"],
                    mtp_weight_GB=mtp["stored_bytes"] / 1e9,
                    A100_TP=4 if large else 1,
                    GB10_TP="not evaluated" if large else 1,
                    config_sha256=row["config_sha256"],
                )
            )
    write_table(out, "deployment", rows)
    display = []
    for r in rows:
        value = r["mtp_parameters"]
        parameters = f"{value / 1e9:.3g}B" if value >= 1e9 else f"{value / 1e6:.3g}M"
        display.append([r["model"], f"{parameters} / {r['mtp_weight_GB']:.3g}",
                        "TP" + str(r["A100_TP"]),
                        "--" if r["GB10_TP"] == "not evaluated" else "TP" + str(r["GB10_TP"])])
    table_preview(out / "deployment.pdf",
                  ["Model", "MTP\nparams / GB", "A100\n4×80 GB", "GB10\n128 GB"], display, font_size=8, padding=3, table_width=252, caption=('TABLE IV', 'Model deployment with MTP parameters and weight memory.'))


def main(argv=None):
    a = parse(argv)
    a.output.mkdir(parents=True, exist_ok=False)
    provenance = []
    export_deployment(a.results, a.output, provenance)
    write_json(
        a.output / "plot-provenance.json",
        dict(inputs=provenance, script_sha256=sha256(Path(__file__))),
    )


if __name__ == "__main__":
    main()
