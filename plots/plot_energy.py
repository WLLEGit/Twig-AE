
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from results import read_results, write_table
from server import sha256, write_json


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-missing", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    measurements = read_results(a.results, "energy", a.allow_missing)
    rows = []
    for model in ["9b", "122b-a10b"]:
        baseline = None
        for method in ["tree", "twig"]:
            result = measurements[("a100", f"energy-{model}-{method}-bs1")]["result"]
            if result["status"] != "completed":
                raise ValueError("Energy measurement incomplete")
            summary = result["summary"]
            power = summary["power"]["mean_total_gpu_watts"]
            energy = power / summary["decode_tok_s"]
            if method == "tree":
                baseline = energy
            rows.append(
                dict(
                    model=model,
                    method=method,
                    watts=power,
                    decode_tok_s=summary["decode_tok_s"],
                    joules_per_token=energy,
                    energy_reduction_percent=100 * (1 - energy / baseline),
                )
            )
    a.output.mkdir(parents=True, exist_ok=False)
    write_table(a.output, "energy", rows)
    from results import table_preview

    indexed = {(r["model"], r["method"]): r for r in rows}
    display = []
    for model in ["9b", "122b-a10b"]:
        t, w = [indexed[(model, method)] for method in ["tree", "twig"]]
        display.append([
            "9B" if model == "9b" else "122B-A10B",
            f"{t['decode_tok_s']:.2f}", f"{t['watts']:,.0f}", f"{t['joules_per_token']:.3f}",
            f"{w['decode_tok_s']:.2f}", f"{w['watts']:,.0f}",
            f"<b>{w['joules_per_token']:.3f}</b>",
            f"<b>{w['energy_reduction_percent']:.1f}%</b>",
        ])
    table_preview(a.output / "energy.pdf",
                  ["Model", "tok/s", "W", "J/token", "tok/s", "W", "J/token", "Saving"],
                  display, groups=[("SGLang-Tree", 1, 3), ("Twig", 4, 7)], font_size=8, padding=2, table_width=252, caption=('TABLE VIII', 'GPU energy estimates at batch size one on A100.'))
    write_json(
        a.output / "plot-provenance.json",
        dict(
            inputs=[
                {k: v for k, v in row.items() if k != "result"}
                for row in measurements.values()
            ],
            script_sha256=sha256(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
