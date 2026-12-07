
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from results import read_results, metric, read_report, write_table, table_preview, scientific
from server import sha256, write_json


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--allow-missing-counters", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    rows = read_results(a.results, "accuracy", a.allow_missing)
    a.output.mkdir(parents=True, exist_ok=False)
    numeric = read_report(rows, "a100", "kernel-numeric-9b")
    generation = read_report(rows, "a100", "long-generation-9b", "long-generation.json")
    table = []
    for method in ["Tree", "Twig"]:
        table.append(
            dict(
                method=method,
                state_nrmse=max(r[method]["state"]["nrmse"] for r in numeric["rows"]),
                output_nrmse=max(r[method]["output"]["nrmse"] for r in numeric["rows"]),
                logit_nrmse=generation["variants"][
                    "serial" if method == "Tree" else "twig"
                ]["maximum_logit_nrmse"],
                mbpp_pass_at_1_percent=100
                * metric(rows, "a100", "quality-9b-mbpp-" + method.lower(), "accuracy"),
                gsm8k_accuracy_percent=100
                * metric(
                    rows, "a100", "quality-9b-gsm8k-" + method.lower(), "accuracy"
                ),
            )
        )
    write_json(
        a.output / "accuracy-coverage.json",
        read_report(rows, "a100", "kernel-coverage-9b"),
    )
    write_json(a.output / "long-generation.json", generation)
    write_table(a.output, "accuracy", table)
    metrics = [
        ("state_nrmse", "State NRMSE"),
        ("output_nrmse", "Output NRMSE"),
        ("logit_nrmse", "Logit NRMSE"),
        ("mbpp_pass_at_1_percent", "MBPP pass@1"),
        ("gsm8k_accuracy_percent", "GSM8K accuracy"),
    ]
    table_preview(
        a.output / "accuracy.pdf",
        ["Metric", "SGLang-Tree", "Twig"],
        [[name] + [scientific(r[key]) if key.endswith("nrmse") else f"{r[key]:.1f}%"
                   for r in table] for key, name in metrics],
     font_size=9, padding=6, table_width=252, caption=('TABLE IX', 'Numerical accuracy and task quality on Qwen3.5-9B.'))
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
