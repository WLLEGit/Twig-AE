
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from results import read_results, write_table, table_preview
from server import sha256, write_json


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--allow-missing-counters", action="store_true")
    return p.parse_args(argv)


def reduce_rows(records):
    indexed = {row["label"]: row for row in records}
    if len(indexed) != len(records):
        raise ValueError("Duplicate memory measurements")
    result = []
    for model in ["4b", "9b", "27b", "122b-a10b"]:
        baseline = None
        for method in ["ar", "tree", "adaserve", "twig"]:
            label = f"memory-{model}-{method}-bs4"
            row = indexed.get(label)
            if row is None:
                raise ValueError("Missing memory measurement: " + label)
            run = row["result"]
            config = run["configuration"]
            if (config["method"], config["batch"], config["nodes"]) != (method, 4, 32):
                raise ValueError("Unexpected memory configuration: " + label)
            out = dict(
                model=model,
                method=method,
                status=run["status"],
                source_sha256=row["manifest_sha256"],
            )
            if run["status"] == "failed":
                if row["failure_kind"] not in (
                    "cuda_oom",
                    "static_memory_budget_failure",
                ):
                    raise ValueError("Unexpected failure: " + label)
                if method == "ar":
                    raise ValueError("AR baseline failed: " + label)
                out["failure_kind"] = row["failure_kind"]
                result.append(out)
                continue
            if run["status"] != "profiled" or "memory-summary.json" not in row:
                raise ValueError("Incomplete memory measurement: " + label)
            summary = row["memory-summary.json"]
            ranks = summary["ranks"]
            expected = 4 if model == "122b-a10b" else 1
            if len(ranks) != expected or sorted(r["rank"] for r in ranks) != list(
                range(expected)
            ):
                raise ValueError("Incomplete tensor-parallel accounting: " + label)
            for rank in ranks:
                if (
                    rank["reserved_after_release"]
                    - rank["weight_storage_bytes"]
                    - rank["persistent_cache_bytes"]
                    != rank["nonweight_noncache_resident_bytes"]
                ):
                    raise ValueError("Memory accounting mismatch: " + label)
            residual = sum(r["nonweight_noncache_resident_bytes"] for r in ranks)
            if residual != summary["nonweight_noncache_resident_bytes"]:
                raise ValueError("Rank sum mismatch: " + label)
            if method == "ar":
                baseline = residual
            out.update(
                nonweight_noncache_gib=residual / 2**30,
                ar_subtracted_overhead_gib=(residual - baseline) / 2**30,
                snapshot_state_gib=sum(r["snapshot_state_bytes"] for r in ranks)
                / 2**30,
                measured_memory_sha256=row["memory_summary_sha256"],
            )
            result.append(out)
    return result


def main(argv=None):
    a = parse(argv)
    rows = read_results(a.results, "memory", a.allow_missing)
    a.output.mkdir(parents=True, exist_ok=False)
    records = []
    for (platform, label), row in rows.items():
        item = dict(row, label=label, manifest_sha256=row["sha256"])
        path = Path(row["path"]).parent / "memory-summary.json"
        if path.exists():
            item.update(
                {
                    "memory-summary.json": json.loads(path.read_text()),
                    "memory_summary_sha256": sha256(path),
                }
            )
        records.append(item)
    table = reduce_rows(records)
    write_table(a.output, "memory", table)
    indexed = {(r["model"], r["method"]): r for r in table}
    display = []
    for model in ["4b", "9b", "27b", "122b-a10b"]:
        values = []
        for method in ["tree", "adaserve", "twig"]:
            row = indexed[(model, method)]
            value = "OOM" if row["status"] == "failed" else f"{row['ar_subtracted_overhead_gib']:.2f}"
            values.append("<b>" + value + "</b>" if method == "twig" else value)
        display.append(["Qwen3.5-" + model.upper(), *values])
    table_preview(a.output / "memory.pdf", ["Model", "SGLang-\nTree", "AdaServe", "Twig"], display, font_size=8, padding=4, caption=('TABLE VI', 'Measured non-cache speculation overhead on A100 at batch size 4 with 128 proposal nodes (GiB). Lower is better.'))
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
