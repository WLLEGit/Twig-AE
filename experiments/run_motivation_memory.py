
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from server import sha256, write_json


def checkpoint_memory(config):
    c = config.get("text_config", config)
    layers = c.get("layer_types")
    if not layers or len(layers) != c["num_hidden_layers"]:
        raise ValueError("Explicit checkpoint layer types required")
    count = layers.count("linear_attention")
    (hk, hv) = (c["linear_num_key_heads"], c["linear_num_value_heads"])
    (dk, dv) = (c["linear_key_head_dim"], c["linear_value_head_dim"])
    return dict(
        linear_layers=count,
        key_heads=hk,
        value_heads=hv,
        key_dim=dk,
        value_dim=dv,
        snapshot_bytes_per_node=count * hv * dk * dv * 4,
        factor_bytes_per_node=count * (hk * dk + hv * (dv + 1)) * 4,
    )


def storage_rows(models_root):
    rows = []
    for model in ["4B", "9B", "27B", "122B-A10B"]:
        config = Path(models_root) / ("Qwen3.5-" + model) / "config.json"
        dims = checkpoint_memory(json.loads(config.read_text()))
        state = dims["snapshot_bytes_per_node"]
        factors = dims["factor_bytes_per_node"]
        rows.append(dict(
            model="Qwen3.5-" + model,
            linear_state_MiB=state / 2**20,
            tree_100_GiB=100 * state / 2**30,
            tree_200_GiB=200 * state / 2**30,
            twig_100_MiB=100 * factors / 2**20,
            twig_200_MiB=200 * factors / 2**20,
            config_sha256=sha256(config),
        ))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--platform", choices=["a100"], required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--gpus", help="Unused for this CPU-only experiment")
    p.add_argument("--models-root", type=Path)
    p.add_argument("--model-config", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--nominal-memory-gib", type=float, default=320)
    p.add_argument("--weight-gib", type=float, default=227)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    config = (
        a.model_config
        or (a.models_root or a.workspace / "models") / "Qwen3.5-122B-A10B/config.json"
    )
    if a.dry_run:
        print(
            json.dumps(
                dict(
                    model_config=str(config),
                    capacity_gib=a.nominal_memory_gib,
                    weight_gib=a.weight_gib,
                )
            )
        )
        return
    table = storage_rows(a.models_root or a.workspace / "models")
    dims = checkpoint_memory(json.loads(config.read_text()))
    a.output.mkdir(parents=True, exist_ok=False)
    write_json(
        a.output / "memory-geometry.json",
        dict(
            **dims,
            CAP=a.nominal_memory_gib,
            Wt=a.weight_gib,
            Tn=32,
            SNAP=dims["snapshot_bytes_per_node"] / 2**30,
            FACT=dims["factor_bytes_per_node"] / 2**30,
            config_sha256=sha256(config),
        ),
    )
    write_json(a.output / "storage-table.json", dict(rows=table))
    write_json(
        a.output / "experiment.json",
        dict(
            experiment="motivation_memory",
            platform="a100",
            status="completed",
            cases=[],
        ),
    )


if __name__ == "__main__":
    main()
