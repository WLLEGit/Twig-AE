
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from server import sha256, write_json


def inspect_checkpoint(folder):
    (tensors, headers) = ({}, {})
    for path in sorted(folder.glob("*.safetensors")):
        with path.open("rb") as stream:
            prefix = stream.read(8)
            (size,) = struct.unpack("<Q", prefix)
            if not 0 < size < 100000000:
                raise ValueError("Invalid safetensors header: " + str(path))
            header_bytes = stream.read(size)
        header = json.loads(header_bytes)
        headers[path.name] = hashlib.sha256(prefix + header_bytes).hexdigest()
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            if name in tensors:
                raise RuntimeError("Duplicate tensor: " + name)
            tensors[name] = dict(
                shape=tensor["shape"],
                dtype=tensor["dtype"],
                params=math.prod(tensor["shape"]),
                bytes=tensor["data_offsets"][1] - tensor["data_offsets"][0],
            )
    if not tensors:
        raise RuntimeError("No safetensors checkpoint at " + str(folder))

    def total(prefix):
        selected = [value for (key, value) in tensors.items() if key.startswith(prefix)]
        return dict(
            tensors=len(selected),
            parameters=sum((v["params"] for v in selected)),
            stored_bytes=sum((v["bytes"] for v in selected)),
        )

    config_path = folder / "config.json"
    raw_config = config_path.read_bytes()
    config = json.loads(raw_config)
    text = config.get("text_config", config)
    dims = {
        key: text[key]
        for key in [
            "num_hidden_layers",
            "hidden_size",
            "linear_num_key_heads",
            "linear_num_value_heads",
            "linear_key_head_dim",
            "linear_value_head_dim",
        ]
        if key in text
    }
    linear_layers = sum((t == "linear_attention" for t in text.get("layer_types", [])))
    return dict(
        model=folder.name,
        checkpoint=str(folder),
        config_sha256=hashlib.sha256(raw_config).hexdigest(),
        header_sha256=headers,
        dimensions=dims,
        linear_layers=linear_layers,
        all_weights=total(""),
        mtp_weights=total("mtp."),
        mtp_tensors={
            key: value for (key, value) in tensors.items() if key.startswith("mtp.")
        },
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--platform", choices=["a100", "gb10"], required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--gpus", help="Unused for this CPU-only experiment")
    p.add_argument("--models-root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    root = (a.models_root or a.workspace / "models").resolve()
    models = ["4B", "9B", "27B"]
    if a.platform == "a100":
        models.append("122B-A10B")
    if a.dry_run:
        print(
            json.dumps(
                dict(
                    models=[str(root / ("Qwen3.5-" + m)) for m in models],
                )
            )
        )
        return
    rows = [inspect_checkpoint(root / ("Qwen3.5-" + model)) for model in models]
    a.output.mkdir(parents=True, exist_ok=False)
    write_json(
        a.output / "checkpoint-inventory.json",
        dict(script_sha256=sha256(Path(__file__)), rows=rows),
    )


if __name__ == "__main__":
    main()
