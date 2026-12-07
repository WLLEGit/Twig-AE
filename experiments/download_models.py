
import argparse
import hashlib
import json
from pathlib import Path
import time

MODELS = {
    "Qwen3.5-4B": "Qwen/Qwen3.5-4B",
    "Qwen3.5-9B": "Qwen/Qwen3.5-9B",
    "Qwen3.5-27B": "Qwen/Qwen3.5-27B",
    "Qwen3.5-122B-A10B": "Qwen/Qwen3.5-122B-A10B",
    "Kimi-Linear-48B-A3B-Instruct": "moonshotai/Kimi-Linear-48B-A3B-Instruct",
    "Kimi-Linear-48B-A3B-DFlash-240k": "Moonlight556/Kimi-Linear-48B-A3B-DFlash-240k",
    "Ling-3.0-flash": "inclusionAI/Ling-3.0-flash",
    "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
}


def download(repo, target):
    from huggingface_hub import snapshot_download as huggingface
    from modelscope import snapshot_download as modelscope

    providers = [
        ("modelscope", lambda: modelscope(repo, local_dir=str(target))),
        ("huggingface", lambda: huggingface(repo, local_dir=target)),
        ("hf-mirror", lambda: huggingface(repo, local_dir=target, endpoint="https://hf-mirror.com")),
    ]
    errors = []
    for provider, fetch in providers:
        try:
            fetch()
            if not (target / "config.json").is_file():
                raise ValueError("Downloaded checkpoint has no config.json")
            return provider
        except Exception as error:
            errors.append(dict(provider=provider, error=type(error).__name__))
    raise RuntimeError("Checkpoint download failed: " + repo + ": " + repr(errors))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("models"))
    parser.add_argument("--only", nargs="+", choices=sorted(MODELS))
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.only or MODELS:
        started = time.monotonic()
        target = args.output.resolve() / name
        print(json.dumps(dict(event="model_download_start", model=name)), flush=True)
        provider = download(MODELS[name], target)
        record = dict(model=name, repository=MODELS[name], provider=provider, config_sha256=hashlib.sha256((target / "config.json").read_bytes()).hexdigest(), elapsed_s=time.monotonic() - started)
        (target / "download-source.json").write_text(json.dumps(record, indent=2))
        print(json.dumps(dict(event="model_download_end", **record)), flush=True)


if __name__ == "__main__":
    main()
