
import argparse
import hashlib
import json
from pathlib import Path
import os
import time

DATASETS = {
    "mbpp": ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c", ["full/test-00000-of-00001.parquet"]),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", ["main/test-00000-of-00001.parquet"]),
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", ["test.jsonl"]),
    "cnn_dailymail": ("abisee/cnn_dailymail", "96df5e686bee6baa90b8bee7c28b81fa3fa6223d", ["3.0.0/test-00000-of-00001.parquet"]),
    "sharegpt": ("anon8231489123/ShareGPT_Vicuna_unfiltered", "192ab2185289094fc556ec8ce5ce1e8e587154ca", ["ShareGPT_V3_unfiltered_cleaned_split.json"]),
    "online": ("nvidia/Open-SWE-Traces", "3d96c933ef73cd25c2ec6a08d9383057523a1f62", ["data/openhands_trajectories/train-00000-of-00043.parquet"]),
}


def checksum(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main(argv=None):
    import requests

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("workspace/datasets"))
    parser.add_argument("--only", nargs="+", choices=sorted(DATASETS))
    args = parser.parse_args(argv)
    endpoints = list(dict.fromkeys([os.environ.get("HF_ENDPOINT", "https://huggingface.co"), "https://hf-mirror.com"]))
    for name in args.only or DATASETS:
        start = time.monotonic()
        repo, revision, filenames = DATASETS[name]
        directory = args.output.resolve() / name
        directory.mkdir(parents=True, exist_ok=True)
        manifest = directory / "source.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            if previous["revision"] != revision:
                raise ValueError("Different dataset revision already exists: " + str(directory))
            if all((directory / row["path"]).is_file() and checksum(directory / row["path"]) == row["sha256"] for row in previous["files"]):
                print(json.dumps(dict(event="dataset_cached", dataset=name)), flush=True)
                continue
        records = []
        for filename in filenames:
            target = directory / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".partial")
            errors = []
            for endpoint in endpoints:
                url = endpoint + "/datasets/" + repo + "/resolve/" + revision + "/" + filename
                try:
                    with requests.get(url, stream=True, timeout=(10, 180)) as response:
                        response.raise_for_status()
                        with partial.open("wb") as output:
                            for chunk in response.iter_content(1024 * 1024):
                                output.write(chunk)
                    partial.replace(target)
                    break
                except requests.RequestException as error:
                    errors.append(type(error).__name__ + ": " + str(error))
            else:
                raise RuntimeError("Could not download " + repo + "/" + filename + ": " + repr(errors))
            records.append(dict(path=filename, bytes=target.stat().st_size, sha256=checksum(target)))
        manifest.write_text(json.dumps(dict(repo=repo, revision=revision, files=records), indent=2))
        print(json.dumps(dict(event="dataset_downloaded", dataset=name, elapsed_s=time.monotonic() - start, files=records)), flush=True)


if __name__ == "__main__":
    main()
