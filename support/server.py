
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_commit(repo):
    repo = Path(repo)
    if not (repo / "python/sglang/__init__.py").is_file():
        raise ValueError(
            "Select the patched checkout with --sglang"
        )
    if subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain"], text=True
    ).strip():
        raise RuntimeError("The serving checkout must be clean and committed")
    return subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()


def command(repo, model, options, cpu=None):
    source = str(Path(repo).resolve() / "python")
    bootstrap = (
        "import sys,runpy,pathlib;"
        f"sys.path.insert(0,{source!r});import sglang;"
        f"assert pathlib.Path(sglang.__file__).resolve().is_relative_to({source!r});"
        'runpy.run_module("sglang.launch_server",run_name="__main__",alter_sys=True)'
    )
    argv = [
        sys.executable,
        "-c",
        bootstrap,
        "--model-path",
        str(model),
        *map(str, options),
    ]
    return ["taskset", "-c", cpu, *argv] if cpu else argv



OFFICIAL_VERSION = "0.5.12.post1"


def select_runtime(point):
    config = point.get("configuration", {})
    if (
        point.get("measurement", "serving") not in ("serving", "long")
        or config.get("method") not in ("ar", "tree")
        or config.get("family") in ("models", "ablation")
    ):
        return point
    selected = os.environ.get(
        "SGLANG_BASELINE_PYTHON",
        str(Path(__file__).resolve().parents[1] / ".venv-baseline/bin/python"),
    )
    if not selected or not Path(selected).expanduser().is_absolute():
        raise ValueError("Set SGLANG_BASELINE_PYTHON to the official pip environment's absolute Python path")
    python = str(Path(selected).expanduser().absolute())
    argv = list(point["command"])
    index = argv.index(sys.executable)
    controls = dict(point["environment"])
    if controls.get("AE_PAIRED_DIAGNOSTIC") == "1":
        raise ValueError("Paired Twig diagnostics are not an official SGLang baseline")
    if argv[index + 1:index + 3] == ["-m", "diagnostics"]:
        wrapper = (
            "import sys,runpy;sys.path.insert(0,"
            + repr(str(Path(__file__).resolve().parent))
            + ");runpy.run_module('diagnostics',run_name='__main__',alter_sys=True)"
        )
        argv[index:index + 3] = [python, "-I", "-c", wrapper]
    elif argv[index + 1] == "-c":
        argv[index:index + 3] = [python, "-I", "-m", "sglang.launch_server"]
    else:
        raise ValueError("Unknown server entrypoint for official SGLang")
    controls = {
        key: value for key, value in controls.items()
        if not key.startswith(("LTS_", "TWIG_", "DYN_", "CQ1_", "LEVELSYNC_", "ABL_"))
        and key not in ("PYTHONPATH", "SGLANG_DFLASH_TREE")
    }
    controls.update(AE_SERVER_PROVIDER="pypi", AE_SERVER_PYTHON=python)
    current_bin = str(Path(sys.executable).parent)
    paths = controls.get("PATH", os.environ.get("PATH", "")).split(os.pathsep)
    controls["PATH"] = os.pathsep.join([str(Path(python).parent), *[p for p in paths if p != current_bin]])
    point["command"] = argv
    point["environment"] = controls
    config["runtime"] = dict(provider="pypi", version=OFFICIAL_VERSION, python=python)
    if "command" in config:
        config["command"] = argv
    if "env" in config:
        config["env"] = controls
    return point


def official_implementation(python, controls):
    check = r"""
import base64,hashlib,importlib.metadata as metadata,json,pathlib,sys
distribution=metadata.distribution('sglang')
if distribution.version != '0.5.12.post1':
    raise RuntimeError('Expected official sglang==0.5.12.post1')
url=json.loads(distribution.read_text('direct_url.json') or '{}')
if url.get('dir_info',{}).get('editable') or 'dir_info' in url:
    raise RuntimeError('Baseline must be installed from a wheel, not a source checkout')
import sglang
source=pathlib.Path(sglang.__file__).resolve()
prefix=pathlib.Path(sys.prefix).resolve()
if not source.is_relative_to(prefix):
    raise RuntimeError('SGLang was imported from outside the baseline environment')
if source.parent != pathlib.Path(distribution.locate_file('sglang')).resolve():
    raise RuntimeError('SGLang import does not match its installed distribution')
verified=0
for entry in distribution.files or []:
    if entry.parts[0] != 'sglang' or entry.suffix not in ('.py','.so'):
        continue
    if entry.hash is None or entry.hash.mode != 'sha256':
        raise RuntimeError('Missing package file checksum: '+str(entry))
    value=base64.urlsafe_b64encode(hashlib.sha256(distribution.locate_file(entry).read_bytes()).digest()).rstrip(b'=').decode()
    if value != entry.hash.value:
        raise RuntimeError('Modified baseline package file: '+str(entry))
    verified+=1
if verified == 0:
    raise RuntimeError('No baseline package source was verified')
dependencies={}
for name in ['torch','triton','transformers','sglang-kernel','flashinfer-python']:
    try:dependencies[name]=metadata.version(name)
    except metadata.PackageNotFoundError:dependencies[name]=None
print(json.dumps(dict(provider='pypi',package='sglang',version=distribution.version,
    python=sys.executable,prefix=str(prefix),source=str(source.parent),head=None,
    verified_package_files=verified,dependencies=dependencies)))
"""
    if not Path(python).is_file():
        raise RuntimeError("Official SGLang Python not found. Install the baseline environment described in README")
    result = subprocess.run([python, "-I", "-c", check], env=controls,
                            capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError("Official SGLang environment validation failed:\n" + result.stderr[-4000:])
    record = json.loads(result.stdout)
    if Path(record["prefix"]).resolve() == Path(sys.prefix).resolve():
        raise RuntimeError("Official SGLang and patched experiment runner must use separate environments")
    return record


def environment(repo, controls):
    inherited = {
        key: value
        for key, value in os.environ.items()
        if (key == "SGLANG_BASELINE_PYTHON" or not key.startswith(
            ("TWIG_", "LTS_", "SGLANG_", "DYN_", "CQ1_", "LEVELSYNC_", "ABL_", "AE_")
        ))
        and key
        not in (
            "PYTHONPATH",
            "CUDA_LAUNCH_BLOCKING",
            "PYTORCH_CUDA_ALLOC_CONF",
            "PYTORCH_ALLOC_CONF",
            "PYTORCH_NO_CUDA_MEMORY_CACHING",
        )
    }
    inherited.update(controls)
    if controls.get("AE_SERVER_PROVIDER") == "pypi":
        inherited = {
            key: value for key, value in inherited.items()
            if not key.startswith(("TWIG_", "LTS_", "DYN_", "CQ1_", "LEVELSYNC_", "ABL_", "CONDA_"))
            and key not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "SGLANG_DFLASH_TREE")
        }
    else:
        inherited["TWIG_SGLANG_REPO"] = str(Path(repo).resolve())
        inherited["PYTHONPATH"] = str(Path(repo) / "python")
        if (
            controls.get("AE_PROFILE_FORWARD") == "1"
            or controls.get("AE_PAIRED_DIAGNOSTIC") == "1"
        ):
            inherited["PYTHONPATH"] += os.pathsep + str(Path(__file__).resolve().parent)
    return inherited


def memory_scope(platform, dry_run):
    if platform == "gb10" and not dry_run and Path("/.dockerenv").exists():
        maximum = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        swap = Path("/sys/fs/cgroup/memory.swap.max").read_text().strip()
        if maximum == "max" or not 0 < int(maximum) <= 107 * 1024**3 or swap != "0":
            raise RuntimeError("Start the GB10 container with --memory=107g --memory-swap=107g")
        return
    if (
        platform == "gb10"
        and not dry_run
        and not os.environ.get("TWIG_AE_MEMORY_SCOPE")
    ):
        argv = [
            "systemd-run",
            "--user",
            "--scope",
            "--quiet",
            "-p",
            "MemoryMax=107G",
            "-p",
            "MemorySwapMax=0",
            sys.executable,
            *sys.argv,
        ]
        raise SystemExit(
            subprocess.call(argv, env={**os.environ, "TWIG_AE_MEMORY_SCOPE": "1"})
        )


def verify_inputs(workspace, experiment, platform):
    workspace = Path(workspace).resolve()
    manifest = workspace / "inputs-manifest.json"
    payload = manifest.read_bytes()
    data = json.loads(payload)
    if (
        data["platform"] != platform
        or data["status"] != "complete"
        or experiment not in data["experiments"]
    ):
        raise ValueError("Input bundle does not cover this platform/experiment")
    for row in data["files"]:
        path = (workspace / row["path"]).resolve(strict=True)
        if (
            not path.is_relative_to(workspace)
            or path.stat().st_size != row["bytes"]
            or sha256(path) != row["sha256"]
        ):
            raise ValueError("Input checksum mismatch: " + row["path"])
    digest = hashlib.sha256(payload).hexdigest()
    snapshots = workspace / "input-manifests"
    snapshots.mkdir(exist_ok=True)
    target = snapshots / (digest + ".json")
    if target.exists():
        if target.read_bytes() != payload:
            raise ValueError("Input manifest snapshot mismatch")
    else:
        import tempfile

        with tempfile.NamedTemporaryFile(dir=snapshots, delete=False) as stream:
            stream.write(payload)
            temporary = Path(stream.name)
        temporary.chmod(0o644)
        temporary.replace(target)
    return digest


def memory_failure(log):
    text = Path(log).read_text(errors="replace") if Path(log).exists() else ""
    if "CUDA out of memory" in text or "OutOfMemoryError" in text:
        return "cuda_oom"
    if "Not enough memory. Please try to increase --mem-fraction-static." in text:
        return "static_memory_budget_failure"
    return None


@contextmanager
def running_server(argv, controls, repo, gpus, out, timeout=900, provenance=None):
    import requests

    occupied = subprocess.check_output(
        ["nvidia-smi", "-i", gpus, "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    ).strip()
    if occupied:
        raise RuntimeError(
            "Requested GPUs are occupied; never share or terminate other jobs"
        )
    port = argv[argv.index("--port") + 1]
    base = "http://127.0.0.1:" + port
    server_environment = environment(repo, controls)
    implementation = (
        official_implementation(controls["AE_SERVER_PYTHON"], server_environment)
        if controls.get("AE_SERVER_PROVIDER") == "pypi"
        else dict(provider="patched", head=source_commit(repo),
                  source=str(Path(repo) / "python"), python=sys.executable)
    )
    implementation["experiment_commit"] = source_commit(repo)
    implementation["flags"] = controls
    if provenance is not None:
        provenance.clear()
        provenance.update(implementation)
    write_json(Path(out) / "runtime.json", dict(implementation=implementation, command=argv))
    proc = None
    old_handler = signal.getsignal(signal.SIGTERM)

    def interrupted(signum, frame):
        raise KeyboardInterrupt("Experiment terminated")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        with (Path(out) / "server.log").open("x") as log:
            proc = subprocess.Popen(
                argv,
                env=server_environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(
                        "Server exited during initialization: " + str(proc.returncode)
                    )
                ready = False
                try:
                    response = requests.get(base + "/get_server_info", timeout=2)
                    ready = response.ok
                except requests.RequestException:
                    pass
                if ready:
                    yield base, response.json()
                    break
                time.sleep(2)
            else:
                raise TimeoutError("Server initialization timeout")
    finally:
        if proc is not None:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            deadline = time.monotonic() + 30
            while subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    gpus,
                    "--query-compute-apps=pid",
                    "--format=csv,noheader",
                ],
                text=True,
            ).strip():
                if time.monotonic() > deadline:
                    raise RuntimeError("GPU contexts remain after our server exit")
                time.sleep(0.25)
        signal.signal(signal.SIGTERM, old_handler)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def public_rows(workspace, name):
    root = Path(workspace).resolve().parent / "datasets" / name
    source = root / "source.json"
    if not source.is_file():
        raise FileNotFoundError("Download public datasets first with experiments/download_data.py; missing " + str(source))
    manifest = json.loads(source.read_text())
    for entry in manifest["files"]:
        path = root / entry["path"]
        if sha256(path) != entry["sha256"]:
            raise ValueError("Public source checksum changed: " + str(path))
        if path.suffix == ".parquet":
            import pyarrow.parquet as parquet

            for batch in parquet.ParquetFile(path).iter_batches(batch_size=128):
                yield from batch.to_pylist()
        elif path.suffix == ".jsonl":
            with path.open() as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)
        elif path.suffix == ".json":
            yield from json.loads(path.read_text())
        else:
            raise ValueError("Unsupported public dataset file: " + str(path))


def record_public_inputs(workspace, experiment, platform, paths, selection):
    import fcntl
    import tempfile

    root = Path(workspace).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".inputs.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        target = root / "inputs-manifest.json"
        value = json.loads(target.read_text()) if target.exists() else dict(platform=platform, status="complete", experiments=[], files=[], preparation="public-datasets-v1", selections={})
        if value.get("preparation") != "public-datasets-v1" or value["platform"] != platform:
            raise ValueError("Use a fresh workspace for public-dataset reproduction")
        files = {row["path"]: row for row in value["files"]}
        for path in map(Path, paths):
            relative = str(path.resolve().relative_to(root))
            files[relative] = dict(path=relative, bytes=path.stat().st_size, sha256=sha256(path))
        value["files"] = [files[key] for key in sorted(files)]
        value["experiments"] = sorted(set(value["experiments"]) | {experiment})
        value["selections"][experiment] = selection
        with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as stream:
            json.dump(value, stream, indent=2)
            temporary = Path(stream.name)
        temporary.chmod(0o644)
        temporary.replace(target)
