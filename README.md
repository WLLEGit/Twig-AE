# Twig artifact evaluation

## Requirements

- Linux, Docker and NVIDIA Container Toolkit.
- Platforms: at least 4 × NVIDIA A100/A800 SXM 80 GB GPUs (`PLATFORM=a100`), or one NVIDIA GB10 128 GB device (`PLATFORM=gb10`). A800 is recommended.

## 1. Configure

Recommended free disk space for models, data and results: **1 TiB for A100/A800**, or **150 GiB for GB10**. Allow another **50 GiB** in Docker's storage directory. `AE_ROOT` sets the project directory; `MODELS_ROOT` can point to an existing model directory to avoid downloading checkpoints again.

Choose `NAME` from the table. Use `PLATFORM=a100` for both A100 and A800. For GB10, set `PLATFORM=gb10` and `GPUS=0`.

```bash
export AE_ROOT="$PWD/Twig-AE"
export MODELS_ROOT="$AE_ROOT/models"
export PLATFORM=a100
export GPUS=0,1,2,3
export NAME=offline
```

## 2. Clone

```bash
git clone https://github.com/WLLEGit/Twig-AE.git "$AE_ROOT"
cd "$AE_ROOT"
```

## 3. Enter a fresh container

Lock and verify clocks on the host:

```bash
if [ "$PLATFORM" = gb10 ]; then
  sudo nvidia-smi -i "$GPUS" -lgc 2418,2418
else
  sudo nvidia-smi -i "$GPUS" -lgc 1410,1410
  sudo nvidia-smi -i "$GPUS" -lmc 1593,1593
fi
nvidia-smi -i "$GPUS" --query-gpu=name,clocks.current.sm,clocks.current.memory --format=csv
```

Start the container on the host:

```bash
cd "$AE_ROOT"
mkdir -p "$MODELS_ROOT" data results
sudo docker pull ghcr.io/wllegit/twig-ae:latest
MEMORY_ARGS=()
if [ "$PLATFORM" = gb10 ]; then
  MEMORY_ARGS=(--memory 107g --memory-swap 107g)
fi
sudo docker run --rm -it --gpus all --ipc=host \
  --cap-add SYS_ADMIN \
  --security-opt seccomp=unconfined --security-opt apparmor=unconfined \
  "${MEMORY_ARGS[@]}" \
  --env PLATFORM="$PLATFORM" --env GPUS="$GPUS" --env NAME="$NAME" \
  --mount type=bind,src="$MODELS_ROOT",dst=/models \
  --mount type=bind,src="$PWD/data",dst=/opt/twig-ae/workspace/datasets \
  --mount type=bind,src="$PWD/results",dst=/results \
  --entrypoint /bin/bash ghcr.io/wllegit/twig-ae:latest
```

Run the remaining commands inside this container. `exit` deletes the container; models, datasets and results remain on the host.

## 4. Download models and data

Skip the model download if `MODELS_ROOT` already contains the required checkpoints, each in its named subdirectory (for example, `Qwen3.5-9B/`).

```bash
if [ "$PLATFORM" = gb10 ]; then
  python experiments/download_models.py --output /models \
    --only Qwen3.5-4B Qwen3.5-9B Qwen3.5-27B
else
  python experiments/download_models.py --output /models
fi
python experiments/download_data.py --output workspace/datasets
```

## 5. Run

```bash
set -o pipefail
RUN_DIR="$(mktemp -d "/results/${NAME}-${PLATFORM}-XXXXXX")"
printf '%s\n' "${RUN_DIR##*/}" > "/results/${NAME}-${PLATFORM}.txt"
python -u "experiments/run_${NAME}.py" \
  --platform "$PLATFORM" --workspace "workspace/$PLATFORM" --models-root /models \
  --gpus "$GPUS" --output "$RUN_DIR/raw" \
  2>&1 | tee "$RUN_DIR/run.log"
```

## 6. Plot

For single-platform figures:

```bash
RUN_DIR="/results/$(cat "/results/${NAME}-${PLATFORM}.txt")"
python "plots/plot_${NAME}.py" --results "$RUN_DIR/raw" \
  --output "$RUN_DIR/figures"
```

`online`, `workloads`, `budget`, `ablation`, and `motivation_gemm` require both platforms. Place both run directories and `${NAME}-a100.txt` / `${NAME}-gb10.txt` records in the host's `results/` directory, then run inside the container:

```bash
A100_RUN="$(cat "/results/${NAME}-a100.txt")"
GB10_RUN="$(cat "/results/${NAME}-gb10.txt")"
PLOT_DIR="$(mktemp -d "/results/${NAME}-combined-XXXXXX")"
python "plots/plot_${NAME}.py" \
  --results "/results/$A100_RUN/raw" \
  --results "/results/$GB10_RUN/raw" \
  --output "$PLOT_DIR/figures"
```

## Experiments

Approximate serial runtimes are in minutes, including preparation and excluding downloads. `—` indicates not applicable.

| Paper figure/table | NAME | A100/A800 (min) | GB10 (min) |
|---|---|---|---|
| Fig. 1(a) | `motivation_share` | 13 | — |
| Fig. 1(b); Table I | `motivation_memory` | 1 | — |
| Fig. 1(c) | `motivation_gemm` | 1 | 1 |
| Figs. 8, 9; Table III | `offline` | 212 | 599 |
| Fig. 10; Table V | `workloads` | 80 | 344 |
| Fig. 11 | `online` | 35 | 98 |
| Fig. 12 | `models` | 18 | — |
| Fig. 13 | `online_load` | 150 | — |
| Fig. 14 | `alternatives` | 10 | — |
| Fig. 15(a) | `tree_shape` | 23 | — |
| Fig. 15(b) | `budget` | 15 | 56 |
| Fig. 16 | `ablation` | 36 | 92 |
| Table IV | `deployment` | 1 | 1 |
| Table VI | `memory` | 24 | — |
| Table VII | `kernel` | 4 | 4 |
| Table VIII | `energy` | 19 | — |
| Table IX | `accuracy` | 31 | — |
