ARG BASE_IMAGE=lmsysorg/sglang:v0.5.12.post1-cu130@sha256:ceaf8b16e02d165143633ac228bbb994a05fe77d7e0526cf035ae4bbf4eacc36
FROM ${BASE_IMAGE}
USER root
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends python3.12-venv git build-essential pkg-config libssl-dev protobuf-compiler bubblewrap && rm -rf /var/lib/apt/lists/*
RUN rustc --version && cargo --version && command -v nsys && command -v ncu
WORKDIR /opt/twig-ae
COPY . .
RUN python3 -m venv --system-site-packages .venv && python3 -m venv --system-site-packages .venv-baseline
RUN .venv-baseline/bin/python -m pip install --no-deps --ignore-installed --only-binary=sglang sglang==0.5.12.post1
RUN test "$(git -C /sgl-workspace/sglang rev-parse HEAD)" = 5a15cde858ea09b77116212a39356f2fc51b8584 && git clone --no-hardlinks /sgl-workspace/sglang sglang && git -C sglang checkout --detach 5a15cde858ea09b77116212a39356f2fc51b8584 && .venv/bin/python apply_sglang_patch.py --sglang sglang
RUN .venv/bin/python -m pip install --no-deps -e ./sglang/python && .venv/bin/python -m pip install -r requirements-plot.txt
RUN .venv/bin/python -m pip install flashinfer-jit-cache==0.6.11.post1 --index-url https://flashinfer.ai/whl/cu130
RUN .venv/bin/python -m pip freeze > image-python-packages.txt && .venv-baseline/bin/python -m pip freeze > image-baseline-packages.txt
ENV PATH="/opt/twig-ae/.venv/bin:${PATH}"
ENV PYTHONNOUSERSITE=1
LABEL org.opencontainers.image.source="https://github.com/WLLEGit/Twig-AE"
CMD ["bash"]
