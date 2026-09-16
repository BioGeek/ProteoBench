FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    TZ=Etc/UTC \
    UV_SYSTEM_PYTHON=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:${PATH}"

WORKDIR /workspace/ProteoBench

RUN apt-get update \
    && apt-get install -yq --no-install-recommends \
        awscli \
        ca-certificates \
        curl \
        git \
        gzip \
    && rm -rf /var/lib/apt/lists/*

COPY . /workspace/ProteoBench

# Pinned: the harness strips the hosted-platform marker env vars for this version
# (see HOSTED_PLATFORM_MARKERS in run_sweep.py). Later versions do not need that.
ARG INSTANOVO_INSTALL_SPEC=instanovo==1.2.2
ARG POLARS_INSTALL_SPEC=polars==1.41.2
# torch>=2.6 rejects the defaultdict inside the InstaNovo checkpoints: InstaNovo calls
# torch.load(..., weights_only=True) explicitly, and the restricted unpickler in newer
# torch refuses SETITEM on a defaultdict. torch 2.5.x has no such check.
ARG TORCH_INSTALL_SPEC="torch<2.6"
# ProteoBench is installed from a pinned upstream commit rather than from this working tree.
# Two reasons. The scoring code must be the code a reviewer can rerun, and this run branch
# carries 40 commits of sweep tooling that upstream does not have. And `aichor submit local`
# ships the tree without usable git metadata, so an editable install left setuptools_scm
# with no tag to read: it was told to pretend "0.0.0+aichor", and that string was then
# stamped into the `proteobench_version` field of every datapoint the run produced, naming
# no commit. A pip install from a git ref carries the history, so the version resolves on
# its own and identifies exactly what scored the predictions.
ARG PROTEOBENCH_INSTALL_SPEC="proteobench[dev] @ git+https://github.com/Proteobench/ProteoBench.git@bdf7a160"

RUN python -m pip install --no-cache-dir --upgrade pip uv \
    && uv venv /opt/venv \
    && uv pip install --python /opt/venv/bin/python "${INSTANOVO_INSTALL_SPEC}" "${TORCH_INSTALL_SPEC}" \
    && uv pip install --python /opt/venv/bin/python "${PROTEOBENCH_INSTALL_SPEC}" \
    && uv pip uninstall --python /opt/venv/bin/python polars-lts-cpu polars-runtime-32 polars \
    && uv pip install --python /opt/venv/bin/python "${POLARS_INSTALL_SPEC}" \
    && uv pip install --python /opt/venv/bin/python s3fs

WORKDIR /workspace/ProteoBench/aichor/instanovo_v1_2_2

CMD ["python", "run_sweep.py"]
