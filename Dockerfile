FROM ghcr.io/astral-sh/uv:python3.13-trixie-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends openssh-client \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .
RUN UV_PROJECT_ENVIRONMENT=/usr/local uv sync --locked --no-cache --compile-bytecode --no-default-groups --no-editable

WORKDIR /
CMD ["clearml-slurm-autoscaler", "--help"]
