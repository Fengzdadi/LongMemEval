# Image for run_codex.py. It is the Harbor adapter's task image
# (task-template/environment/Dockerfile) without the per-question history file,
# plus codex installed with the commands Harbor's codex agent runs at the start
# of a trial (harbor 0.27.0, agents/installed/codex.py, Codex.install). Harbor
# runs each command as `bash -c` with the pipefail prefix below; RUN does the same.
#
#   docker build -t longmemeval-codex:0.166.0 --build-arg CODEX_VERSION=0.166.0 harbor_parity

FROM python:3.13-slim@sha256:bf44cdfcb76cd3b41e879bc058fc37ec5872002ccfde7fcb765e218cde0cd79c

# Same as the task image.
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache
RUN pip install --no-cache-dir openai==3.42.1 tiktoken==0.14.0 \
    && python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"

WORKDIR /workspace

# run_codex.py copies each question's history to /app/history.md.
RUN mkdir -p /app

SHELL ["/bin/bash", "-c"]

# ensure_system_dependencies(("curl", "bash", "nodejs", "npm", "ripgrep")):
# bash is already there, so the other four are installed.
RUN export DEBIAN_FRONTEND=noninteractive; \
    (set -o pipefail) 2>/dev/null && set -o pipefail; \
    apt-get update && apt-get install -y curl nodejs npm ripgrep

# Codex.install, as the agent user (root).
ARG CODEX_VERSION
RUN test -n "$CODEX_VERSION" || { echo "Pass --build-arg CODEX_VERSION=<version>" >&2; exit 1; }; \
    export NVM_NODEJS_ORG_MIRROR=https://nodejs.org/dist; \
    (set -o pipefail) 2>/dev/null && set -o pipefail; \
    set -euo pipefail; if ldd --version 2>&1 | grep -qi musl || [ -f /etc/alpine-release ]; then  npm install -g @openai/codex@${CODEX_VERSION}; else  curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.2/install.sh | bash &&  export NVM_DIR="$HOME/.nvm" &&  \. "$NVM_DIR/nvm.sh" || true &&  command -v nvm &>/dev/null || { echo 'Error: NVM failed to load' >&2; exit 1; } &&  nvm install 22 && nvm alias default 22 && npm -v &&  npm install -g @openai/codex@${CODEX_VERSION}; fi && codex --version

# Codex.install, as root: link node and codex into /usr/local/bin if they are
# on the PATH of a fresh shell.
RUN (set -o pipefail) 2>/dev/null && set -o pipefail; \
    for bin in node codex; do  BIN_PATH="$(which "$bin" 2>/dev/null || true)";  if [ -n "$BIN_PATH" ] && [ "$BIN_PATH" != "/usr/local/bin/$bin" ]; then    ln -sf "$BIN_PATH" "/usr/local/bin/$bin";  fi; done
