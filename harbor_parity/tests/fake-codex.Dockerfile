# The runner image (harbor_parity/Dockerfile) with tests/fake_codex in place of
# codex, for offline tests of run_codex.py; no API is called.
#
#   docker build -t lme-fake-codex:test -f harbor_parity/tests/fake-codex.Dockerfile harbor_parity/tests

FROM python:3.13-slim@sha256:bf44cdfcb76cd3b41e879bc058fc37ec5872002ccfde7fcb765e218cde0cd79c

# Same as the task image.
ENV TIKTOKEN_CACHE_DIR=/opt/tiktoken-cache
RUN pip install --no-cache-dir openai==3.42.1 tiktoken==0.14.0 \
    && python -c "import tiktoken; tiktoken.get_encoding('o200k_base')"

WORKDIR /workspace

# run_codex.py copies each question's history to /app/history.md.
RUN mkdir -p /app

COPY fake_codex /usr/local/bin/codex
