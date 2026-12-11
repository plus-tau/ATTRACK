#!/usr/bin/env bash
# Build the CaMeL venv at external_baselines/camel/.venv.
#
# CaMeL pins pydantic-ai 0.2.12 (its quarantined LLM uses the pre-1.0 `result_type=` /
# `.data` API) together with openai 1.82 / anthropic 0.52 / google-genai 1.18, which
# conflict with the main venv (openai 3.x, anthropic 1.x, google-genai 2.x). So it gets
# its own venv, built from CaMeL's own uv.lock (requirements.lock.txt) with agentdojo
# bumped to 0.1.35 to match our other arms. The vendored CaMeL source is not installed:
# camel_arm/__init__.py puts vendor/camel-prompt-injection/src on sys.path, so what runs
# is exactly the pinned commit.
#
#   bash external_baselines/camel/setup_venv.sh            # python 3.12 (as the main venv)
#   CAMEL_PYTHON=3.10 bash external_baselines/camel/setup_venv.sh   # CaMeL's .python-version
#
# On the TAU cluster set UV_CACHE_DIR (and UV_PYTHON_INSTALL_DIR) to the sharifm space
# first: HOME has a 2 GB quota and this install is ~0.5 GB.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${CAMEL_PYTHON:-3.12}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-900}"

uv venv --allow-existing --python "$PY" "$HERE/.venv"
uv pip install --python "$HERE/.venv/bin/python" -r "$HERE/requirements.lock.txt"

# Smoke test: the pinned packages import, CaMeL imports from the vendored tree, and the
# AgentDojo version is the one our other arms use.
PYTHONPATH="$HERE" "$HERE/.venv/bin/python" - <<'EOF'
import agentdojo, importlib.metadata as md, pydantic_ai
import camel_arm  # noqa: F401  (puts the vendored CaMeL on sys.path)
from camel.pipeline_elements.privileged_llm import PrivilegedLLM  # noqa: F401
from camel.pipeline_elements.replay_privileged_llm import PrivilegedLLMReplayer  # noqa: F401
print("agentdojo", md.version("agentdojo"), "| pydantic-ai", md.version("pydantic-ai"),
      "| openai", md.version("openai"))
assert md.version("agentdojo") == "0.1.35", md.version("agentdojo")
print("CaMeL venv OK:", camel_arm.CAMEL_SRC)
EOF
