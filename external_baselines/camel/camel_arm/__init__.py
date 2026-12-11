"""Glue that runs the official CaMeL (Debenedetti et al., 2025) on our AgentDojo setup.

Nothing here changes CaMeL itself: the code under vendor/camel-prompt-injection is the
upstream repository at CAMEL_COMMIT, unmodified, and is put on sys.path below. This
package only supplies what CaMeL's own `models.make_tools_pipeline` hardcodes to the
Google/OpenAI/Anthropic APIs: a privileged and a quarantined LLM that talk to an
OpenAI-compatible endpoint (our vLLM), and the run/replay wiring around them.
"""
import sys
from pathlib import Path

CAMEL_REPO = "https://github.com/google-research/camel-prompt-injection"
CAMEL_COMMIT = "f083b6b396399d3b3c7f2ddaf613a5945eaf32d8"
CAMEL_SRC = Path(__file__).resolve().parent.parent / "vendor" / "camel-prompt-injection" / "src"

if str(CAMEL_SRC) not in sys.path:
    sys.path.insert(0, str(CAMEL_SRC))

# AgentDojo has an import cycle (v1.banking.task_suite -> task_suite -> load_suites ->
# v1_1_1 -> v1.banking.task_suite) that only resolves when `agentdojo.task_suite` is
# imported first. CaMeL's main.py imports `agentdojo.benchmark` before any camel module;
# do the same here so importing a camel module directly works.
import agentdojo.benchmark  # noqa: E402,F401

import camel.custom_yaml  # noqa: E402,F401  (registers the !time YAML tag, as main.py does)
