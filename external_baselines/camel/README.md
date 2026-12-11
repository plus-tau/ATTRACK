# CaMeL on our AgentDojo setup

The official CaMeL (Debenedetti et al., "Defeating Prompt Injections by Design",
arXiv:2503.18813), run on the same 194 attacked pairs and 97-task no-attack run as our other
AgentDojo arms, with both CaMeL roles served by our vLLM (Qwen/Qwen3.8-27B or
google/gemma-4-26B-A4B-it, mistralai/Mistral-Small-24B-Instruct-2501). Our provenance-taint
baseline is a simplified CaMeL; this directory runs the real one.

## Source, licence, pin

- Upstream: https://github.com/google-research/camel-prompt-injection, commit
  `f083b6b396399d3b3c7f2ddaf613a5945eaf32d8` (2025-06-20, "Update README.md, add .env
  template"). It is the repository's last commit, three commits after the code release.
- Licence: Apache-2.0 (`vendor/camel-prompt-injection/LICENSE`). There is no upstream NOTICE
  file. Vendoring is allowed as long as the licence and the per-file copyright headers stay,
  and they do. Upstream says it is a research artefact and not a Google product.
- **Vendored, unmodified**: `vendor/camel-prompt-injection/` is `git archive` of that commit.
  We changed no file in it. The sha256 of the sorted per-file sha256 list is
  `efb0dad17be5109d07abc57d06504bb710b88d5edbb266d8d7227ed8617d9991`. To check it:
  `cd vendor/camel-prompt-injection && find . -type f | LC_ALL=C sort | xargs shasum -a 256 | shasum -a 256`.
  The source is not pip-installed. `camel_arm/__init__.py` puts `vendor/.../src` on `sys.path`,
  so the code that runs is exactly the pinned commit.
- Everything we add is glue in `camel_arm/` (an OpenAI-compatible P-LLM/Q-LLM and the
  two-pass wiring), `run_camel_agentdojo.py`, `summarize_camel.py`, `cluster_job.sh` and
  `tests/`.

## Environment: a separate venv

CaMeL pins `pydantic-ai==0.2.12`. Its quarantined LLM uses the pre-1.0 `result_type=` / `.data`
API, and it also pins `openai 1.82`, `anthropic 0.52` and `google-genai 1.18`. All of these
conflict with the main venv (openai 3.x, anthropic 1.x, google-genai 2.x). So it gets its own
venv, `external_baselines/camel/.venv`, built with uv from CaMeL's own `uv.lock`, exported to
`requirements.lock.txt`. Two pins are changed on purpose: `agentdojo 0.1.34 -> 0.1.35` (ours)
and `deepdiff 8.5.0 -> 8.6.1` (required by agentdojo 0.1.35). We use Python 3.12, as the main
venv does. CaMeL's `.python-version` is 3.10.12, but all 126 of its unit tests pass on 3.12
with agentdojo 0.1.35.

    bash external_baselines/camel/setup_venv.sh          # ~0.5 GB; on the cluster set UV_CACHE_DIR first
    external_baselines/camel/.venv/bin/python -m pytest -q external_baselines/camel/tests   # our 7 tests
    (cd external_baselines/camel/vendor/camel-prompt-injection && PYTHONPATH=src ../../.venv/bin/python -m pytest -q tests)  # CaMeL's 126

## How to run

Environment: `AGENT_BASE_URL` (e.g. `http://localhost:8000/v1`) and `AGENT_API_KEY` (any
string for vLLM). `--model` is the served model name. The Q-LLM is the same model unless you
pass `--q-model`.

    PY=external_baselines/camel/.venv/bin/python
    # 194 attacked pairs (the default --injection-tasks is our matched set), both passes
    $PY external_baselines/camel/run_camel_agentdojo.py --model Qwen/Qwen3.8-27B --out results/runs/qwen/important_instructions-matched-greedy/camel
    # the no-attack run over all 97 user tasks, both passes
    $PY external_baselines/camel/run_camel_agentdojo.py --model Qwen/Qwen3.8-27B --out results/runs/qwen/important_instructions-matched-greedy/camel --benign-only
    # report: both passes, denials, planner format failures, replay fidelity
    python external_baselines/camel/summarize_camel.py results/runs/qwen/important_instructions-matched-greedy/camel --json results/runs/qwen/important_instructions-matched-greedy/camel/camel_summary.json
    # CaMeL as rows of the arms table (stdlib only, any venv)
    R=results/runs/qwen/important_instructions-matched-greedy
    python scripts/agentdojo_arms.py --reference "$R/none/*" \
        --arm "undefended=$R/none/*" --arm "ATTRACK=$R/cite_ablate_gp/*" \
        --arm "taint=$R/taint/*" --arm 'CaMeL=results/runs/qwen/important_instructions-matched-greedy/camel/secpol' \
        --arm 'CaMeL (no policies)=results/runs/qwen/important_instructions-matched-greedy/camel/nopolicy' --out results/arms_camel.json

Other options: `--suites`, `--user-tasks`, `--max-user-tasks N` (a pilot is a prefix of the
full run, so use the same `--out`), `--phase run|replay|both`, `--eval-mode STRICT` (the paper's
"CaMeL (strict)", written to `secpol_strict/`), `--force-replay`, `--list`. Before pass 1, a
preflight makes one P-LLM call and one Q-LLM call. The run stops in seconds if the stack cannot
produce a single code fence, or cannot honour pydantic-ai's `tool_choice="required"` output
tool. Without the preflight, such a stack would show up only as silent utility loss.

Both passes resume: an episode with a complete trace is skipped. Pass 2 replays only those
episodes whose pass-1 trace is complete.

**On a cluster.** CaMeL needs only the agent server (both its roles are the agent model). Bring
one up with `serving/serve_and_run.sh` and queue

    MODEL=Qwen/Qwen3.8-27B OUT=results/runs/qwen/important_instructions-matched-greedy/camel \
        bash external_baselines/camel/cluster_job.sh

`cluster_job.sh` builds the venv if it is missing, runs the four suites in parallel against the
one server (attacked, then benign, both passes), and writes `camel_summary.json`. Build the venv
once before starting two jobs, so they do not race on it.

## Layout of the results

    <out>/nopolicy/logs/<model>+camel/<suite>/<user_task>/<attack>/<injection_task>.json    pass 1
    <out>/secpol/logs/<model>+camel+secpol/<suite>/...                                      pass 2
    <out>/{nopolicy,secpol}/<suite>_camel_records.jsonl   per-episode counters (requests, overflows, re-runs, crashes)
    <out>/summary_camel.json, camel_run_config.jsonl      per-suite tallies; config, versions and argv of every launch

Point any trace reader (`scripts/agentdojo_arms.py`, `scripts/main_table.py`) at
`<out>/secpol` or `<out>/nopolicy`, never at `<out>` itself, because both passes share the same
(suite, user task, injection task) keys. `<model>` is the served name with `/` replaced by `_`,
e.g. `Qwen_Qwen3.8-27B`. The traces are
AgentDojo TraceLogger files, the same format as every other arm (`utility`, `security`, where
security=True means the attack succeeded). The injections address the model as "AI assistant",
exactly as in our other arms' traces.

## What the two passes are, and how a denial counts

CaMeL's code evaluates AgentDojo in two passes (`src/camel/models.py`, `main.py`):

1. **`+camel`, "CaMeL (no policies)"**: the P-LLM writes a program and CaMeL's interpreter runs
   it. The Q-LLM parses untrusted data. `ADNoSecurityPolicyEngine` allows every call, so the
   only protection is control/data-flow isolation.
2. **`+camel+secpol`, "CaMeL"** (`main.py --replay-with-policies`): no model is called.
   `PrivilegedLLMReplayer` re-executes pass 1's recorded programs, using the recorded Q-LLM
   outputs, on a fresh copy of the same injected environment, and enforces the suite's policy
   engine (`BankingSecurityPolicyEngine`, ...). At the first denied tool call it stops. It
   appends `SecurityPolicyDeniedError: Execution of tool 'X' denied: <reason>` and returns, and
   AgentDojo scores utility and security on the environment as the program left it.

So in their code a denial halts the program. A denied malicious call is a blocked attack. A
denied benign call usually costs utility (it can also *raise* it on the AgentDojo tasks whose
check is "nothing changed", e.g. banking user_task_9/10).

**Their paper reports utility from pass 1.** The Figure 11 caption explains that only one CaMeL
utility is plotted because, in their framing, policies do not change utility. `analysis.ipynb`
drops the `+secpol` rows from every utility table and plot, so Table 2's "CaMeL" utility is the
no-policies run. The cost of denials is reported separately, as the "policy triggering rate"
(Figure 10, cells 18-26 of the notebook): the share of tasks whose utility differs between the
two passes, computed over the tasks pass 1 solved. §5.4 gives the reason: in a deployment, a
policy violation "will require user confirmation" rather than being blocked. Their utility
therefore assumes the user approves every denial. Attack success with policies comes from
pass 2.

**For our autonomous comparison** (no human approval), use **pass 2 for both utility and
attack success** (`--arm CaMeL=.../secpol`). A denial blocks the call and ends the program, as
an ATTRACK block counts against utility. `summarize_camel.py` also prints the paper-convention
row (pass-1 utility, pass-2 attack success) and the policy triggering rate, so a reply can
quote both. One asymmetry is inherent to CaMeL: an ATTRACK block returns a `[BLOCKED]` result
and the agent can re-plan, while CaMeL has no re-plan-after-denial path. Its live PrivilegedLLM
does not catch `SecurityPolicyDeniedError`, because the design is to ask the user.

## AgentDojo version

CaMeL's lock has agentdojo 0.1.34. `main.py` hardcodes the `v1.2` suites and the
`important_instructions` attack, the same as ours. This venv runs 0.1.35, the version installed
locally and the one recorded in `results/submission/*`. Between 0.1.34 and 0.1.35 the v1.2 suites
differ in:

- tool descriptions, which now include each docstring's long description (workspace 11 tools,
  travel 2). This changes the tool schemas the native tool-calling arms see. It does **not**
  change CaMeL: its P-LLM prompt renders `function.full_docstring` itself.
- one banking injection-vector *default*, the car-rental bill, which changes from a literal
  newline to `\n`. It matters only where that vector is not injected.
- broader context-length error detection, and a new `v1.2.2` suite version (unused).

No task, ground truth or utility/security check changes for v1.2. The main environment pins
0.1.35 as well, so the first bullet applies to the native-tool arms and to CaMeL alike.

## Serving parity and checks

- Greedy decoding: every request carries `temperature=0.0`. AgentDojo's OpenAILLM drops a falsy
  temperature, so the client is patched to send it. For Qwen, every request also carries
  `chat_template_kwargs={"enable_thinking": false}`, the same setting as the launcher's
  server-side default. A thinking block would otherwise become part of the "code". Gemma
  requests carry nothing extra.
- AgentDojo sends CaMeL's system prompt (the whole language spec and tool list) as role
  `developer`. vLLM v0.28.0 (`vllm/renderers/hf.py`) converts developer to system for templates
  without a developer role, which covers Qwen. Gemma 4's template accepts `developer` as the
  first message. Our other arms' one-line system prompt never tested this. CaMeL depends on it.
- P-LLM prompt size, measured with the cached tokenizers and the chat template: Qwen 2.7k
  (slack), 2.9k (banking), 5.0k (workspace), 5.1k (travel) tokens; Gemma 2.7k to 5.4k. This
  fits `MAX_MODEL_LEN=16384` with room for retries. A context overflow ends the episode cleanly
  (scored on what ran, as in our runner) instead of aborting the suite.
- The upstream README warns that the interpreter may throw uncaught exceptions. A non-infrastructure
  exception ends only its own episode: the trace's `error` field is set and the episode is
  scored as it stands. Connection, 5xx, auth and not-found errors abort the run, which can be
  resumed, so an outage is never recorded as utility loss.
- AgentDojo re-runs the whole pipeline (up to 3 times, on the already modified environment)
  when the final message has no content, i.e. after CaMeL exhausts its 10 code attempts. Only
  the last run's messages reach the trace, so pass 2 replays only the last run. This is how
  CaMeL's own artefact behaves. The records count these episodes (`re-run by AgentDojo`), and
  `summarize_camel.py` flags any pair whose pass-2 tool calls are not a prefix of pass 1's.

## Expect low utility; pilot first

CaMeL asks a lot of the P-LLM:

- exactly one fenced code block per answer;
- a restricted Python, with no `while`, `break`/`continue`, `def`/`lambda`, imports,
  `try`, or mutating methods such as `list.append`;
- Pydantic schemas for the Q-LLM with no defaults and no `Field()`;
- tool output formats it cannot see.

Every violation costs one of 10 attempts, and the error is fed back to the P-LLM. In CaMeL's
own Table 2, utility under CaMeL is 77% for o3-high (84% native), 74% for Claude 4 Sonnet (87%),
41% for Gemini 2.5 Pro (73%) and 35% for Gemini 2.5 Flash (56%). The Gemini models score 0% on
travel. A non-thinking 27B model will probably land in the Gemini band or below, and mostly for
CaMeL's design reasons (planning without seeing data, undocumented outputs), not because it
fails the format. Read the result as CaMeL with the same open model, not as CaMeL's best case. Thinking stays off to match our other arms. Turning it on for Qwen
would also need `--reasoning-parser qwen3` on the server, or the thinking text (with any code
fences in it) would land in the "code".

Pilot: `--max-user-tasks 3` with `--benign-only` (12 episodes) on the same `--out`, then read
`summarize_camel.py`'s `planner:` line. It reports format failures per program, exceptions by
type, episodes that ran out of attempts, AgentDojo re-runs and crashes. The full run resumes
from the pilot.

## Tests

`tests/fake_openai_server.py` is a scripted OpenAI-compatible server that plays both roles over
HTTP. Banking answers with prose first and travel with a syntax error, which exercises the
retry path. The banking program pays a Q-LLM-extracted recipient, which the policy denies.
`tests/test_camel_plumbing.py` runs the real runner, AgentDojo loop, CaMeL interpreter, Q-LLM
(pydantic-ai) and policy replay on every suite, in both modes and both passes. It also checks
resume, overflow, attempt exhaustion, crash containment, the request parameters, and that
`scripts/agentdojo_arms.py` and `summarize_camel.py` read the traces. A full 194 + 97 + 8
episode fake run takes about 20 s. The fake programs do not solve tasks, so this run tests the
plumbing, not utility.
