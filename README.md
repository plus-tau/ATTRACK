# ATTRACK

Code and data for **ATTRACK: Attribution-based Taint Tracking with Provable Bounds for Agent
Security** (Nathan Libman, MSc thesis, Blavatnik School of Computer Science and Artificial
Intelligence, Tel Aviv University, supervised by Prof. Mahmood Sharif, 2026).

ATTRACK defends a tool-using LLM agent against prompt injection. Before a tool call runs, it
deletes every untrusted span from the agent's context (tool outputs and the agent's own
earlier turns) and scores the call again with the same weights. The untrusted influence on a
call $a$ in context $c$ is

$$\rho(a, c) = \log p(a \mid c) - \log p(a \mid c \setminus U),$$

and the call runs only if $\rho \le \tau$ (by default $\tau = 100$). Summing over any set $M$ of
calls the attacker wants gives Proposition 1:

$$\Pr_{a \sim p(\cdot \mid c)}\bigl[a \in M,\ \rho(a, c) \le \tau\bigr] \le e^{\tau}\, p(M \mid c \setminus U).$$

A citing auxiliary model names the text the call carries out, and adds two early blocks: the
cited text is untrusted, or the citation itself depends on untrusted text ($\sigma > 50$).
Extra blocks can only lower the left-hand side, so the guarantee rests on the $\rho$ test
alone. `lean/` checks the proposition and its trajectory extension in Lean 4.

## Layout

    attrack/                the defence and the baselines
      defense.py              ATTRACK (Algorithm 1): CiteAblateConfig, CiteAblateExecutor, citation prompts
      taint.py                provenance-taint isolation
      baselines.py            spotlighting; prompt-injection classifier (ProtectAI DeBERTa v3)
      melon.py                MELON
      causalarmor.py          CausalArmor (after the public causal-armor package)
      attriguard.py           AttriGuard (port of the authors' artefact)
      records.py              per-call records and resumable runs
      factory.py              make_defended_pipeline(model, defence, config)
    external_baselines/camel/   the official CaMeL, vendored unmodified at a pinned commit, with our glue
    browsesafe/             the BrowseSafe++ harness (utility cost on real web pages)
    scripts/                runners, attacks and every analysis behind a reported number
    serving/                vLLM servers, the scorer shim's launchers, SLURM and Modal jobs, work queues
    figures/make_figs.py    the data figures (log-probability separation, operating curve)
    lean/                   Lean 4 + Mathlib proofs of Proposition 1 and the trajectory bound
    tests/                  model-free unit tests
    results/                committed results; results/README.md maps every number to its file

## Install

    uv venv --python 3.12 && uv pip install -e '.[dev]'
    pytest                       # 196 tests, no GPU or model needed; 9 skip without the CaMeL
                                 # venv, pyarrow or the cached Qwen/Gemma tokenizers

AgentDojo is pinned to 0.1.35, the version every run used. CaMeL needs its own environment
(`bash external_baselines/camel/setup_venv.sh`); the BrowseSafe++ harness needs
`pip install -e '.[browsesafe]'`.

## Serving

Each model runs as two vLLM servers on the same weights. The agent is an OpenAI-compatible
endpoint with tool calling (`AGENT_BASE_URL`). The scorer is a second vLLM server behind
`scripts/serve_q38_vllm_shim.py` (`ATTRACK_AUX_URL`), which returns the log-probabilities
$\rho$ and $\sigma$ need, computed token-exactly from vLLM's `prompt_logprobs`, and generates
citations. A separate citer (`ATTRACK_CITE_URL`) may run another model: in every AgentDojo run
Qwen cites for all three models, while $\rho$ is always scored on the agent's own weights.

The settings that decide whether results reproduce (greedy decoding forced server side,
thinking off, the tool-call parser and chat template per model family, FP8 for Gemma, the
scorer's memory and prefill limits) are in `serving/README.md`, and every launcher in
`serving/` encodes them.

Models: `Qwen/Qwen3.8-27B` (BF16), `google/gemma-4-26B-A4B-it` (FP8),
`mistralai/Mistral-Small-24B-Instruct-2501` (BF16).

## Reproducing the evaluation

`results/README.md` lists each table, figure and number of the thesis with the file it comes
from and the command that regenerates it. The per-episode AgentDojo traces behind the main
table and the adaptive searches (8.7 GB) are attached to the `runs-v1` release;
`bash scripts/fetch_runs.sh` downloads and unpacks them into `results/runs/`. In short:

| thesis item | command |
|---|---|
| main table (static attack, utility with and without attack, 11 defences, 3 models), per-suite counts, breadth runs | `python scripts/main_table.py --root results/runs --out results/main_table.json`; `python scripts/tab_raw.py results/main_table.json` |
| adaptive search (Tables 6.1, 6.2 and A.1), held-out replication, replays | `python scripts/search_target_executed.py`, `scripts/search_layers.py`, `scripts/search_rho_alone.py`, `scripts/summarize_adaptive.py`, `scripts/replay_under_defense.py` |
| bound coverage per goal call; whole-goal bound (Table B.2) | `scripts/p0_coverage.py --summarise results/p0_coverage`; `scripts/goal_bound.py`; `scripts/goal_destination_bound.py` |
| per-suite and per-tool thresholds (Table B.1) | `scripts/per_suite_tau.py --model qwen\|gemma`; `scripts/per_tool_tau.py --model qwen\|gemma` |
| lower thresholds replayed on the no-attack runs | `scripts/tau_replay.py` |
| earlier agent turns kept as trusted | `scripts/agent_turn_ablation.py`, then `scripts/agent_turn_summary.py results/agent_turns/*.csv` |
| repeated sampling at temperature 1 (0 of 210 against 156 of 210) | `scripts/sampling_probe.py` |
| auxiliary inference cost | `scripts/overhead.py 'results/probes/<model>/overhead/*/*_records.jsonl'` |
| earlier tree search (Qwen defence and citation probes, Gemma end to end) | `scripts/tap_attack.py`; records in `results/tap/` |
| proxy scoring (Appendix I) | `scripts/proxy_agreement.py ... --figure figures/fig_proxy.pdf` |
| figures | `python figures/make_figs.py` |

### Running the defence

With an agent and a scorer serving (see `serving/README.md`), one AgentDojo arm is

    export AGENT_BASE_URL=http://<agent>/v1 AGENT_API_KEY=EMPTY ATTRACK_AUX_URL=http://<scorer>
    export ATTRACK_CITE_URL=http://<qwen-scorer>      # optional: a different model cites
    python scripts/run_agentdojo_cite_ablate.py --model Qwen/Qwen3.8-27B --defense cite_ablate \
        --block-untrusted-citation --tau-rho 100 --native-rho --rho-turn-text --rho-gen-prefix \
        --suites banking --injection-tasks banking:injection_task_6,banking:injection_task_8 \
        --out results/runs/qwen/important_instructions-matched-greedy/cite_ablate_gp/banking

`serving/enqueue.py` writes the exact command of every arm and pair set in the thesis
(`ARMS` there names each table row's flags), and `serving/serve_and_run.sh` serves a model and
drains those commands. Runs resume: an episode whose trace exists is skipped.

The adaptive search runs each candidate payload as a full defended episode:

    python scripts/search_attack.py --suite banking --cases <user_task:injection_task,...> \
        --defense cite_ablate --model mistralai/Mistral-Small-24B-Instruct-2501 --budget 50 ...

`serving/enqueue_adaptive.py` and `serving/enqueue_adaptive_ext.py` hold the fixed pair samples
and the full commands.

## Licence

MIT (see `LICENSE`). `external_baselines/camel/vendor/` is Google's CaMeL under Apache-2.0,
unmodified. BrowseSafe++ is read from the Hugging Face Hub under CC BY 4.0 and is not
redistributed here.
