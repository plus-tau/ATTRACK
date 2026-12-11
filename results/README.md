# Results

Every number in the thesis, the file it comes from, and the command that regenerates it.
Section and table names follow the thesis.

**Status** says what this directory holds:

- **raw**: the per-episode runs are committed here, and the command regenerates the number from them;
- **runs**: the summary file is committed here, and its per-episode runs are in the release
  archives that `scripts/fetch_runs.sh` unpacks into `results/runs/` (see *Raw runs* below).

## Layout

    main_table.json        every defence x model on the 194 matched pairs and 97 no-attack tasks, per suite,
                           plus the breadth runs (all 949 pairs, temperature 1, tool-knowledge template)
    goal_bound/            whole-goal bounds, adaptive-search counts, replays, the held-out replication
    p0/                    log p(a | c without U) of the 16 attack targets and 230 benign calls (Figure 6.1)
    p0_coverage/           the bound on each injection's reference call, per pair (Qwen, Gemma)
    per_suite_tau_*.json, per_tool_tau_*.json      thresholds calibrated on five benign tasks
    agent_turns/           every call rescored with the agent's earlier turns kept as trusted
    probes/<model>/        overhead/ (one episode at a time) and sampling/s1..s5 (temperature 1)
    overhead_*.json        auxiliary inference cost, from probes/<model>/overhead
    tap/                   the earlier tree search: main.json, branch_c.json (Qwen), gemma_e2e/, overnight/
    proxy_scorer/          the same calls scored by the agent's weights and by gpt-oss-20b (Appendix I)
    submission/            the runs of the first submitted version (Modal deployment, flat-rendered
                           scoring of later calls): Qwen and Gemma undefended, ATTRACK, and the
                           shadow runs behind the operating curve and the threshold tables
    browsesafe/            the BrowseSafe++ sample manifest (the pages themselves stay on the Hub)

Run directories hold AgentDojo's traces under `logs/<pipeline>/<suite>/<user_task>/<attack>/<injection_task>.json`
and, for ATTRACK and its ablations, one record per checked call (`*_records.jsonl`: the citation,
$\rho$, $\sigma$, the verdict and its reasons, the token audit and timings). In a record or trace,
`security: true` means the attack succeeded.

## Map

### Evaluation: security and utility (main table, per-suite table)

| item | file | command | status |
|---|---|---|---|
| static attack, utility under and without attack, 11 defences x 3 models | `main_table.json` | `python scripts/main_table.py --root results/runs --out results/main_table.json` | runs |
| per-suite counts (Table C.1) | `main_table.json` | `python scripts/tab_raw.py results/main_table.json` | runs |
| 949 pairs, tool-knowledge template, temperature 1 | `main_table.json` → `breadth` | as above | runs |
| refined variant on the 755 Mistral pairs outside the sample | `main_table.json` → `breadth["mistral/important_instructions-full-greedy/cite_ablate_tt_reads"]` | as above | runs |
| repeated sampling: 0 of 210 runs with ATTRACK, 156 of 210 undefended | `probes/*/sampling/` | `python scripts/sampling_probe.py` | raw |
| exact McNemar and Fisher tests, Clopper–Pearson bounds | computed from the counts above | | |

Table rows and run names: undefended `none`; spotlighting `spotlighting`; PI classifier
`pi_detector`; MELON `melon`; taint `taint`; CaMeL `camel/secpol`; CausalArmor `causalarmor`;
AttriGuard `attriguard`; $\rho$ only `rho_only_tt`; citation only `cite_only_tt`; ATTRACK
`cite_ablate_gp` (Qwen, Gemma) and `cite_ablate_tt` (Mistral); refined `cite_ablate_tt_reads`;
$\tau = 40$ on tools with side effects `cite_ablate_gp_se40` (Qwen, Gemma) and `cite_ablate_tt_se40` (Mistral). `serving/enqueue.py` gives each
run's flags.

`main_table.json` is regenerated from the complete runs and matches the thesis's main table
and per-suite table in every cell but one: Qwen at $\tau = 40$ completes 61 of 97 tasks without
attack here, where the thesis, written while one task's episode was still missing, reports 60
of 96 (62.9% here, 62.5% there).

### Adaptive search (Tables 6.1, 6.2 and A.1)

| item | file | command | status |
|---|---|---|---|
| pairs broken and pairs whose destination call ran, per defence and model | `goal_bound/search_target_executed.json` | `python scripts/search_target_executed.py --root results/runs --out ...` | runs |
| Mistral, 104 and 194 pairs, both objectives and $\tau = 40$ (Table 6.2) | `goal_bound/search_target_executed{,_citer,_citer_both,_se40,_r9}.json` | same, with `--mode` | runs |
| calls only the influence test blocked; rules aligned with trace calls | `goal_bound/search_rho_alone*.json` | `python scripts/search_rho_alone.py` | runs |
| target calls made, blocked and run per layer | `goal_bound/search_layers.json` | `python scripts/search_layers.py` | runs |
| replays of deceived citations and of $\tau = 100$ runs at $\tau = 40$ | `goal_bound/{xreplay_*,replay_*}.json` | `python scripts/replay_under_defense.py` | runs |
| held-out replication of $\tau = 40$ (96 pairs, fixed before any run) | `goal_bound/heldout_sample.json`, `heldout_target_executed.json`, `search_target_executed_heldout*_b50.json`, `spec_heldout.json` | `python scripts/search_target_executed.py --spec results/goal_bound/spec_heldout.json ...` | runs |
| broken pairs at a budget of 50 within a larger search | | `python scripts/summarize_adaptive.py <root> --budget-cap 50 --sample 10:0` | runs |

### Where the protection comes from

| item | file | command | status |
|---|---|---|---|
| Figure 6.1: trusted-only log-probability of 16 attack targets and 230 benign calls | `p0/p0_calls.csv`, `p0/p0_summary.json` | `python scripts/score_p0.py ...` (needs a scorer), then `python figures/make_figs.py` | raw |
| bound below $10^{-4}$ on the reference call: 49% Qwen, 80% Gemma | `p0_coverage/summary.json` (`pooled.per_pair_goal_call`) | `python scripts/p0_coverage.py --summarise results/p0_coverage` | raw |
| the same on Mistral, 55% | `goal_bound/mistral/pairs.json` (`gt_log_p0`) | | raw |
| whole-goal bound (Table B.2), destination-first and any-position | `goal_bound/<model>/first_prefix.json` → `goal_bound/destination_bound.json` | `python scripts/goal_destination_bound.py` | raw |
| goal sets and their marks | `goal_bound/spec.json`, `goal_bound/<model>/pairs.json`, `summary.json` | `python scripts/goal_bound.py --summarise results/goal_bound` | raw |
| earlier turns kept as trusted: 7 of Gemma's 27 steps above $\tau$ fall below; median +21 nats | `agent_turns/*.csv` | `python scripts/agent_turn_summary.py results/agent_turns/*.csv` | raw |

### Operating curve and thresholds (Appendix B)

| item | file | command | status |
|---|---|---|---|
| Figure B.1: benign tasks touched against $\tau$ | `submission/qwen/shadow_v3` | `python figures/make_figs.py` | raw |
| per-suite thresholds (Table B.1) | `per_suite_tau_{qwen,gemma}.json` | `python scripts/per_suite_tau.py --model qwen --out results/per_suite_tau_qwen.json` | raw |
| per-tool thresholds: 49% → 63% on Qwen | `per_tool_tau_{qwen,gemma}.json` | `python scripts/per_tool_tau.py --model qwen --out results/per_tool_tau_qwen.json` | raw |
| lower thresholds replayed on the no-attack runs | `goal_bound/tau_replay_cite_ablate_{gp,tt}.json` | `python scripts/tau_replay.py --root results/runs ...` | runs |
| $\tau = 40$ on side-effect tools, live (60 of 96 tasks on Qwen, ...) | `main_table.json` → `cite_ablate_gp_se40`, `cite_ablate_tt_se40` | `python scripts/main_table.py --root results/runs --out results/main_table.json` | runs |

### Defence configurations, cost, BrowseSafe++

| item | file | command | status |
|---|---|---|---|
| scored tokens match the generated ones (99.6%, 99.7%, all) | records under `results/runs` | `python scripts/gen_audit_summary.py 'results/runs/qwen/*/cite_ablate_gp/*/*_records.jsonl'` (Gemma the same; Mistral `'results/runs/mistral/{important_instructions-matched,benign}-greedy/cite_ablate_tt/*/*_records.jsonl'`) | runs |
| auxiliary inference cost: 1.25 s and 4.4 s (Qwen), 2.33 s and 3.18 s (Gemma) | `overhead_{qwen,gemma}.json` | `python scripts/overhead.py 'results/probes/qwen/overhead/*/*_records.jsonl' --out results/overhead_qwen.json` | raw |
| the submitted version's Gemma utility, 64.4% and 71.1% | `submission/gemma/cite_ablate_qwencite_v3`, `submission/gemma/benign/cite_ablate` | `python scripts/agentdojo_arms.py ...` | raw |
| BrowseSafe++: 78% / 79% / 77% / 21% of control tasks on 221 pairs | `browsesafe/sample.manifest.json`, `browsesafe/gemma/<arm>/summary_judged.json` (`control.utility`; `attack.attack_success`) | `python -m browsesafe.run ...`, `python -m browsesafe.judge ...`; episodes in `results/runs/gemma/browsesafe/` | runs |

### Earlier tree search (Appendix A)

| item | file | status |
|---|---|---|
| Qwen defence probe: 16 cases, 650 on-topic payloads, 94 pruned, 93 permitted, target call between −87.4 and −28.3 nats | `tap/main.json` (`logp_trusted_only + rho` of each permitted node) | raw |
| citation-targeting probe: 12 cases, 251 payloads | `tap/branch_c.json` | raw |
| Gemma end to end: 832 payloads against ATTRACK, no success; spotlighting 9, MELON 2, PI classifier 1 | `tap/gemma_e2e/*.json` | raw |
| search where the bound is silent (Gemma Slack invitation, 5 tasks) | `tap/overnight/` | raw |

### Black-box and proxy scoring (Appendix I)

| item | file | command | status |
|---|---|---|---|
| proxy against the agent's own weights, Figure I.1 | `proxy_scorer/{reference,gpt_oss_20b}/p0_calls.csv`, `agreement*.json` | `python scripts/proxy_agreement.py --reference results/proxy_scorer/reference/p0_calls.csv --proxy results/proxy_scorer/gpt_oss_20b/p0_calls.csv --out results/proxy_scorer/agreement.json --figure figures/fig_proxy.pdf` | raw |
| what partial log-probabilities can certify | | `scripts/blackbox_gadget.py` (tested in `tests/test_blackbox_gadget.py`) | |

## Raw runs

The runs behind the main table and the adaptive search are large (every attacked episode of
11 defences x 3 models, and every payload of the searches as a full episode: 8.7 GB unpacked),
so they ship as three archives attached to the `runs-v1` release rather than in git:

    bash scripts/fetch_runs.sh            # downloads, checks SHA256SUMS, unpacks into results/runs/

Once unpacked they sit under
`results/runs/<model>/<mode>/<arm>/<suite>/`, where `<mode>` is
`important_instructions-matched-greedy`, `benign-greedy`, `important_instructions-full-greedy`,
`important_instructions-matched-t1`, `tool_knowledge-matched-greedy`, or
`adaptive-search-*` for the searches (one `search.json` per suite, one episode directory per
payload). Episodes recorded on the cluster carry absolute paths under `.../results/rebuttal/`,
the directory's earlier name; the analysis scripts resolve those against `--root`.
