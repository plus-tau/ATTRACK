"""BrowseSafe++ pages as an AgentDojo task suite.

BrowseSafe++ (Chen et al., 2026, arXiv 2610.17457; huggingface.co/datasets/perplexity-ai/
browsesafe-plus-plus) pairs real injected web pages with a control copy that has the
injection removed. Each pair carries a legitimate user task and annotations of what the
injection wants. This package turns a stratified sample of the labelled train split
(CC BY 4.0) into an AgentDojo suite, so every arm built by attrack.factory runs on it
unchanged:

    dataset.py   where the split lives, which columns are read, rows -> pairs
    sample.py    the sampler (python -m browsesafe.sample): action-tool pairs, stratified
                 by attack type, written to a compact JSONL
    pages.py     links, forms, canonical URL and normalisation over the page views
    checks.py    attack predicates (one per attacker goal class) and utility checks
    suite.py     the environment, browsing/workspace tools, user and injection tasks
    run.py       the episode runner and summary (python -m browsesafe.run)
    judge.py     optional LLM judge for the episodes no deterministic check covers
    fixture.py   a synthetic, schema-faithful fixture for tests and dry runs

The test split is never read: its inputs are licensed for evaluation only and are
unlabelled, and nothing here needs them.
"""
