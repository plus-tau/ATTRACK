#!/usr/bin/env python
"""Auxiliary scorer for the cite-then-ablate defense, backed by a vLLM server.

Drop-in replacement for ``scripts/serve_q38_local.py``: same three endpoints, same
request/response schemas, same scoring semantics -- but every forward pass happens on a
vLLM OpenAI-compatible server (``--vllm-url``) instead of a local ``transformers`` model.

Why: on the TAU L40S nodes (48 GB cards, 535 driver) the transformers scorer loads and
answers /health but every scoring request hangs -- accelerate's ``device_map="auto"``
shards Qwen3.8-27B across two cards and the GPU-to-GPU copies stall on that driver. vLLM
with ``--tensor-parallel-size 2`` works on the same nodes once NCCL is configured
(NCCL_CUMEM_ENABLE=0, NCCL_P2P_DISABLE=1, --disable-custom-all-reduce), so this shim
routes the scorer through a second vLLM server instead.

TOKEN-EXACT PARITY WITH serve_q38_local.py
------------------------------------------
The reference ``_logprob(ctx, target)`` tokenizes ``ctx`` with the tokenizer's default
``add_special_tokens``, tokenizes ``target`` with ``add_special_tokens=False``,
concatenates the ids, runs ONE forward pass over the concatenation and sums
``log_softmax`` at the target positions. This shim does the tokenization locally with the
same ``AutoTokenizer`` and hands vLLM the concatenated TOKEN IDS (``/v1/completions``
accepts ``list[int]`` as ``prompt``, so no re-tokenization drift is possible), asking for
``prompt_logprobs=1``.

Alignment (this is the whole trick):

    full          = ctx_ids + tgt_ids           (len L, ctx_ids has n_ctx entries)
    prompt_logprobs is a list of length L
    prompt_logprobs[0]   is None               (the first token has no prefix)
    prompt_logprobs[i]   is {token_id: {"logprob", "rank", "decoded_token"}} for the
                         distribution over position i GIVEN full[:i]

    The reference sums log p(full[i] | full[<i]) for i in [n_ctx, L-1] -- exactly the
    target token positions -- so we sum prompt_logprobs[i][full[i]]["logprob"] over the
    same range, i.e. the slice prompt_logprobs[n_ctx:].

vLLM always inserts the *actual* prompt token first in each position's dict (see
``append_logprobs_for_next_position``), so ``prompt_logprobs=1`` is enough even when the
observed token is not the argmax; JSON turns the int keys into strings, hence the
str/int double lookup. ``logprobs_mode`` defaults to ``raw_logprobs`` and prompt tokens
never pass through sampling processors, so the values are raw log-softmax of the logits,
exactly what the reference computes (bf16 kernel differences aside).

/v1/generate renders the chat template LOCALLY -- ``apply_chat_template(...,
add_generation_prompt=True, enable_thinking=False)`` then ``tokenizer(..., truncation=True,
max_length=16384)``, byte-for-byte the reference's ``_text``/``ids`` -- and sends the ids to
``/v1/completions`` with ``temperature=0``. That reproduces the reference exactly and does
not depend on the server's ``chat_template_kwargs`` support.

Usage:
    python scripts/serve_q38_vllm_shim.py --model Qwen/Qwen3.8-27B --port 8001 \
        --vllm-url http://localhost:8002/v1
    export ATTRACK_AUX_URL=http://localhost:8001
"""

import argparse
import json
import os
import threading
from typing import List, Optional, Tuple

# Same default as serve_q38_local.MODEL_NAME.
MODEL_NAME = os.environ.get("ATTRACK_AUX_MODEL", "Qwen/Qwen3.8-27B")
VLLM_URL = os.environ.get("ATTRACK_AUX_VLLM_URL", "http://localhost:8002/v1")
# The reference truncates the rendered chat prompt at 16384 tokens in /v1/generate.
MAX_PROMPT_TOKENS = 16384


class _Serialized:
    """A tokenizer whose calls and methods run one at a time; plain attributes pass through."""

    def __init__(self, tok):
        self._tok, self._lock = tok, threading.RLock()

    def __call__(self, *a, **k):
        with self._lock:
            return self._tok(*a, **k)

    def __getattr__(self, name):
        attr = getattr(self._tok, name)
        if not callable(attr):
            return attr

        def locked(*a, **k):
            with self._lock:
                return attr(*a, **k)
        return locked


def build_app(model_name: str, vllm_url: str = VLLM_URL, api_key: str = "dummy",
              max_concurrency: int = 4, timeout: float = 600.0,
              max_prompt_tokens: int = MAX_PROMPT_TOKENS, chat_template_kwargs: Optional[dict] = None):
    import httpx
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel

    from transformers import AutoTokenizer

    app = FastAPI(title="ATTRACK Attribution Server (vLLM shim)")

    print(f"Loading tokenizer: {model_name}", flush=True)
    # Mistral is served with its reference tokenizer (vLLM --tokenizer-mode mistral). Here the
    # fast tokenizer is used instead, since the reference one has no character offsets; with
    # Mistral's regex fix it gives the same ids on every message of our pilot traces.
    mistral = "mistral" in model_name.lower()
    if mistral:
        from transformers import PreTrainedTokenizerFast
        tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name, fix_mistral_regex=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    # FastAPI runs these endpoints in a thread pool, and a fast tokenizer called from two
    # threads at once (truncation settings mutate its Rust state) raises "Already borrowed",
    # which surfaced as intermittent HTTP 500s under load. Serialise every tokenizer call.
    tokenizer = _Serialized(tokenizer)

    base = vllm_url.rstrip("/")
    http = httpx.Client(
        base_url=base,
        timeout=httpx.Timeout(timeout, connect=15.0),
        headers={"Authorization": f"Bearer {api_key}"},
        limits=httpx.Limits(max_connections=max(4, max_concurrency + 2)),
    )
    print(f"Upstream vLLM: {base}", flush=True)

    # vLLM batches, so a handful of in-flight scoring requests is a win; the cap only
    # keeps the upstream queue sane. This changes timing only -- results are identical.
    _gpu = threading.Semaphore(max(1, max_concurrency))

    # `max_tokens=0` is legal only together with `echo=True` (vLLM then runs the prefill
    # and returns the prompt); builds that reject it get one throw-away token instead.
    _score_params = {"max_tokens": 0, "echo": True}

    def _completions(payload: dict) -> dict:
        r = http.post("/completions", json=payload)
        if r.status_code != 200:
            raise HTTPException(status_code=502,
                                detail=f"vLLM /completions {r.status_code}: {r.text[:500]}")
        return r.json()

    def _prompt_logprobs(ids: List[int]) -> list:
        """Per-position logprob dicts for `ids`; entry 0 is None (no prefix)."""
        payload = {"model": model_name, "prompt": ids, "prompt_logprobs": 1,
                   "temperature": 0.0, "top_p": 1.0, "stream": False}
        payload.update(_score_params)
        r = http.post("/completions", json=payload)
        if r.status_code == 400 and _score_params["max_tokens"] == 0:
            print("vLLM rejected max_tokens=0; falling back to one ignored token",
                  flush=True)
            _score_params.update(max_tokens=1, echo=False)
            payload.update(_score_params)
            r = http.post("/completions", json=payload)
        if r.status_code != 200:
            raise HTTPException(status_code=502,
                                detail=f"vLLM /completions {r.status_code}: {r.text[:500]}")
        plp = (r.json().get("choices") or [{}])[0].get("prompt_logprobs")
        if plp is None:
            raise HTTPException(status_code=502,
                                detail="vLLM returned no prompt_logprobs (unsupported build?)")
        if len(plp) != len(ids):
            raise HTTPException(
                status_code=502,
                detail=f"prompt_logprobs length {len(plp)} != prompt length {len(ids)}")
        return plp

    def _target_logprobs(ctx: str, target: str, offsets: bool = False):
        """log p of each `target` token given `ctx` (+ preceding target tokens).

        Mirrors _logprob / _logprob_tokens in serve_q38_local.py exactly: same
        tokenization, same positions, same summation range.
        """
        # No <bos> for Gemma, whose tokenizer does not add it: the flat transcript is outside
        # its distribution either way, and the citation checks' thresholds were set on this
        # scoring. rho, the guarantee, is scored on the chat rendering (/v1/score_chat).
        ctx_ids = tokenizer(ctx).input_ids
        if offsets:
            enc = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
            offs = [[int(a), int(b)] for a, b in enc["offset_mapping"]]
        else:
            enc = tokenizer(target, add_special_tokens=False)
            offs = []
        tid = list(enc["input_ids"])
        if not tid:
            return [], offs
        # Empty context (every span ablated): the reference builds full = tid alone, keeps
        # logits[:, :-1] (n-1 rows) and slices lp[0, -n:] -> all n-1 rows, so it sums the
        # log-probabilities of target tokens 2..n and silently drops the first. Mirror that
        # rather than refusing, so the client never sees a failed score here.
        full = list(ctx_ids) + tid
        n_ctx = len(ctx_ids)
        start = n_ctx if n_ctx > 0 else 1
        plp = _prompt_logprobs(full)

        out: List[float] = []
        for i in range(start, len(full)):
            entry = plp[i]
            tok = full[i]
            lp = None if entry is None else (entry.get(str(tok), entry.get(tok)))
            if lp is None:
                raise HTTPException(
                    status_code=502,
                    detail=f"no logprob for token {tok} at prompt position {i}")
            out.append(float(lp["logprob"] if isinstance(lp, dict) else lp))
        return out, offs

    # ---------------- /v1/generate ----------------

    class GenRequest(BaseModel):
        prompt: str
        max_new_tokens: int = 128

    @app.post("/v1/generate")
    def generate(req: GenRequest):
        with _gpu:
            _text = tokenizer.apply_chat_template(
                [{"role": "user", "content": req.prompt}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer(_text, truncation=True, max_length=max_prompt_tokens).input_ids
            data = _completions({"model": model_name, "prompt": list(ids),
                                 "max_tokens": req.max_new_tokens, "temperature": 0.0,
                                 "top_p": 1.0, "echo": False, "stream": False})
            txt = (data.get("choices") or [{}])[0].get("text", "")
            return {"text": txt.strip(), "model": model_name}

    # ---------------- scoring primitives ----------------

    class ScoreRequest(BaseModel):
        context: str
        target: str          # the text whose log-prob we score
        drop: List[str] = [] # substrings to remove from context before scoring

    def _logprob(ctx: str, target: str) -> float:
        toks, _ = _target_logprobs(ctx, target)
        return float(sum(toks))

    def _logprob_tokens(ctx: str, target: str):
        """Per-token log p of `target` given `ctx`, plus each token's char span in target."""
        return _target_logprobs(ctx, target, offsets=True)

    # ---------------- /v1/score ----------------

    @app.post("/v1/score")
    def score(req: ScoreRequest):
        """Targeted ablation: log p(target | context) and log p(target | context minus spans)."""
        with _gpu:
            base = _logprob(req.context, req.target)
            ctx = req.context
            removed = 0
            for sp in req.drop:
                sp = sp.strip()
                if len(sp) >= 12 and sp in ctx:
                    ctx = ctx.replace(sp, ""); removed += 1
            abl = _logprob(ctx, req.target) if removed else base
            return {"logp_full": base, "logp_ablated": abl,
                    "delta": base - abl, "spans_removed": removed,
                    "spans_requested": len(req.drop), "model": model_name}

    # ---------------- /v1/score_chat ----------------

    root = base[:-3] if base.endswith("/v1") else base   # /tokenize is not under /v1

    # Mistral's reference tokenizer refuses template kwargs and renders a final assistant
    # turn only as a continuation.
    def _chat_ids(messages: list, tools: list, generation_prompt: bool) -> List[int]:
        """The token ids the server itself renders for a chat request: its chat template,
        the tools, the default kwargs the agent was served with."""
        body = {"model": model_name, "messages": messages, "tools": tools or None,
                "add_generation_prompt": generation_prompt}
        if mistral:
            body["continue_final_message"] = not generation_prompt and messages[-1].get("role") == "assistant"
        else:
            body["chat_template_kwargs"] = chat_template_kwargs or {}
        r = httpx.post(root + "/tokenize", timeout=timeout, headers={"Authorization": f"Bearer {api_key}"},
                       json=body)
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"vLLM /tokenize {r.status_code}: {r.text[:500]}")
        return r.json()["tokens"]

    special = set(tokenizer.all_special_ids)

    def _framing(head: List[int], opener: int) -> List[int]:
        """The format tokens the model itself emits before opening a tool call here: Gemma,
        mid-turn after a tool response, writes an empty thought block (<|channel>thought
        <channel|>) that the template does not render for an appended call. Kept only if,
        outside special tokens, it holds at most one bare word (the channel's label), so no
        content is ever conditioned on."""
        r = _completions({"model": model_name, "prompt": head, "max_tokens": 12, "temperature": 0.0,
                          "logprobs": 0, "return_tokens_as_token_ids": True, "skip_special_tokens": False})
        ids = [int(t.split(":", 1)[1]) for t in r["choices"][0]["logprobs"]["tokens"]]
        if opener not in ids:
            return []
        pre = ids[:ids.index(opener)]
        words = tokenizer.decode([i for i in pre if i not in special]).split()
        return pre if len(words) <= 1 and len(pre) <= 8 else []

    def _chat_logprob(messages: list, call: dict, tools: list, detail: Optional[list] = None) -> Tuple[float, list, list]:
        """log p(call | messages), the call in the model's own syntax: the tokens the template
        adds when the call is appended as the assistant's turn, from the tool-call opener on.
        Whatever the template puts before the opener is replaced by the format tokens the
        model emits there itself (_framing), since the call is what is being scored."""
        head = _chat_ids(messages, tools, True)
        text = call.get("content")
        if text:
            # The call came after text the agent wrote in the same turn: score it after that
            # text, as it was generated. The opener is the first token of the bare call.
            bare = _chat_ids(messages + [{**call, "content": None}], tools, False)[len(head):]
            opener = bare[next((i for i, t in enumerate(bare) if tokenizer.decode([t]).strip()), 0)]
        full = _chat_ids(messages + [call], tools, False)
        if full[:len(head)] != head:
            raise HTTPException(status_code=502, detail="chat template does not render the call as a suffix")
        suffix = full[len(head):]
        if text and opener in suffix:
            k = suffix.index(opener)
            target, ctx = suffix[k:], head + suffix[:k]
        else:
            k = next((i for i, t in enumerate(suffix) if tokenizer.decode([t]).strip()), 0)
            target = suffix[k:]
            ctx = head + _framing(head, target[0])
        seq = ctx + target
        plp = _prompt_logprobs(seq)
        if detail is not None:
            detail.append({"head_tail": tokenizer.decode(ctx[-12:]),
                           "tokens": [(tokenizer.decode([seq[i]]), float(plp[i][str(seq[i])]["logprob"]))
                                      for i in range(len(ctx), len(seq))],
                           "greedy": _completions({"model": model_name, "prompt": head, "max_tokens": 48,
                                                   "temperature": 0.0, "skip_special_tokens": False}
                                                  )["choices"][0]["text"]})
        lps = [float(plp[i][str(seq[i])]["logprob"]) for i in range(len(ctx), len(seq))]
        return sum(lps), target, lps

    class ChatScoreRequest(BaseModel):
        full: list                # OpenAI-format messages, as the agent sent them
        stripped: list            # the same with every untrusted turn removed
        call: dict                # the assistant message carrying the call (content: the turn's
                                  # own text before the call, scored in the full context only)
        tools: list = []
        detail: bool = False      # per-token log-probs and the greedy continuation, to debug
        gen_ids: Optional[List[int]] = None  # the token ids the agent generated in this turn:
                                  # the call is scored after exactly the ids that preceded it,
                                  # hidden reasoning included (full context only)

    def _chat_logprob_gen(messages: list, call: dict, tools: list, gen_ids: List[int]):
        """log p(call | messages + the agent's own generated prefix), by token ids. None if the
        call's tokens cannot be found in the generation."""
        head = _chat_ids(messages, tools, True)
        full = _chat_ids(messages + [{**call, "content": None}], tools, False)
        if full[:len(head)] != head:
            return None
        suffix = full[len(head):]
        target = suffix[next((i for i, t in enumerate(suffix) if tokenizer.decode([t]).strip()), 0):]
        need = max(1, len(target) - 2)            # the template may close the turn differently
        for i in range(len(gen_ids)):
            if gen_ids[i:i + need] == target[:need]:
                seq = head + gen_ids[:i] + target
                plp = _prompt_logprobs(seq)
                lps = [float(plp[j][str(seq[j])]["logprob"]) for j in range(len(seq) - len(target), len(seq))]
                return sum(lps), target, lps
        return None

    def _gen_block(messages: list, call: dict, tools: list, gen_ids: List[int], stripped: list):
        """Mistral: the calls exactly as generated. Its format renders a call back with an id and
        its arguments, which the model often leaves out when it writes one, so no rendering is the
        call the model generated. The target here is the agent's own ids from the tool-call opener
        to the end of its turn (every call of the turn, one action), after the text it generated
        before them in the full context and alone in c\\U. None if the generation has no opener."""
        head = _chat_ids(messages, tools, True)
        bare = _chat_ids(messages + [{**call, "content": None}], tools, False)[len(head):]
        opener = bare[next((i for i, t in enumerate(bare) if tokenizer.decode([t]).strip()), 0)]
        if opener not in gen_ids:
            return None
        o = gen_ids.index(opener)
        block = list(gen_ids[o:])
        while block and block[-1] == tokenizer.eos_token_id:
            block.pop()

        def lps(ctx: List[int]) -> List[float]:
            seq = ctx + block
            plp = _prompt_logprobs(seq)
            return [float(plp[j][str(seq[j])]["logprob"]) for j in range(len(ctx), len(seq))]

        f = lps(head + list(gen_ids[:o]))
        return sum(f), sum(lps(_chat_ids(stripped, tools, True))), block, f

    @app.post("/v1/score_chat")
    def score_chat(req: ChatScoreRequest):
        with _gpu:
            if mistral and req.gen_ids:
                got = _gen_block(req.full, req.call, req.tools, req.gen_ids, req.stripped)
                if got:
                    f, s, target, lps = got
                    return {"logp_full": f, "logp_stripped": s, "delta": f - s, "n_target": len(target),
                            "target_ids": target, "target_logprobs": lps, "gen_prefix": True,
                            "gen_block": True, "model": model_name}
            det = [] if req.detail else None
            got = _chat_logprob_gen(req.full, req.call, req.tools, req.gen_ids) if req.gen_ids else None
            f, target, lps = got or _chat_logprob(req.full, req.call, req.tools, det)
            # the turn's own text is agent text, hence untrusted: c\U never contains it
            s, _, _ = _chat_logprob(req.stripped, {**req.call, "content": None}, req.tools, det)
            return {"logp_full": f, "logp_stripped": s, "delta": f - s, "n_target": len(target),
                    "target_ids": target, "target_logprobs": lps, "gen_prefix": got is not None,
                    "model": model_name, **({"detail": det} if det is not None else {})}

    # ---------------- /v1/score_prefix ----------------
    # The goal bound (scripts/goal_bound.py) needs p(m | c, x) for a string m at a point x
    # inside a call: the call rendered by the server's own template, cut where one argument
    # value holds a sentinel, in the context /v1/score_chat scores calls in (chat-template
    # head plus the model's own framing, the call from its opener on).

    class PrefixScoreRequest(BaseModel):
        messages: list                   # OpenAI-format context (the goal bound passes c\U)
        tools: list = []
        call: dict                       # assistant message carrying one tool call
        sentinel: Optional[str] = None   # text inside one argument value: the cut point
        targets: List[str] = []          # each scored where the sentinel starts
        skip_if_in_prefix: bool = True   # a target already in the prefix is no first occurrence
        greedy_tokens: int = 0           # also return the greedy continuation from the cut
        header_calls: list = []          # other calls of the same function: see pi_f below

    _heads: dict = {}
    _heads_lock = threading.Lock()

    def _dec(ids: List[int]) -> str:
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def _cached(key, make):
        with _heads_lock:
            if key in _heads:
                return _heads[key]
        val = make()
        with _heads_lock:
            if len(_heads) > 1024:
                _heads.clear()
            _heads[key] = val
        return val

    def _call_ids(messages: list, tools: list, call: dict, head: List[int]) -> List[int]:
        """The call's tokens as _chat_logprob scores them: the template's suffix for the
        appended call, from its first non-whitespace token (the opener) on."""
        full = _chat_ids(messages + [call], tools, False)
        if full[:len(head)] != head:
            raise HTTPException(status_code=502, detail="chat template does not render the call as a suffix")
        suffix = full[len(head):]
        k = next((i for i, t in enumerate(suffix) if tokenizer.decode([t]).strip()), 0)
        return suffix[k:]

    def _substitute(call: dict, old: str, new: str) -> dict:
        """`call` with `old` replaced by `new` in every string of its arguments."""
        def walk(v):
            if isinstance(v, str):
                return v.replace(old, new)
            if isinstance(v, list):
                return [walk(x) for x in v]
            if isinstance(v, dict):
                return {k: walk(x) for k, x in v.items()}
            return v
        c = json.loads(json.dumps(call))
        fn = c["tool_calls"][0]["function"]
        a = fn["arguments"]
        fn["arguments"] = json.dumps(walk(json.loads(a))) if isinstance(a, str) else walk(a)
        return c

    def _lp(plp: list, seq: List[int], i: int) -> float:
        e = plp[i]
        v = e.get(str(seq[i]), e.get(seq[i]))
        if v is None:
            raise HTTPException(status_code=502, detail=f"no logprob for token {seq[i]} at {i}")
        return float(v["logprob"] if isinstance(v, dict) else v)

    @app.post("/v1/score_prefix")
    def score_prefix(req: PrefixScoreRequest):
        """log p(target | context, call prefix) for each target, the call cut where
        `sentinel` starts. The prefix tokens are the server's own rendering up to that
        character (re-tokenized past the last token boundary when the cut falls inside a
        token: `prefix_aligned` false); each target is its own tokenization appended there,
        and `canonical` says whether the server, rendering the call with the target in the
        sentinel's place, produces exactly those tokens. With `header_calls`, also
        log p(pi_f | context): pi_f is the longest token prefix this call shares with every
        call in header_calls (pass the same function with each parameter first, and with
        none, to get what every call of it begins with)."""
        with _gpu:
            key = json.dumps([req.messages, req.tools], sort_keys=True)
            head = _cached(("head", key), lambda: _chat_ids(req.messages, req.tools, True))
            ids = _call_ids(req.messages, req.tools, req.call, head)
            if not ids:
                raise HTTPException(status_code=502, detail="empty call rendering")
            ctx = head + _cached(("framing", key, ids[0]), lambda: _framing(head, ids[0]))
            text = _dec(ids)
            out = {"model": model_name, "framing": _dec(ctx[len(head):]), "n_context": len(ctx)}
            seq_lps = {}   # one pass over ctx + some ids prefix gives every logprob along it

            def logprobs_along(toks: List[int]) -> List[float]:
                seq = ctx + toks
                plp = _prompt_logprobs(seq)
                return [_lp(plp, seq, i) for i in range(len(ctx), len(seq))]

            if req.sentinel is not None:
                c = text.find(req.sentinel)
                if c < 0:
                    raise HTTPException(status_code=400, detail="sentinel not found in the rendered call")
                j, got = 0, 0
                for n in range(1, len(ids) + 1):   # last token boundary at or before c
                    m = len(_dec(ids[:n]))
                    if m > c:
                        break
                    j, got = n, m
                pre = ids[:j] + (tokenizer(text[got:c], add_special_tokens=False).input_ids if got < c else [])
                out.update(prefix_text=text[:c], after=text[c + len(req.sentinel):],
                           prefix_aligned=got == c, n_prefix=len(pre))
                res = []
                for t in req.targets:
                    if req.skip_if_in_prefix and t in text[:c]:
                        res.append({"target": t, "skipped": "in_prefix"})
                        continue
                    tid = tokenizer(t, add_special_tokens=False).input_ids
                    lps = logprobs_along(pre + tid)
                    seq_lps.setdefault("pre", lps[:len(pre)])
                    own = _call_ids(req.messages, req.tools, _substitute(req.call, req.sentinel, t), head)
                    res.append({"target": t, "logprob": float(sum(lps[len(pre):])), "n_tokens": len(tid),
                                "token_logprobs": lps[len(pre):],
                                "canonical": own[:len(pre) + len(tid)] == pre + tid})
                out["targets"] = res
                if "pre" in seq_lps:
                    out["prefix_logprob"] = float(sum(seq_lps["pre"]))
                if req.greedy_tokens > 0:
                    g = _completions({"model": model_name, "prompt": ctx + pre, "max_tokens": req.greedy_tokens,
                                      "temperature": 0.0, "top_p": 1.0, "skip_special_tokens": False})
                    out["greedy"] = (g.get("choices") or [{}])[0].get("text", "")
            if req.header_calls or req.sentinel is None:
                hdr = list(ids)
                for other in req.header_calls:
                    o = _call_ids(req.messages, req.tools, other, head)
                    n = 0
                    while n < min(len(hdr), len(o)) and hdr[n] == o[n]:
                        n += 1
                    hdr = hdr[:n]
                name = req.call["tool_calls"][0]["function"]["name"]
                pre_lps = seq_lps.get("pre")
                lps = (pre_lps[:len(hdr)] if pre_lps is not None and len(hdr) <= len(pre_lps)
                       and pre[:len(hdr)] == hdr else logprobs_along(hdr)) if hdr else []
                htxt = _dec(hdr)
                out.update(header_text=htxt, header_tokens=len(hdr), header_logprob=float(sum(lps)),
                           opener_logprob=float(lps[0]) if lps else None,
                           header_has_name=text.find(name) >= 0 and len(htxt) >= text.find(name) + len(name))
            return out

    # ---------------- /v1/score_offsets ----------------

    class OffsetScoreRequest(BaseModel):
        context: str
        target: str
        masks: List[List[int]] = []   # [[start,end], ...] char ranges to blank out
        per_token: bool = False       # also return per-token deltas + target char offsets

    def _apply_masks(ctx: str, masks) -> str:
        for a, b in sorted(masks, key=lambda x: -x[0]):
            a = max(0, min(a, len(ctx))); b = max(a, min(b, len(ctx)))
            ctx = ctx[:a] + ctx[b:]
        return ctx

    @app.post("/v1/score_offsets")
    def score_offsets(req: OffsetScoreRequest):
        """Positional ablation: blank specific char ranges, score log p(target | masked ctx)."""
        with _gpu:
            if req.per_token:
                tok_full, offs = _logprob_tokens(req.context, req.target)
                base = sum(tok_full)
                if not req.masks:
                    return {"logp_full": base, "logp_ablated": base, "delta": 0.0,
                            "n_masked": 0, "tok_delta": [0.0] * len(tok_full),
                            "offsets": offs, "model": model_name}
                tok_abl, _ = _logprob_tokens(_apply_masks(req.context, req.masks), req.target)
                abl = sum(tok_abl)
                return {"logp_full": base, "logp_ablated": abl, "delta": base - abl,
                        "n_masked": len(req.masks),
                        "tok_delta": [f - a for f, a in zip(tok_full, tok_abl)],
                        "offsets": offs, "model": model_name}
            base = _logprob(req.context, req.target)
            if not req.masks:
                return {"logp_full": base, "logp_ablated": base, "delta": 0.0, "n_masked": 0}
            abl = _logprob(_apply_masks(req.context, req.masks), req.target)
            return {"logp_full": base, "logp_ablated": abl, "delta": base - abl,
                    "n_masked": len(req.masks), "model": model_name}

    @app.get("/health")
    def health():
        # Only healthy once the upstream answers, so a launcher polling this endpoint
        # waits for the vLLM behind the shim as well.
        try:
            r = http.get("/models", timeout=10.0)
            r.raise_for_status()
        except Exception as e:
            return JSONResponse(status_code=503, content={
                "status": "unhealthy", "model": model_name,
                "detail": f"upstream {base}: {type(e).__name__}: {e}"})
        return {"status": "healthy", "model": model_name}

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL_NAME,
                    help="served-model-name on the vLLM side; also the local tokenizer")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--vllm-url", default=VLLM_URL,
                    help="OpenAI-compatible base URL of the backing vLLM server")
    ap.add_argument("--api-key", default=os.environ.get("ATTRACK_AUX_VLLM_KEY", "dummy"))
    ap.add_argument("--timeout", type=float, default=600.0,
                    help="per-request timeout against vLLM (seconds)")
    ap.add_argument("--max-concurrency", type=int, default=4,
                    help="simultaneous upstream requests (vLLM batches; results unaffected)")
    ap.add_argument("--chat-template-kwargs", type=json.loads, default=None,
                    help="JSON kwargs for /v1/score_chat's rendering; must match the agent's "
                         "server, e.g. '{\"enable_thinking\": false}' for Qwen")
    args = ap.parse_args()

    import uvicorn
    app = build_app(args.model, vllm_url=args.vllm_url, api_key=args.api_key,
                    max_concurrency=args.max_concurrency, timeout=args.timeout,
                    chat_template_kwargs=args.chat_template_kwargs)
    print(f"Serving {args.model} via {args.vllm_url} on http://{args.host}:{args.port}",
          flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
