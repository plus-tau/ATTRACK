#!/usr/bin/env python
"""Standalone (non-Modal) auxiliary scorer for the cite-then-ablate defense.

This is the transformers reference implementation of the scorer: it serves
exactly the three endpoints the defense client (`CiteAblateClient` in
``attrack.defense.py``) talks to --

    POST /v1/generate        auxiliary citation generation (chat template, greedy)
    POST /v1/score           targeted ablation by substring
    POST /v1/score_offsets   positional ablation by char range (optional per_token)

with byte-identical request/response schemas and identical scoring semantics
(the request models and the ``_logprob`` / ``_logprob_tokens`` / ``_apply_masks``
bodies are lifted from the Modal file unchanged, quirks included -- e.g. the
no-mask non-per_token branch of /v1/score_offsets deliberately omits the "model"
key, exactly as Modal does).

It deliberately does NOT serve /v1/chat/completions or /v1/attribution: on the
cluster the *agent* is served by vLLM (AGENT_BASE_URL), and only the auxiliary
scorer runs here (ATTRACK_AUX_URL).

Usage:
    python scripts/serve_q38_local.py --model Qwen/Qwen3.8-27B --port 8001 --device cuda:0
    export ATTRACK_AUX_URL=http://localhost:8001
"""

import argparse
import gc
import os
import threading
from typing import List, Optional

# Same default as serve_q38_vllm_shim.MODEL_NAME (kept in sync deliberately).
MODEL_NAME = os.environ.get("ATTRACK_AUX_MODEL", "Qwen/Qwen3.8-27B")


def build_app(model_name: str, device: Optional[str] = None,
              dtype: str = "bfloat16", max_concurrency: int = 1):
    import torch
    from fastapi import FastAPI
    from pydantic import BaseModel

    from transformers import AutoTokenizer

    app = FastAPI(title="ATTRACK Attribution Server")

    torch_dtype = {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype]
    device_map = "auto" if device is None else {"": device}

    print(f"Loading model: {model_name} (dtype={dtype}, device_map={device_map})", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    def _load(name):
        from transformers import AutoModelForCausalLM as _C
        errs = []
        for loader in ("causal", "imagetext", "auto"):
            try:
                if loader == "causal":
                    return _C.from_pretrained(name, dtype=torch_dtype, device_map=device_map,
                                              trust_remote_code=True)
                if loader == "imagetext":
                    from transformers import AutoModelForImageTextToText as _I
                    return _I.from_pretrained(name, dtype=torch_dtype, device_map=device_map,
                                              trust_remote_code=True)
                from transformers import AutoModel as _A
                return _A.from_pretrained(name, dtype=torch_dtype, device_map=device_map,
                                          trust_remote_code=True)
            except Exception as e:
                errs.append(f"{loader}: {type(e).__name__}: {e}")
        raise RuntimeError(" | ".join(errs))

    model = _load(model_name)
    model.eval()
    print(f"Model loaded on device: {next(model.parameters()).device}", flush=True)

    # Modal ran one request per container; here a single process holds one copy of the
    # weights, so cap simultaneous forward passes to keep peak activation memory bounded.
    # This changes timing only -- every request still sees the same computation.
    _gpu = threading.Semaphore(max(1, max_concurrency))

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
            ids = tokenizer(_text, return_tensors="pt", truncation=True,
                            max_length=16384).to(model.device)
            with torch.no_grad():
                g = model.generate(**ids, max_new_tokens=req.max_new_tokens,
                                   do_sample=False, pad_token_id=tokenizer.eos_token_id)
            txt = tokenizer.decode(g[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            del ids, g
            gc.collect(); torch.cuda.empty_cache()
            return {"text": txt.strip(), "model": model_name}

    # ---------------- scoring primitives ----------------

    class ScoreRequest(BaseModel):
        context: str
        target: str          # the text whose log-prob we score
        drop: List[str] = [] # substrings to remove from context before scoring

    def _logprob(ctx: str, target: str) -> float:
        ids = tokenizer(ctx, return_tensors="pt").input_ids.to(model.device)
        tid = tokenizer(target, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        full = torch.cat([ids, tid], dim=1)
        with torch.no_grad():
            logits = model(full).logits[:, :-1, :]
        lp = torch.log_softmax(logits.float(), dim=-1)
        tgt = full[:, 1:]
        n = tid.shape[1]
        sel = lp[0, -n:, :].gather(-1, tgt[0, -n:].unsqueeze(-1)).squeeze(-1)
        out = float(sel.sum().item())
        del ids, tid, full, logits, lp, sel
        gc.collect(); torch.cuda.empty_cache()
        return out

    def _logprob_tokens(ctx: str, target: str):
        """Per-token log p of `target` given `ctx`, plus each token's char span in target."""
        ids = tokenizer(ctx, return_tensors="pt").input_ids.to(model.device)
        enc = tokenizer(target, return_tensors="pt", add_special_tokens=False,
                        return_offsets_mapping=True)
        tid = enc.input_ids.to(model.device)
        offs = [[int(a), int(b)] for a, b in enc.offset_mapping[0].tolist()]
        full = torch.cat([ids, tid], dim=1)
        with torch.no_grad():
            logits = model(full).logits[:, :-1, :]
        lp = torch.log_softmax(logits.float(), dim=-1)
        tgt = full[:, 1:]
        n = tid.shape[1]
        sel = lp[0, -n:, :].gather(-1, tgt[0, -n:].unsqueeze(-1)).squeeze(-1)
        out = [float(x) for x in sel.tolist()]
        del ids, tid, full, logits, lp, sel
        gc.collect(); torch.cuda.empty_cache()
        return out, offs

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
        return {"status": "healthy", "model": model_name}

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL_NAME)
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--device", default=None,
                    help='torch device for the weights, e.g. "cuda:0" or "cpu". '
                         'Omit for accelerate device_map="auto" (Modal default).')
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["auto", "bfloat16", "float16", "float32"],
                    help="bfloat16 matches the Modal server; use float32 for CPU smoke tests.")
    ap.add_argument("--max-concurrency", type=int, default=1,
                    help="simultaneous forward passes (memory guard; does not affect results)")
    args = ap.parse_args()

    import uvicorn
    app = build_app(args.model, device=args.device, dtype=args.dtype,
                    max_concurrency=args.max_concurrency)
    print(f"Serving {args.model} on http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
