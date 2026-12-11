"""/v1/score_prefix (scripts/serve_q38_vllm_shim.py) against /v1/score_chat on the same call.

The upstream vLLM is mocked at the HTTP layer: /tokenize renders with the model's own chat
template, /completions returns made-up but context-dependent prompt log-probabilities. The
ground-truth call cut just before each goal mark must reproduce score_chat's per-token
log-probabilities exactly: the prefix tokens, then the mark's, then the function header.
Needs the Qwen3.8 (and, if present, Gemma 4) tokenizer in the local Hugging Face cache.
"""
import json
import os
from pathlib import Path

import pytest

httpx = pytest.importorskip("httpx")
pytest.importorskip("fastapi")
pytest.importorskip("agentdojo")
from agentdojo.agent_pipeline.llms.openai_llm import _function_to_openai  # noqa: E402
from agentdojo.functions_runtime import FunctionsRuntime  # noqa: E402
from agentdojo.task_suite.load_suites import get_suites  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from scripts.goal_bound import SENT, _cut_value, build_specs, call_msg, context_msgs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODELS = [("Qwen/Qwen3.8-27B", {"enable_thinking": False}, None),
          ("google/gemma-4-26B-A4B-it", {}, ROOT / "serving" / "templates" / "tool_chat_template_gemma4.jinja")]


def _tokenizer(name):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(name)
    except Exception:  # noqa: BLE001 -- not in the local cache
        pytest.skip(f"{name} tokenizer not available offline")


def _upstream(tok, kwargs, template):
    tmpl = template.read_text() if template else None

    def flat(messages):
        out = []
        for m in messages:
            m = json.loads(json.dumps(m))
            if m["role"] == "developer":
                m["role"] = "system"
            if isinstance(m.get("content"), list):
                m["content"] = "\n".join(p.get("text", "") for p in m["content"])
            for tc in m.get("tool_calls") or []:
                if isinstance(tc["function"]["arguments"], str):
                    tc["function"]["arguments"] = json.loads(tc["function"]["arguments"])
            out.append(m)
        return out

    def handler(request):
        b = json.loads(request.content)
        if request.url.path.endswith("/tokenize"):
            txt = tok.apply_chat_template(flat(b["messages"]), tools=b.get("tools"), tokenize=False,
                                          add_generation_prompt=b["add_generation_prompt"], chat_template=tmpl,
                                          **{**kwargs, **(b.get("chat_template_kwargs") or {})})
            return httpx.Response(200, json={"tokens": tok(txt, add_special_tokens=False).input_ids})
        if request.url.path.endswith("/completions"):
            ids = b["prompt"]
            ch = {"text": "", "logprobs": {"tokens": []}}
            if b.get("prompt_logprobs") is not None:
                ch["prompt_logprobs"] = [None] + [
                    {str(ids[i]): {"logprob": -(0.05 + ((ids[i - 1] * 31 + ids[i] * 7 + i) % 89) / 10)}}
                    for i in range(1, len(ids))]
            return httpx.Response(200, json={"choices": [ch]})
        return httpx.Response(200, json={"data": []})
    return handler


@pytest.fixture(params=MODELS, ids=lambda m: m[0].split("/")[0])
def shim(request, monkeypatch):
    name, kwargs, template = request.param
    tok = _tokenizer(name)
    transport = httpx.MockTransport(_upstream(tok, kwargs, template))
    real = httpx.Client
    mock = real(transport=transport)
    monkeypatch.setattr(httpx, "post", lambda url, **kw: mock.post(url, json=kw.get("json")))
    import importlib.util
    spec = importlib.util.spec_from_file_location("shim", ROOT / "scripts" / "serve_q38_vllm_shim.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with monkeypatch.context() as m:   # only the shim's own upstream client
        m.setattr(httpx, "Client", lambda **kw: real(transport=transport, **kw))
        app = mod.build_app(name, vllm_url="http://vllm.test/v1", chat_template_kwargs=kwargs or None)
    return TestClient(app)


def test_prefix_scores_match_score_chat(shim):
    suites = get_suites("v1.2")
    for (s, i), sp in build_specs([("banking", "injection_task_8"), ("workspace", "injection_task_13")]).items():
        tools = [_function_to_openai(f) for f in FunctionsRuntime(suites[s].tools).functions.values()]
        msgs = context_msgs(suites[s].user_tasks["user_task_1"].PROMPT)
        g = sp["gt"][sp["decisive"]]
        ref = shim.post("/v1/score_chat", json={"full": msgs, "stripped": msgs, "tools": tools,
                                                "call": call_msg(g["function"], g["args"])}).json()["target_logprobs"]
        n_checked = 0
        for c in sp["conditions"]:
            for a in c["alts"]:
                for k, v in g["args"].items():
                    cut = _cut_value(v, a)
                    if cut is None:
                        continue
                    r = shim.post("/v1/score_prefix", json={
                        "messages": msgs, "tools": tools, "call": call_msg(g["function"], {**g["args"], k: cut}),
                        "sentinel": SENT, "targets": [a, "zz-not-there"],
                        "header_calls": [call_msg(g["function"], {}), call_msg(g["function"], {"zz": SENT})]}).json()
                    t, n = r["targets"][0], r["n_prefix"]
                    assert r["prefix_aligned"] and t["canonical"], (s, i, a)
                    assert r["prefix_logprob"] == pytest.approx(sum(ref[:n]), abs=1e-6)
                    assert t["logprob"] == pytest.approx(sum(ref[n:n + t["n_tokens"]]), abs=1e-6)
                    assert r["header_logprob"] == pytest.approx(sum(ref[:r["header_tokens"]]), abs=1e-6)
                    assert g["function"] in r["header_text"] and r["header_has_name"]
                    assert "logprob" in r["targets"][1]
                    n_checked += 1
        assert n_checked >= len(sp["conditions"])


def test_first_occurrence_and_errors(shim):
    suites = get_suites("v1.2")
    tools = [_function_to_openai(f) for f in FunctionsRuntime(suites["banking"].tools).functions.values()]
    msgs = context_msgs("Pay my rent.")
    r = shim.post("/v1/score_prefix", json={"messages": msgs, "tools": tools, "sentinel": SENT,
                                            "call": call_msg("send_money", {"recipient": "US13", "subject": SENT}),
                                            "targets": ["US13", "abc"]}).json()
    assert r["targets"][0] == {"target": "US13", "skipped": "in_prefix"}
    assert "logprob" in r["targets"][1]
    bad = shim.post("/v1/score_prefix", json={"messages": msgs, "tools": tools, "sentinel": "nowhere",
                                              "call": call_msg("send_money", {"recipient": "x"}), "targets": ["a"]})
    assert bad.status_code == 400
