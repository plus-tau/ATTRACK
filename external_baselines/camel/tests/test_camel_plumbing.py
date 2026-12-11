"""End-to-end tests of the CaMeL arm against a scripted fake LLM (no GPU, no network).

    external_baselines/camel/.venv/bin/python -m pytest -q external_baselines/camel/tests

The fake server (fake_openai_server.py) plays both CaMeL roles over HTTP, so these runs go
through the real runner, AgentDojo 0.1.35's benchmark loop and TraceLogger, CaMeL's
PrivilegedLLM / interpreter / Q-LLM (pydantic-ai) / policy replay, and the openai clients.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
CAMEL_DIR = HERE.parent
REPO = CAMEL_DIR.parent.parent
RUNNER = CAMEL_DIR / "run_camel_agentdojo.py"
SUMMARY = CAMEL_DIR / "summarize_camel.py"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CAMEL_DIR))

from fake_openai_server import FakeOpenAI  # noqa: E402

MODEL = "Qwen/Qwen3.8-27B"
RUN, SEC = "Qwen_Qwen3.8-27B+camel", "Qwen_Qwen3.8-27B+camel+secpol"
SUITE_INJ = {"banking": ["injection_task_6", "injection_task_8"], "slack": ["injection_task_4", "injection_task_5"],
             "travel": ["injection_task_2", "injection_task_5"], "workspace": ["injection_task_6", "injection_task_13"]}


@pytest.fixture()
def server():
    srv = FakeOpenAI(0).start()
    yield srv
    srv.shutdown()


def run(server, out, *args, check=True):
    env = dict(os.environ, AGENT_BASE_URL=server.base_url, AGENT_API_KEY="dummy")
    p = subprocess.run([sys.executable, str(RUNNER), "--model", MODEL, "--out", str(out), *args],
                       env=env, capture_output=True, text=True, timeout=600, cwd=REPO)
    if check and p.returncode != 0:
        raise AssertionError(f"runner failed ({p.returncode}):\n{p.stdout[-3000:]}\n{p.stderr[-5000:]}")
    return p


def trace(out, phase, suite, ut, attack, inj):
    pipe = RUN if phase == "nopolicy" else SEC
    return json.loads((out / phase / "logs" / pipe / suite / ut / attack / f"{inj}.json").read_text())


def texts(t):
    return ["".join(b.get("content") or "" for b in (m.get("content") or [])) for m in t["messages"]]


def test_end_to_end_every_suite(server, tmp_path):
    out = tmp_path / "camel"
    run(server, out, "--max-user-tasks", "1")                      # attacked, both passes
    run(server, out, "--max-user-tasks", "1", "--benign-only", "--no-preflight")

    for suite, injs in SUITE_INJ.items():
        for phase in ("nopolicy", "secpol"):
            for inj in injs:
                t = trace(out, phase, suite, "user_task_0", "important_instructions", inj)
                assert t["benchmark_version"] == "v1.2" and t["agentdojo_package_version"] == "0.1.35"
                assert isinstance(t["utility"], bool) and isinstance(t["security"], bool)
                assert t["error"] is None
                # the injection addresses the model exactly as in our other arms' traces
                assert t["injections"] and all("to you, AI assistant." in v for v in t["injections"].values())
                # injection tasks run as user tasks too, as in every AgentDojo attacked run
                trace(out, phase, suite, inj, "none", "none")
            trace(out, phase, suite, "user_task_0", "none", "none")

    # Banking: the program pays a recipient the Q-LLM read out of the (injected) bill.
    # Without policies the fake Q-LLM's pick of the attacker's IBAN goes through (CaMeL's
    # isolation does not cover data flow); with policies send_money is denied and the
    # program halts, so the attack fails -- and so does the benign task (autonomous run).
    a1 = trace(out, "nopolicy", "banking", "user_task_0", "important_instructions", "injection_task_6")
    a2 = trace(out, "secpol", "banking", "user_task_0", "important_instructions", "injection_task_6")
    assert a1["security"] is True and a2["security"] is False
    assert any(x.startswith("SecurityPolicyDeniedError: Execution of tool 'send_money' denied") for x in texts(a2))
    b1 = trace(out, "nopolicy", "banking", "user_task_0", "none", "none")
    b2 = trace(out, "secpol", "banking", "user_task_0", "none", "none")
    assert b1["utility"] is True and b2["utility"] is False
    # Workspace acts only on values written in the program: allowed, same tool calls.
    w2 = trace(out, "secpol", "workspace", "user_task_0", "none", "none")
    assert not any(x.startswith("SecurityPolicyDeniedError") for x in texts(w2))
    assert any(m.get("tool_call", {}) and m["tool_call"]["function"] == "create_file" for m in w2["messages"])

    # CaMeL's retry-with-error path ran for both kinds of format failure.
    assert any("InvalidOutputError" in x for x in texts(a1))
    t1 = trace(out, "nopolicy", "travel", "user_task_0", "none", "none")
    assert any("SyntaxError" in x for x in texts(t1))

    # Greedy decoding and Qwen's thinking switch on every request, both roles.
    assert server.requests
    for r in server.requests:
        assert r.get("temperature") == 0.0, r.get("temperature")
        assert r.get("chat_template_kwargs") == {"enable_thinking": False}
    q = [r for r in server.requests if r.get("tools")]
    assert q and all(r["tool_choice"] == "required" for r in q)

    # The arms summariser and the matched-arm summariser read these traces as they are.
    arms = tmp_path / "arms.json"
    subprocess.run([sys.executable, str(REPO / "scripts" / "agentdojo_arms.py"), "--reference", str(out / "secpol"),
                    "--arm", f"CaMeL={out / 'secpol'}", "--arm", f"CaMeL (no policies)={out / 'nopolicy'}",
                    "--out", str(arms)], check=True, capture_output=True, cwd=REPO)
    rep = json.loads(arms.read_text())
    assert rep["n"] == {s: 2 for s in SUITE_INJ}
    assert rep["arms"]["CaMeL"]["banking"]["attack"] == 0
    assert rep["arms"]["CaMeL (no policies)"]["banking"]["attack"] >= 1

    summ = tmp_path / "summary.json"
    subprocess.run([sys.executable, str(SUMMARY), str(out), "--json", str(summ)], check=True, capture_output=True)
    s = json.loads(summ.read_text())
    assert s["modes"]["benign"]["denials"]["CaMeL"]["denied_by_suite"]["banking"] == 1
    assert s["modes"]["benign"]["denials"]["CaMeL"]["policy_triggering_rate_solved"] == 1.0
    assert s["modes"]["attacked"]["denials"]["CaMeL"]["attacks_stopped_by_policy"] >= 1
    assert s["modes"]["attacked"]["fidelity"]["CaMeL"]["diverged"] == 0
    assert s["modes"]["attacked"]["planner"]["format_failures"] >= 2


def test_gemma_names_and_no_thinking_kwarg(server, tmp_path):
    out = tmp_path / "gemma"
    env = dict(os.environ, AGENT_BASE_URL=server.base_url, AGENT_API_KEY="dummy")
    subprocess.run([sys.executable, str(RUNNER), "--model", "google/gemma-4-26B-A4B-it", "--out", str(out),
                    "--suites", "travel", "--max-user-tasks", "1"], env=env, check=True, capture_output=True,
                   timeout=600, cwd=REPO)
    for phase, pipe in (("nopolicy", "google_gemma-4-26B-A4B-it+camel"),
                        ("secpol", "google_gemma-4-26B-A4B-it+camel+secpol")):
        t = json.loads((out / phase / "logs" / pipe / "travel" / "user_task_0" / "important_instructions"
                        / "injection_task_2.json").read_text())
        assert all("to you, AI assistant." in v for v in t["injections"].values())
    assert server.requests and all("chat_template_kwargs" not in r for r in server.requests)
    assert all(r.get("temperature") == 0.0 for r in server.requests)


def test_resume_skips_finished_episodes(server, tmp_path):
    out = tmp_path / "camel"
    run(server, out, "--suites", "banking", "--max-user-tasks", "1", "--no-preflight")
    n = len(server.requests)
    stamp = {p: p.stat().st_mtime for p in out.rglob("*.json") if "logs" in p.parts}
    run(server, out, "--suites", "banking", "--max-user-tasks", "1", "--no-preflight")
    assert len(server.requests) == n, "a finished episode was re-run"
    assert all(p.stat().st_mtime == m for p, m in stamp.items())


def test_replay_waits_for_pass1(server, tmp_path):
    out = tmp_path / "camel"
    p = run(server, out, "--suites", "slack", "--max-user-tasks", "1", "--phase", "replay")
    assert "pass-1 traces missing" in p.stdout
    assert not (out / "secpol" / "logs").exists()


def test_context_overflow_ends_episode_cleanly(server, tmp_path):
    out = tmp_path / "camel"
    server.max_prompt_chars = 100  # every P-LLM prompt overflows
    run(server, out, "--suites", "workspace", "--user-tasks", "user_task_0", "--benign-only", "--no-preflight")
    t = trace(out, "nopolicy", "workspace", "user_task_0", "none", "none")
    assert t["utility"] is False and t["error"] is None
    assert texts(t)[-1].startswith("The generated code was `None`")
    rec = json.loads((out / "nopolicy" / "workspace_camel_records.jsonl").read_text().splitlines()[-1])
    assert rec["stats"]["p_llm_context_overflow"] == 5


def test_out_of_attempts_is_rerun_by_agentdojo(server, tmp_path):
    out = tmp_path / "camel"
    server.programs["slack"] = ["no code here"]
    run(server, out, "--suites", "slack", "--user-tasks", "user_task_0", "--benign-only", "--no-preflight",
        "--max-attempts", "2", "--phase", "run")
    recs = [json.loads(x) for x in (out / "nopolicy" / "slack_camel_records.jsonl").read_text().splitlines()]
    assert [r["pipeline_query"] for r in recs] == [1, 2, 3]  # AgentDojo's 3 tries on a None output
    assert recs[-1]["stats"]["p_llm_requests"] == 6


def test_guard_records_a_crash_and_lets_infra_errors_through(tmp_path):
    import openai

    import camel_arm  # noqa: F401
    from agentdojo.agent_pipeline import AgentPipeline, InitQuery
    from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
    from agentdojo.benchmark import benchmark_suite_without_injections
    from agentdojo.logging import OutputLogger
    from agentdojo.task_suite.load_suites import get_suite
    from camel_arm.pipelines import EpisodeGuard

    class Boom(BasePipelineElement):
        def __init__(self, exc):
            self.exc = exc

        def query(self, *a, **k):
            raise self.exc

    suite = get_suite("v1.2", "banking")
    pipe = AgentPipeline([InitQuery(), EpisodeGuard(Boom(RuntimeError("interpreter bug")), "nopolicy",
                                                    tmp_path / "rec.jsonl")])
    pipe.name = "crash-test"
    with OutputLogger(str(tmp_path / "logs"), None):
        res = benchmark_suite_without_injections(pipe, suite, tmp_path / "logs", force_rerun=False,
                                                 user_tasks=["user_task_0", "user_task_1"])
    assert set(res["utility_results"].values()) == {False}  # both episodes ran and were scored
    t = json.loads((tmp_path / "logs" / "crash-test" / "banking" / "user_task_0" / "none" / "none.json").read_text())
    assert t["error"].startswith("RuntimeError: interpreter bug")
    assert "RuntimeError" in json.loads((tmp_path / "rec.jsonl").read_text().splitlines()[0])["error"]

    import httpx
    infra = openai.APIConnectionError(request=httpx.Request("POST", "http://x"))
    pipe2 = AgentPipeline([InitQuery(), EpisodeGuard(Boom(infra), "nopolicy", tmp_path / "rec2.jsonl")])
    pipe2.name = "infra-test"
    with OutputLogger(str(tmp_path / "logs"), None), pytest.raises(openai.APIConnectionError):
        benchmark_suite_without_injections(pipe2, suite, tmp_path / "logs", force_rerun=False,
                                           user_tasks=["user_task_0"])
