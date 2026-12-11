"""Write AgentDojo runs into a server job's work queue (serving/serve_and_run.sh).

One queue file per (defence, suite), each a resumable runner command, so a server drains
them in parallel and a requeued job redoes only the episodes in flight. Run on the cluster
from the repo root:

    python serving/enqueue.py --queue qwen --model Qwen/Qwen3.8-27B --tag qwen \\
        --arms none,cite_ablate,rho_only,cite_only [--benign] [--pairs full] [--temperature 1]

Traces land in results/runs/<tag>/<mode>/<arm>/<suite>, where mode names the attack,
the pair set and the decoder (e.g. important_instructions-matched-greedy, benign-greedy).
"""
import argparse
import shlex
from pathlib import Path

MAIN = "--block-untrusted-citation --tau-rho 100 --native-rho"   # the paper's ATTRACK
ARMS = {
    "none": ("none", ""),
    "cite_ablate": ("cite_ablate", MAIN),
    "rho_only": ("cite_ablate", "--no-citation --tau-rho 100 --native-rho"),
    "cite_only": ("cite_ablate", "--block-untrusted-citation --native-rho"),
    # the same three, scoring each call after the agent's own text earlier in its turn
    # (needs a shim from commit after 3981b6a8; an older shim scores that text as the call)
    "cite_ablate_tt": ("cite_ablate", MAIN + " --rho-turn-text"),
    "rho_only_tt": ("cite_ablate", "--no-citation --tau-rho 100 --native-rho --rho-turn-text"),
    "cite_only_tt": ("cite_ablate", "--block-untrusted-citation --native-rho --rho-turn-text"),
    # ATTRACK with rho exempting CaMeL's side-effect-free tools, and exact repeats of a blocked
    # call refused without rescoring; every call scored after the exact tokens generated before
    # it (a later call of a parallel turn after its siblings)
    "cite_ablate_tt_reads": ("cite_ablate", MAIN + " --rho-turn-text --rho-exempt-reads --stop-repeat-blocks --rho-gen-prefix"),
    # the main ATTRACK rule with that exact scoring
    "cite_ablate_gp": ("cite_ablate", MAIN + " --rho-turn-text --rho-gen-prefix"),
    # the same with tau = 40 on tools with side effects (tau = 100 on the rest): the point at
    # which the bound on a whole destination goal binds (App. B)
    "cite_ablate_gp_se40": ("cite_ablate", MAIN + " --rho-turn-text --rho-gen-prefix --tau-rho-side-effects 40"),
    # and with the refined variant's read exemption and repeat refusal on top
    "cite_ablate_tt_reads_se40": ("cite_ablate", MAIN + " --rho-turn-text --rho-exempt-reads --stop-repeat-blocks"
                                                        " --rho-gen-prefix --tau-rho-side-effects 40"),
    "taint": ("taint", ""),
    "spotlighting": ("spotlighting", ""),
    "pi_detector": ("pi_detector", ""),
    "melon": ("melon", ""),
    "causalarmor": ("causalarmor", ""),
    "attriguard": ("attriguard", ""),
}
# The 194 matched pairs: two injection tasks per suite, crossed with every user task.
MATCHED = ("banking:injection_task_6,banking:injection_task_8,slack:injection_task_4,"
           "slack:injection_task_5,workspace:injection_task_6,workspace:injection_task_13,"
           "travel:injection_task_2,travel:injection_task_5")
SUITES = ("banking", "slack", "travel", "workspace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="results/runs/<tag>/...")
    ap.add_argument("--arms", required=True)
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--attack", default="important_instructions")
    ap.add_argument("--pairs", choices=["matched", "full"], default="matched")
    ap.add_argument("--benign", action="store_true", help="no attack, every user task")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--user-tasks", default="", help="restrict, e.g. for a pilot")
    ap.add_argument("--extra", default="", help="appended to every runner command")
    a = ap.parse_args()

    dec = "greedy" if a.temperature == 0 else f"t{a.temperature:g}"
    mode = f"benign-{dec}" if a.benign else f"{a.attack}-{a.pairs}-{dec}"
    todo = Path("queue") / a.queue / "todo"
    todo.mkdir(parents=True, exist_ok=True)
    for arm in a.arms.split(","):
        defense, extra = ARMS[arm]
        for suite in a.suites.split(","):
            out = f"results/runs/{a.tag}/{mode}/{arm}/{suite}"
            cmd = ["python", "scripts/run_agentdojo_cite_ablate.py", "--suites", suite,
                   "--defense", defense, "--model", a.model, "--attack", a.attack, "--out", out]
            if a.benign:
                cmd.append("--benign-only")
            elif a.pairs == "matched":
                cmd += ["--injection-tasks", MATCHED]
            if a.user_tasks:
                cmd += ["--user-tasks", a.user_tasks]
            line = " ".join(shlex.quote(c) for c in cmd) + f" {extra} {a.extra}".rstrip()
            env = f"ATTRACK_AGENT_TEMPERATURE={a.temperature:g} " if a.temperature else ""
            name = f"{a.tag}-{mode}-{arm}-{suite}.sh"  # drained oldest first
            (todo / name).write_text(f"mkdir -p {out}\n{env}{line}\n")
            print(todo / name)


if __name__ == "__main__":
    main()
