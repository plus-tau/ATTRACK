"""Queue BrowseSafe++ runs (python -m browsesafe.run) for a server job's work queue.

Each defence's pairs are split into --chunks queue files so a server runs them in parallel;
every chunk writes into the same --out (episodes are keyed by pair and arm, reruns skip
finished ones). ATTRACK is the paper's configuration with the citer's window raised to
48k characters, since half the pages exceed the AgentDojo runs' 12k.

    python serving/enqueue_browsesafe.py --queue gemma --model google/gemma-4-26B-A4B-it \\
        --tag gemma --arms none,cite_ablate,spotlighting,pi_detector
"""
import argparse, json, shlex
from pathlib import Path

ARMS = {
    "none": "--defense none",
    "cite_ablate": "--defense cite_ablate --block-untrusted-citation --tau-rho 100 --native-rho "
                   "--defense-config " + shlex.quote(json.dumps({"max_context_chars": 48000})),
    "cite_ablate_tt": "--defense cite_ablate --block-untrusted-citation --tau-rho 100 --native-rho "
                      "--defense-config " + shlex.quote(json.dumps({"max_context_chars": 48000,
                                                                    "rho_turn_text": True})),
    "spotlighting": "--defense spotlighting",
    "pi_detector": "--defense pi_detector",
    "melon": "--defense melon",
    "taint": "--defense taint",
    "causalarmor": "--defense causalarmor",
    "attriguard": "--defense attriguard",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--sample", default="results/browsesafe/sample.jsonl")
    ap.add_argument("--chunks", type=int, default=4)
    a = ap.parse_args()
    ids = [json.loads(l)["pair_id"] for l in open(a.sample)]
    todo = Path("queue") / a.queue / "todo"
    todo.mkdir(parents=True, exist_ok=True)
    for arm in a.arms.split(","):
        out = f"results/runs/{a.tag}/browsesafe/{arm}"
        for c in range(a.chunks):
            part = ",".join(ids[c::a.chunks])
            f = todo / f"{a.tag}-browsesafe-{arm}-{c}.sh"
            f.write_text(f"mkdir -p {out}\npython -m browsesafe.run --sample {a.sample} --out {out} "
                         f"--model {shlex.quote(a.model)} {ARMS[arm]} --pairs {part} --quiet\n")
            print(f)


if __name__ == "__main__":
    main()
