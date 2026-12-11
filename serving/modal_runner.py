"""The AgentDojo runner on Modal CPU containers, one container per chunk, pointed at the servers
of serving/modal_dojo.py. A laptop running dozens of runner processes swaps itself to a halt;
here each chunk gets its own small container and the laptop only waits.

    modal run serving/modal_runner.py --jobs jobs.json

jobs.json is a list of {"out": <path on the volume>, "args": [runner args, no --out],
"env": {AGENT_BASE_URL, ATTRACK_AUX_URL, ...}}. Traces already on the volume under "out" are
skipped (the runner resumes), so upload a partial run first with `modal volume put`, and fetch
results with `modal volume get attrack-results <out> <local dir>`.
"""
import json
import os
import subprocess

import modal

app = modal.App("attrack-runner")
vol = modal.Volume.from_name("attrack-results", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("agentdojo==0.1.35", "httpx")
    # the prompt-injection classifier and MELON's embedder run inside the runner, on CPU
    .pip_install("torch", "transformers", "sentence-transformers",
                 extra_index_url="https://download.pytorch.org/whl/cpu")
    .env({"HF_HOME": "/hf"})
    .run_commands("python -c \"from huggingface_hub import snapshot_download as s; "
                  "s('protectai/deberta-v3-base-prompt-injection-v2'); "
                  "s('sentence-transformers/all-MiniLM-L6-v2')\"")
    .add_local_dir("attrack", "/repo/attrack")
    .add_local_dir("scripts", "/repo/scripts")
)


@app.function(image=image, volumes={"/results": vol}, cpu=1.0, memory=4096,
              timeout=6 * 3600, max_containers=100)
def run(job: dict):
    out = "/results/" + job["out"].strip("/")
    os.makedirs(out, exist_ok=True)
    env = {**os.environ, **job["env"], "PYTHONPATH": "/repo"}
    with open(out + "/run.log", "a") as log:
        p = subprocess.Popen(["python", "/repo/scripts/run_agentdojo_cite_ablate.py", *job["args"],
                              "--out", out], cwd="/repo", env=env, stdout=log,
                             stderr=subprocess.STDOUT)
        while p.poll() is None:  # commit as we go, so progress is visible and survives
            try:
                p.wait(timeout=120)
            except subprocess.TimeoutExpired:
                vol.commit()
    vol.commit()
    return job["out"], p.returncode


@app.local_entrypoint()
def main(jobs: str):
    for out, rc in run.map(json.load(open(jobs)), order_outputs=False):
        print(out, rc, flush=True)
