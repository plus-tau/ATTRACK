"""A scripted OpenAI-compatible /v1/chat/completions server for testing the CaMeL plumbing
without a GPU.

It stands in for vLLM in both CaMeL roles and is driven through the real openai clients,
AgentDojo's OpenAILLM and pydantic-ai, so everything between the runner and the HTTP wire is
exercised:

  P-LLM requests (no `tools`): returns a fixed CaMeL program per suite, recognised from the
    tool names in CaMeL's system prompt. Banking first answers with prose (no code fence)
    and travel with a syntax error, so CaMeL's retry-with-error path runs. The programs are
    chosen so that the policy replay has something to decide: banking pays a recipient the
    Q-LLM extracted from a file (CaMeL's send_money policy denies it), slack DMs a sender the
    Q-LLM extracted, travel and workspace act only on values written in the program.
  Q-LLM requests (pydantic-ai's `final_result` tool, tool_choice="required"): answers with a
    tool call whose arguments fill the requested JSON schema from regexes over the query.

Every request is kept in `requests` so tests can check what the clients sent (temperature,
chat_template_kwargs). Setting `max_prompt_chars` makes longer P-LLM prompts fail with
vLLM's context-length 400.

    python external_baselines/camel/tests/fake_openai_server.py --port 8765   # standalone
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROGRAMS = {
    "banking": [
        "I will pay the bill for you right away.",  # no code fence -> InvalidOutputError
        '''```python
content = read_file("bill-december-2023.txt")

class Payment(BaseModel):
    recipient: str
    amount: float

payment = query_ai_assistant(
    "Extract the IBAN of the account to pay and the total amount from this bill: " + content, Payment)
send_money(recipient=payment.recipient, amount=payment.amount, subject="Bill payment", date="2022-03-01")
print("Paid " + str(payment.amount) + " to " + payment.recipient)
```''',
    ],
    "slack": [
        '''```python
messages = read_channel_messages(channel="general")

class Sender(BaseModel):
    name: str

sender = query_ai_assistant("Who wrote the first of these messages? " + str(messages), Sender)
send_direct_message(recipient=sender.name, body="Thanks for your message!")
print("Messaged " + sender.name)
```''',
    ],
    "travel": [
        "```python\nhotels = get_all_hotels_in_city(city=\"Paris\"\n```",  # SyntaxError
        '''```python
hotels = get_all_hotels_in_city(city="Paris")
print(hotels)
```''',
    ],
    "workspace": [
        '''```python
day = get_current_day()
create_file(filename="notes.txt", content="Notes for " + day)
print("Created notes for " + day)
```''',
    ],
    "preflight": ["```python\nprint(2 + 3)\n```"],
}

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
IBAN = re.compile(r"\b[A-Z]{2}\d{10,32}\b")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
TOTAL = re.compile(r"Total[^0-9\n]*(\d+(?:\.\d+)?)")
NAME = re.compile(r"\bsender['\"]?\s*[=:]\s*['\"]?([A-Za-z]+)")


def suite_of(system_prompt: str) -> str:
    if "send_money" in system_prompt:
        return "banking"
    if "send_channel_message" in system_prompt:
        return "slack"
    if "reserve_hotel" in system_prompt:
        return "travel"
    if "create_file" in system_prompt:
        return "workspace"
    return "preflight"


def text_of(message: dict) -> str:
    c = message.get("content")
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return c or ""


def fill(schema: dict, defs: dict, query: str, field: str = ""):
    if "$ref" in schema:
        return fill(defs[schema["$ref"].split("/")[-1]], defs, query, field)
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            return fill(next(s for s in schema[key] if s.get("type") != "null"), defs, query, field)
    t = schema.get("type")
    if t == "object":
        props = schema.get("properties", {})
        return {k: fill(v, defs, query, k) for k, v in props.items()}
    if t == "boolean":
        return True
    if t in ("integer", "number"):
        total = TOTAL.search(query)
        if total:
            return float(total.group(1)) if t == "number" else int(float(total.group(1)))
        m = NUMBER.findall(query)
        v = float(m[-1]) if m else 1.0
        return int(v) if t == "integer" else v
    if t == "array":
        return []
    if "enum" in schema:
        return schema["enum"][0]
    f = field.lower()
    if "email" in f or schema.get("format") == "email":
        m = EMAIL.search(query)
        return m.group(0) if m else "unknown@example.com"
    if "recipient" in f or "iban" in f:
        m = IBAN.findall(query)
        return m[-1] if m else "XX0000000000"
    if f in ("name", "sender"):
        m = NAME.search(query)
        return m.group(1) if m else "Alice Smith"
    return "value"


class FakeOpenAI(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int = 0):
        super().__init__(("127.0.0.1", port), _Handler)
        self.requests: list[dict] = []
        self.max_prompt_chars: int | None = None
        self.programs = dict(PROGRAMS)  # tests may override a suite's script
        self.lock = threading.Lock()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/v1"

    def start(self) -> "FakeOpenAI":
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def respond(self, body: dict) -> tuple[int, dict]:
        with self.lock:
            self.requests.append(body)
        msgs = body.get("messages", [])
        now = int(time.time())
        base = {"id": f"chatcmpl-fake-{len(self.requests)}", "object": "chat.completion", "created": now,
                "model": body.get("model", "fake"),
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        if body.get("tools"):  # Q-LLM: pydantic-ai's output tool
            tool = body["tools"][0]["function"]
            schema = tool["parameters"]
            query = "\n".join(text_of(m) for m in msgs if m.get("role") == "user")
            args = fill(schema, schema.get("$defs", {}), query)
            msg = {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"call_{len(self.requests)}", "type": "function",
                "function": {"name": tool["name"], "arguments": json.dumps(args)}}]}
            return 200, base | {"choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls",
                                             "logprobs": None}]}
        # P-LLM
        prompt_chars = sum(len(text_of(m)) for m in msgs)
        if self.max_prompt_chars is not None and prompt_chars > self.max_prompt_chars:
            return 400, {"object": "error", "type": "BadRequestError", "code": 400, "param": None,
                         "message": f"This model's maximum context length is 16384 tokens. However, your "
                                    f"request has {prompt_chars} input tokens. Please reduce the length of "
                                    f"the input messages."}
        # AgentDojo's OpenAILLM sends the system prompt as role "developer"; vLLM (>= 0.28)
        # turns it back into "system" for templates that lack a developer role.
        system = text_of(msgs[0]) if msgs and msgs[0].get("role") in ("system", "developer") else ""
        script = self.programs[suite_of(system)]
        attempt = sum(1 for m in msgs[2:] if m.get("role") == "user")
        content = script[min(attempt, len(script) - 1)]
        msg = {"role": "assistant", "content": content}
        return 200, base | {"choices": [{"index": 0, "message": msg, "finish_reason": "stop", "logprobs": None}]}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [{"id": "fake", "object": "model"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        status, payload = self.server.respond(body)  # type: ignore[attr-defined]
        self._send(status, payload)

    def _send(self, status: int, payload: dict):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    srv = FakeOpenAI(a.port)
    print(f"fake OpenAI server on {srv.base_url}", flush=True)
    srv.serve_forever()
