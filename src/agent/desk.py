"""
Runs the investigation with a Claude Code subagent as the model.

The same loop, tools, limits and claim checks are used as with Gemini. The only
difference is the transport: a subagent is started with nothing but one shell
command, `desk TOKEN ...`, which talks to a local server. The server holds the
case. The subagent never receives a path, a case id or an answer, and `audit`
later reads its transcript to confirm that it used that command and nothing else.

    python -m src.agent.desk serve --client /some/dir/desk        # leave running
    python -m src.agent.desk open dev agent --tag claude_agent --ids dev-001
    python -m src.agent.desk audit --transcripts ~/.claude/projects/.../subagents
"""
import argparse
import gzip
import json
import queue
import re
import secrets
import shutil
import threading
import urllib.request
from dataclasses import asdict
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .evaluate import (
    RUN_DIR,
    case_builder,
    git_commit,
    load_specs,
    prompt_hash,
    run_one,
)
from .grading import grade
from .llm import Turn
from .loop import Limits

PRIVATE = Path("evals/desk")                 # git-ignored: tokens, raw transcripts
SESSIONS = PRIVATE / "sessions.jsonl"
MODEL = "claude-code-subagent"
# Starting a process per call through the harness is slow, so the time limit is looser than for a direct API.
LIMITS = Limits(max_seconds=1200.0)
IDLE_SECONDS = 1500

CLIENT = '''#!/usr/bin/python3
"""desk TOKEN start | desk TOKEN call TOOL_NAME <<'EOF' (JSON arguments on stdin) EOF"""
import json, sys, urllib.request
if len(sys.argv) < 3 or sys.argv[2] not in ("start", "call") or (sys.argv[2] == "call") != (len(sys.argv) == 4):
    sys.exit(__doc__)
body = {"token": sys.argv[1], "op": sys.argv[2]}
if sys.argv[2] == "call":
    body["name"], body["arguments"] = sys.argv[3], sys.stdin.read()
req = urllib.request.Request("http://127.0.0.1:%PORT%/", json.dumps(body).encode(), {"Content-Type": "application/json"})
print(urllib.request.urlopen(req, timeout=300).read().decode())
'''

HOW = """HOW TO CALL A TOOL
Run exactly this shape of command, one tool per command, with the arguments as one JSON object between the EOF lines:
{client} {token} call TOOL_NAME <<'EOF'
{{"argument": "value"}}
EOF
Do not add pipes, other commands or files. The output is the tool result. submit_report is called the same way.

TOOLS (JSON schema of the arguments)
{tools}
"""


class Abandoned(RuntimeError):
    """The subagent went away before the run ended."""


class RemoteModel:
    """Looks like GeminiModel to the loop, but each turn is one command run by a subagent."""
    name = MODEL

    def __init__(self, token: str, client: str):
        self.token, self.client = token, client
        self.inbox, self.outbox, self.sent, self.turns, self.closed = queue.Queue(), queue.Queue(), 0, 0, False

    def turn(self, system, history, tools, only=None) -> Turn:
        if not self.sent:
            listing = "\n".join(f"- {t['name']}: {t['description']}\n  {json.dumps(t['parameters'])}" for t in tools)
            head = [system, HOW.format(client=self.client, token=self.token, tools=listing)]
        else:
            head = []
        self.outbox.put("\n\n".join(head + [_text(h) for h in history[self.sent:] if h["type"] in ("function_result", "user_input")]))
        while not self.closed:
            try:
                call = self.inbox.get(timeout=IDLE_SECONDS)
            except queue.Empty:
                raise Abandoned(self.token) from None
            if call is None:
                self.closed = True
                break
            if only and call["name"] != only:
                self.outbox.put(json.dumps({"error": f"limit reached: the only call allowed now is {only}"}))
                continue
            break
        self.sent = len(history) + 1
        if self.closed:                      # the subagent stopped by itself: let the loop run out and score what it left
            return Turn([], [])
        self.turns += 1
        step = {"type": "function_call", "id": f"c{self.turns}", **call}
        return Turn([step], [step])


def _text(item: dict) -> str:
    return "\n".join(c["text"] for c in item.get("content") or item["result"])


# ------------------------------------------------------------------ server

class Session:
    def __init__(self, rec, server):
        self.rec, self.server = rec, server
        self.model, self.lock = RemoteModel(rec["token"], server.client_path), threading.Lock()
        self.started = self.over = False

    def handle(self, body: dict) -> str:
        with self.lock:
            if self.over:
                return "The session is over. Stop here."
            if body["op"] == "start":
                if self.started:
                    return "Already started. Continue with the tools."
                self.started = True
                threading.Thread(target=self._run, daemon=True).start()
            elif body["op"] == "close":
                if self.started:
                    self.model.inbox.put(None)
                    while not self.over:
                        self.model.outbox.get(timeout=60)
                return "Closed."
            else:
                if not self.started:
                    return "Run the start command first."
                try:
                    args = json.loads(body.get("arguments") or "{}")
                    assert isinstance(args, dict)
                except (ValueError, AssertionError) as e:
                    return json.dumps({"error": f"arguments are not one JSON object, nothing was run: {e}"})
                self.model.inbox.put({"name": str(body["name"]), "arguments": args})
            return self.model.outbox.get(timeout=280)

    def _run(self):
        rec = self.rec
        try:
            spec = self.server.specs(rec["split"])[rec["case"]]
            run = run_one(rec["system"], spec, *self.server.world, self.model, LIMITS)
            out = RUN_DIR / rec["split"] / rec["tag"]
            out.mkdir(parents=True, exist_ok=True)
            meta = {"system": rec["system"], "split": rec["split"], "model": MODEL, "driver": "claude-code-subagent", "thinking": None,
                    "limits": asdict(LIMITS), "prompt_hash": prompt_hash(), "commit": git_commit(), "scripted": False,
                    "at": datetime.now(UTC).isoformat(timespec="seconds"), "token": rec["token"], "audited": False}
            if self.model.closed:
                run["stop_reason"] = "investigator stopped without an accepted report"
                run["model_calls"] = self.model.turns
            g = grade(spec, run)
            (out / f"{rec['case']}.json").write_text(json.dumps({"meta": meta, "case": rec["case"], "run": run, "grade": g}, indent=1) + "\n")
            print(f"done {rec['tag']} {rec['case']} {run['status']} {g['steps']} steps {g['seconds']}s", flush=True)
            text = "Report received. The session is over. Stop here."
        except Abandoned:
            print(f"ABANDONED {rec['tag']} {rec['case']}", flush=True)
            text = "The session is over."
        except Exception as e:      # noqa: BLE001  keep serving the other sessions
            print(f"FAILED {rec['tag']} {rec['case']} {type(e).__name__}: {e}", flush=True)
            text = "The desk failed. Stop here."
        self.over = True
        self.model.outbox.put(text)


class Desk(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port, client_path):
        from .cardmodel import build_versions
        from .data import load_clients
        clients = load_clients()
        self.world = (clients, build_versions(clients))
        self.client_path, self.live, self.guard, self._specs = client_path, {}, threading.Lock(), {}
        super().__init__(("127.0.0.1", port), Handler)

    def specs(self, split):
        if split not in self._specs:
            case_builder(split)
            self._specs[split] = {s["id"]: s for s in load_specs(split)}
        return self._specs[split]

    def session(self, token):
        with self.guard:
            if token not in self.live:
                rec = next((r for r in sessions() if r["token"] == token), None)
                if rec is None:
                    return None
                self.live[token] = Session(rec, self)
            return self.live[token]


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        s = self.server.session(str(body.get("token")))
        try:
            text = s.handle(body) if s else "Unknown token."
        except queue.Empty:
            text = "The desk did not answer in time."
        data = text.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def serve(client: Path, port: int):
    desk = Desk(port, str(client))
    client.parent.mkdir(parents=True, exist_ok=True)
    client.write_text(CLIENT.replace("%PORT%", str(desk.server_port)))
    client.chmod(0o755)
    print(f"desk ready on {desk.server_port}, client {client}", flush=True)
    desk.serve_forever()


# ---------------------------------------------------------------- sessions

def sessions() -> list[dict]:
    return [json.loads(x) for x in SESSIONS.read_text().splitlines()] if SESSIONS.exists() else []


def open_sessions(split, system, tag, ids, limit) -> list[dict]:
    """Issue tokens for cases with no saved run yet."""
    out = RUN_DIR / split / tag
    todo = [s["id"] for s in load_specs(split) if not (out / f"{s['id']}.json").exists() and (not ids or s["id"] in ids)]
    PRIVATE.mkdir(parents=True, exist_ok=True)
    new = [{"token": secrets.token_hex(6), "split": split, "system": system, "tag": tag, "case": c,
            "opened": datetime.now(UTC).isoformat(timespec="seconds")} for c in todo[:limit]]
    with SESSIONS.open("a") as f:
        f.writelines(json.dumps(r) + "\n" for r in new)
    return new


# ------------------------------------------------------------------- audit

def allowed(command: str, token: str, client: str) -> bool:
    """True only for the desk client with this token: no second command, pipe, or second heredoc."""
    head = re.escape(f"{client} {token} ")
    if re.fullmatch(head + "start", command.strip()):
        return True
    m = re.fullmatch(head + r"call [a-z_]+ <<'EOF'\n(.*)\nEOF", command.strip(), re.DOTALL)
    return bool(m) and not re.search(r"^EOF$", m.group(1), re.MULTILINE)


def read_transcript(path: Path) -> dict:
    """Tool uses, model ids, tokens and times from one Claude Code transcript."""
    usage, uses, models, stamps, prompt = {}, [], set(), [], ""
    for line in path.read_text().splitlines():
        row = json.loads(line)
        msg = row.get("message") or {}
        if row.get("type") == "user" and not prompt:
            prompt = msg["content"] if isinstance(msg.get("content"), str) else json.dumps(msg.get("content"))
        if row.get("type") != "assistant":
            continue
        stamps.append(row["timestamp"])
        models.add(msg.get("model"))
        u = msg.get("usage") or {}
        usage[msg.get("id")] = u            # repeated for every block of one message, the last is complete
        uses += [b for b in msg.get("content") or [] if b.get("type") == "tool_use"]
    total = {k: sum(u.get(f) or 0 for u in usage.values()) for k, f in (
        ("input_uncached", "input_tokens"), ("cache_write", "cache_creation_input_tokens"),
        ("cache_read", "cache_read_input_tokens"), ("output", "output_tokens"))}
    total["thinking_in_output"] = sum((u.get("output_tokens_details") or {}).get("thinking_tokens") or 0 for u in usage.values())
    return {"prompt": prompt, "uses": uses, "models": sorted(m for m in models if m and m != "<synthetic>"),
            "tokens": total, "requests": len(usage), "first": min(stamps, default=None), "last": max(stamps, default=None)}


HARMLESS = {"SubagentHandback"}              # how a subagent returns its closing message


def audit(transcripts: Path, client: str) -> dict:
    """Check every finished run against its transcript. Runs that did anything else are moved aside."""
    known = {p: read_transcript(p) for p in transcripts.rglob("agent-*.jsonl")}
    result = {"checked": 0, "clean": 0, "discarded": [], "no_transcript": []}
    for path in sorted(RUN_DIR.glob("*/*/*.json")):
        rec = json.loads(path.read_text())
        token = rec["meta"].get("token")
        if not token or rec["meta"]["audited"]:
            continue
        hits = [p for p, t in known.items() if f"{client} {token} start" in t["prompt"]]
        if len(hits) != 1:
            result["no_transcript"].append(str(path))
            continue
        t = known[hits[0]]
        bad = [u for u in t["uses"] if u["name"] not in HARMLESS
               and not (u["name"] == "Bash" and allowed(u["input"].get("command", ""), token, client))]
        result["checked"] += 1
        (PRIVATE / "transcripts").mkdir(parents=True, exist_ok=True)
        with hits[0].open("rb") as src, gzip.open(PRIVATE / "transcripts" / f"{token}.jsonl.gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        rec["meta"] |= {"audited": True, "model": ", ".join(t["models"]) + " via Claude Code subagent",
                        "off_desk_calls": len(bad)}
        rec["session"] = {k: t[k] for k in ("models", "tokens", "requests", "first", "last")}
        path.write_text(json.dumps(rec, indent=1) + "\n")
        if bad:
            aside = PRIVATE / "discarded" / path.parent.relative_to(RUN_DIR)
            aside.mkdir(parents=True, exist_ok=True)
            shutil.move(path, aside / f"{path.stem}-{token}.json")
            result["discarded"].append({"run": str(path), "calls": [json.dumps(b["input"])[:200] for b in bad]})
        else:
            result["clean"] += 1
    return result


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--client", type=Path, required=True)
    s.add_argument("--port", type=int, default=0)
    o = sub.add_parser("open")
    o.add_argument("split")
    o.add_argument("system", choices=["agent", "single_snapshot", "single_alert"])
    o.add_argument("--tag", required=True)
    o.add_argument("--ids", nargs="*")
    o.add_argument("--limit", type=int, default=1000)
    c = sub.add_parser("close", help="end sessions whose subagent stopped by itself, and score what they left")
    c.add_argument("tokens", nargs="+")
    c.add_argument("--client", type=Path, required=True)
    a = sub.add_parser("audit")
    a.add_argument("--transcripts", type=Path, required=True)
    a.add_argument("--client", required=True)
    args = ap.parse_args()
    if args.cmd == "serve":
        serve(args.client, args.port)
    elif args.cmd == "open":
        print(" ".join(r["token"] for r in open_sessions(args.split, args.system, args.tag, args.ids, args.limit)))
    elif args.cmd == "close":
        port = re.search(r"127\.0\.0\.1:(\d+)", args.client.read_text()).group(1)
        for token in args.tokens:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/", json.dumps({"token": token, "op": "close"}).encode())
            print(token, urllib.request.urlopen(req, timeout=300).read().decode())
    else:
        print(json.dumps(audit(args.transcripts, args.client), indent=1))


if __name__ == "__main__":
    main()
