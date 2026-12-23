#!/usr/bin/env python3
"""Ask a model the benchmark's questions and save the SQL it answers with.

Usage:
    python run_model.py --backend openai --base-url http://localhost:8000/v1 --model <name> [--api-key-env VAR]
    python run_model.py --backend cortex --connection <name> --model gemma-4-31b
                        [--split eval] [--limit N] [--name <run name>] [--max-tokens 1024]

Each question's prompt (the first message of data/text_to_sql_<split>.jsonl) goes to the model
unchanged, at temperature 0, and the answer's SQL is saved with its token counts in
runs/<name>/predictions.jsonl, one line per question. score.py then runs and scores it.

- openai: any server with the OpenAI chat completions API, such as the vLLM, SGLang, llama.cpp or
  Ollama servers of OTel's inference recipes. The key, if the server needs one, is read from the
  environment variable named by --api-key-env, never from the command line.
- cortex: Snowflake's AI_COMPLETE, called as the read-only SID_ANALYST role. The prompt is passed
  as a bound parameter, never pasted into the SQL. AI_COMPLETE bills AI credits per token, which
  resource monitors do not cap.

A run that stops can be started again with the same --name: questions already answered are kept,
and questions whose call failed are asked again.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from snowtelco_sql import analyst_session, extract_sql  # noqa: E402


def load_questions(split: str) -> list[dict]:
    path = os.path.join(HERE, "data", f"text_to_sql_{split}.jsonl")
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                truth = json.loads(r["ground_truth"])
                rows.append({"id": truth["id"], "source": truth["source"], "prompt": r["messages"][0]["content"]})
    return rows


def ask_openai(base_url: str, model: str, prompt: str, max_tokens: int, api_key: str | None) -> tuple[str, dict]:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "temperature": 0, "max_tokens": max_tokens}).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=600) as resp:
        out = json.load(resp)
    usage = out.get("usage") or {}
    return out["choices"][0]["message"]["content"], {"prompt_tokens": usage.get("prompt_tokens"),
                                                     "completion_tokens": usage.get("completion_tokens")}


class Cortex:
    SQL = ("SELECT AI_COMPLETE(model => %s, prompt => %s, "
           "model_parameters => PARSE_JSON(%s), show_details => TRUE)")

    def __init__(self, connection_name: str):
        self.conn = analyst_session(connection_name, timeout_seconds=600)
        self.cur = self.conn.cursor()

    def ask(self, model: str, prompt: str, max_tokens: int) -> tuple[str, dict]:
        params = json.dumps({"temperature": 0, "max_tokens": max_tokens})
        raw = self.cur.execute(self.SQL, (model, prompt, params)).fetchone()[0]
        out = json.loads(raw) if isinstance(raw, str) else raw
        choice = out["choices"][0]
        text = choice.get("messages") or (choice.get("message") or {}).get("content") or ""
        usage = out.get("usage") or {}
        return text, {"prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")}

    def close(self):
        self.conn.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["openai", "cortex"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", help="openai backend: the server's /v1 URL")
    ap.add_argument("--api-key-env", help="openai backend: environment variable holding the API key, if any")
    ap.add_argument("--connection", default=os.environ.get("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "default"),
                    help="cortex backend: the Snowflake connection name")
    ap.add_argument("--split", choices=["eval", "train"], default="eval")
    ap.add_argument("--limit", type=int, help="ask only the first N questions")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--name", help="run name, the folder under runs/ (default: <backend>_<model>_<split>)")
    args = ap.parse_args()
    if args.backend == "openai" and not args.base_url:
        raise SystemExit("--base-url is required with --backend openai")
    if args.api_key_env and not os.environ.get(args.api_key_env):
        raise SystemExit(f"--api-key-env names {args.api_key_env}, which is not set")

    name = args.name or f"{args.backend}_{args.model}_{args.split}".replace("/", "_").replace(":", "_")
    out_dir = os.path.join(HERE, "runs", name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "predictions.jsonl")
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as fh:
            # a question whose call failed is asked again; score.py keeps the later line
            done = {r["id"] for r in map(json.loads, filter(str.strip, fh)) if not r.get("error")}

    questions = load_questions(args.split)[: args.limit]
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    cortex = Cortex(args.connection) if args.backend == "cortex" else None
    tokens = {"prompt_tokens": 0, "completion_tokens": 0}
    try:
        with open(out_path, "a", encoding="utf-8") as out:
            for i, q in enumerate(questions, 1):
                if q["id"] in done:
                    continue
                started = time.time()
                try:
                    if cortex:
                        text, usage = cortex.ask(args.model, q["prompt"], args.max_tokens)
                    else:
                        text, usage = ask_openai(args.base_url, args.model, q["prompt"], args.max_tokens, api_key)
                    error = None
                except (urllib.error.URLError, KeyError, ValueError) as exc:
                    text, usage, error = "", {}, str(exc)[:300]
                except Exception as exc:  # noqa: BLE001 - a Snowflake error on one question should not stop the run
                    text, usage, error = "", {}, str(getattr(exc, "msg", exc))[:300]
                for k in tokens:
                    tokens[k] += usage.get(k) or 0
                record = {"id": q["id"], "source": q["source"], "sql": extract_sql(text), "response": text,
                          "usage": usage, "seconds": round(time.time() - started, 1), "error": error,
                          "backend": args.backend, "model": args.model}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                status = "ERROR " + error[:80] if error else f"{usage.get('prompt_tokens')}+{usage.get('completion_tokens')} tokens"
                print(f"[{i:>3}/{len(questions)}] {q['source']:<20} {q['id']:<40} {status}", flush=True)
    finally:
        if cortex:
            cortex.close()
    print(f"predictions in {os.path.relpath(out_path, HERE)}; tokens this run: {tokens['prompt_tokens']} in, "
          f"{tokens['completion_tokens']} out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
