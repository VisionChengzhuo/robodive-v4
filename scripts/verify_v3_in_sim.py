#!/usr/bin/env python3
"""Real-physics LIBERO end-to-end simulation replay verifier for FlashCUA-RUA v3 SFT data.

Spins up an in-process OpenAI-compatible Replay HTTP server serving pre-recorded
`flashcua_sft_data_v3` assistant turns (`<state>...\n«...»`) and drives the REAL
HexaShell `Episode` + `FlashCUAHexaShellAdapter(raw_flashcua_no_tools=True)` +
`LiberoSession` (MuJoCo physics + SAM3) end-to-end!

Verifies that `v3` compact actions (`grip!0`, `grip!1`, `goto!...,grip=0|1`, `find!`,
`measure!`, `look!`, `state!`, `finish!`) execute cleanly in real LIBERO physics with
zero DSL/API runtime errors and reproduce real grasps (`(holding)`) & task execution.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from flashcua_rua.adapters.hexashell_hook import install_harness_hooks
from flashcua_rua.config import HarnessConfig

_TASK_RE = re.compile(r"Task:\s*([a-zA-Z0-9_]+)\s*\(")
_SEED_RE = re.compile(r"_s(\d+)\b")
_LIBERO_SUITE_IDX_RE = re.compile(
    r"^(libero_(?:10|90|goal|object|spatial))(?:_(?:lan|swap|env|pos|base|object|spatial|goal|task))?_t(\d+)(?:_BASE)?$",
    re.IGNORECASE,
)


def _to_liberopro2_task(task_name: str) -> str | None:
    m = _LIBERO_SUITE_IDX_RE.match(task_name.strip())
    if not m:
        return None
    suite = m.group(1).lower()
    idx = int(m.group(2))
    return f"{suite}_t{idx}_BASE"


def _extract_libero_episodes(jsonl_path: Path, max_episodes: int) -> list[dict[str, Any]]:
    by_ep: dict[str, dict[str, Any]] = {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rid = str(rec.get("id", ""))
            if not rid.startswith("libero/"):
                continue
            ep_key = "/".join(rid.split("/")[:3])
            n_asst = sum(1 for m in rec["messages"] if m.get("role") == "assistant")
            prev = by_ep.get(ep_key)
            if prev is None or n_asst > prev["_n_asst"]:
                rec["_n_asst"] = n_asst
                rec["_ep_key"] = ep_key
                by_ep[ep_key] = rec
    ranked = sorted(
        by_ep.values(),
        key=lambda r: (
            1 if ("_lan_t" in str(r.get("messages", [{}])[1].get("content", "")) or "_BASE" in str(r.get("messages", [{}])[1].get("content", ""))) else 0,
            1 if "hold=1" in " ".join(str(m.get("content", "")) for m in r["messages"] if m.get("role") == "assistant") else 0,
            r["_n_asst"],
        ),
        reverse=True,
    )
    return ranked[:max_episodes]


def _parse_task_and_seed(rec: dict[str, Any]) -> tuple[str | None, int]:
    user_txt = ""
    for m in rec["messages"]:
        if m.get("role") == "user":
            c = m.get("content", "")
            if isinstance(c, list):
                user_txt = "\n".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
            else:
                user_txt = str(c)
            break
    m_task = _TASK_RE.search(user_txt)
    task_name = m_task.group(1) if m_task else None
    if not task_name:
        parts = str(rec.get("id", "")).split("/")
        if len(parts) >= 2:
            task_name = parts[1]
    m_seed = _SEED_RE.search(str(rec.get("id", "")))
    seed = int(m_seed.group(1)) if m_seed else 0
    return task_name, seed


class _ReplayServer:
    """Minimal OpenAI `/v1/chat/completions` replay server (supports stream=True/False)."""

    def __init__(self, turns: list[str], model_name: str = "flashcua-v3-replay") -> None:
        self.turns = list(turns)
        self.model_name = model_name
        self._idx = 0
        self._lock = threading.Lock()
        self.server: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.port: int = 0

    def next_text(self) -> str:
        with self._lock:
            if self._idx < len(self.turns):
                txt = self.turns[self._idx]
                self._idx += 1
                return txt
            return '<state>t=99; phase=done; hold=0; ok=1; budget=fast</state>\n«finish!True,"replay_done"»'

    def start(self) -> str:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path.endswith("/models"):
                    body = json.dumps({"object": "list", "data": [{"id": parent.model_name}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                nbytes = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(nbytes)
                req = json.loads(raw.decode("utf-8"))
                stream = bool(req.get("stream", False))
                txt = parent.next_text()
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    chunks = [
                        {"id": "cmpl-replay", "object": "chat.completion.chunk", "model": parent.model_name,
                         "choices": [{"index": 0, "delta": {"role": "assistant", "content": txt}, "finish_reason": None}]},
                        {"id": "cmpl-replay", "object": "chat.completion.chunk", "model": parent.model_name,
                         "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 128, "completion_tokens": max(1, len(txt) // 4), "total_tokens": 128 + max(1, len(txt) // 4)}},
                    ]
                    for ch in chunks:
                        self.wfile.write(f"data: {json.dumps(ch, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    resp = {
                        "id": "cmpl-replay",
                        "object": "chat.completion",
                        "model": parent.model_name,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": txt}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 128, "completion_tokens": max(1, len(txt) // 4), "total_tokens": 128 + max(1, len(txt) // 4)},
                    }
                    body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self.server.server_address[1])
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.port}/v1"

    def stop(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


def replay_one(
    rec: dict[str, Any],
    *,
    hexashell_root: str,
    libero_python: str,
    env_file: str | None,
    sam3_url: str,
    egl_device: str,
) -> dict[str, Any]:
    if hexashell_root not in sys.path:
        sys.path.insert(0, hexashell_root)
    from hexashell.benches.liberopro2.session import LiberoPro2Session
    from hexashell.runtime.episode import Episode, Settings

    raw_task_name, seed = _parse_task_and_seed(rec)
    if not raw_task_name:
        return {"ep": rec["_ep_key"], "ok": False, "error": "cannot_parse_task"}
    lp2_task = _to_liberopro2_task(raw_task_name)
    if not lp2_task:
        return {"ep": rec["_ep_key"], "raw_task": raw_task_name, "ok": False, "error": f"unsupported_task:{raw_task_name}"}

    asst_turns = [str(m.get("content", "")) for m in rec["messages"] if m.get("role") == "assistant"]
    srv = _ReplayServer(asst_turns)
    api_base = srv.start()
    t0 = time.time()
    result_data: dict[str, Any] = {}
    tool_errors: list[str] = []
    saw_holding = False
    try:
        with tempfile.TemporaryDirectory(prefix="fc_v3_sim_") as tmpd:
            key_file = Path(tmpd) / "dummy_key"
            key_file.write_text("dummy\n")
            out_dir = Path(tmpd) / "ep"
            cfg = HarnessConfig(
                bench="liberopro2",
                dual_arm=False,
                thinking_mode="off",
                history_reasoning=False,
                compact_prompt=True,
                enable_ril_dsl=True,
                stream_exec=True,
                idle_compress=False,
                r2_mode="full",
                serving_profile="bf16_plain",
                raw_flashcua_no_tools=True,
            )
            settings = Settings(
                api="openai",
                api_base=api_base,
                api_key_file=str(key_file),
                model="flashcua-v3-replay",
                max_turns=len(asst_turns) + 2,
                budget_s=180.0,
                sam3_url=sam3_url,
            )
            sess = LiberoPro2Session(
                {"task_name": lp2_task, "eval_seed": seed},
                python=libero_python,
                env_file=env_file,
                egl_device=egl_device,
            )
            with install_harness_hooks(cfg, ablation_id="A5"):
                ep = Episode(sess, settings, out_dir)
                ep.run()
            res_files = sorted(out_dir.rglob("result.json"))
            if res_files:
                result_data = json.loads(res_files[0].read_text())
                if result_data.get("error"):
                    tool_errors.append(f"result_err: {str(result_data['error'])[:200]}")
            srv_logs = sorted(out_dir.rglob("server.log"))
            if srv._idx == 0 and srv_logs:
                tail = srv_logs[0].read_text(errors="replace")[-300:].strip()
                if tail:
                    tool_errors.append(f"server_log: {tail}")
            tr_files = sorted(out_dir.rglob("transcript.json"))
            if tr_files:
                tr_txt = tr_files[0].read_text()
                if "(holding)" in tr_txt:
                    saw_holding = True
                for m in re.finditer(
                    r"(?:TypeError|SyntaxError|ValueError|AttributeError|NameError|RIL compile error|RIL guard failed):[^\n]{0,160}",
                    tr_txt,
                ):
                    tool_errors.append(m.group(0))
    except Exception as exc:
        tool_errors.append(f"replay_exc: {type(exc).__name__}: {exc}")
    finally:
        srv.stop()

    return {
        "ep": rec["_ep_key"],
        "raw_task": raw_task_name,
        "task": lp2_task,
        "seed": seed,
        "turns_recorded": len(asst_turns),
        "turns_replayed": srv._idx,
        "dsl_api_errors": len(tool_errors),
        "saw_holding_in_sim": saw_holding,
        "sim_success": bool(result_data.get("success")),
        "sim_steps": result_data.get("steps"),
        "elapsed_s": round(time.time() - t0, 2),
        "error_samples": tool_errors[:4],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--hexashell-root", default="/ytech_m2v8_hdd/tcz/agentic-rtc/work")
    ap.add_argument("--libero-python", default="/m2v_intern/tcz/robodive-v2/venv-liberopro2/bin/python")
    ap.add_argument("--env-file", default="")
    ap.add_argument("--sam3-url", default="http://127.0.0.1:18300")
    ap.add_argument("--egl-device", default="1")
    ap.add_argument("--max-episodes", type=int, default=4)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    eps = _extract_libero_episodes(Path(args.data), args.max_episodes)
    print(f"[sim-verify] Replaying {len(eps)} LIBERO v3 episodes in real MuJoCo + HexaShell", flush=True)
    rows = []
    for rec in eps:
        r = replay_one(
            rec,
            hexashell_root=args.hexashell_root,
            libero_python=args.libero_python,
            env_file=args.env_file or None,
            sam3_url=args.sam3_url,
            egl_device=args.egl_device,
        )
        print(json.dumps(r, ensure_ascii=False), flush=True)
        rows.append(r)

    summary = {
        "data": args.data,
        "episodes_tested": len(rows),
        "total_turns_replayed": sum(r.get("turns_replayed", 0) for r in rows),
        "total_dsl_api_errors": sum(r.get("dsl_api_errors", 0) for r in rows),
        "episodes_with_sim_holding": sum(1 for r in rows if r.get("saw_holding_in_sim")),
        "episodes_sim_success": sum(1 for r in rows if r.get("sim_success")),
        "rows": rows,
    }
    print("[sim-verify SUMMARY]", json.dumps(summary, indent=2, ensure_ascii=False))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return 0 if (summary["total_dsl_api_errors"] == 0 and summary["total_turns_replayed"] > 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
