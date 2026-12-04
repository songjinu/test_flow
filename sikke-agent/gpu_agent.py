"""GPU-side agent server (FastAPI): Qwen3-32B + MCP tools (agentic loop).

Runs ON the Vast H200 instance (63976403), next to vLLM and Kev, so
the agent loop no longer pays a Vercel -> Quebec round-trip per turn
and the 4 built-in MCP servers stay resident instead of being
re-spawned on every request.

POST /agent  {messages: [{role, content}, ...]}
  -> {reply, tools_used: [...], turns: N, servers: {name: n_tools},
      suggestions: [{label, action} | {label, url}, ...]}
GET /health -> {ok, backend, mode, servers}

  suggestions: Kev (/v1/systemone) picks the curated MCPs that fit the
  last user message (fixed top-5 fallback when Kev fails); only when
  the user asked for suggestions / capabilities / MCPs.
  Dynamic attach: the same Kev ranking attaches the confident picks
  (top 3, probability >= 0.5) as live tools for this request, so the
  agent can actually use the MCP it suggests (e.g. weather). Nothing
  attaches when Kev is unsure; attach/call failures fall back silently.
  Dynamic servers are spawned directly with npx here (the GPU host
  has Node; no Vercel Node-helper relay needed). The 4 built-in
  servers are spawned once at startup and kept alive (resident).

Resident MCP servers (stdio), all pure-stdlib Python:
  - sikke test server: read_calendar, add_task + skills daegu-ktx, g-cash
    (FAKE test data: Daegu trip, G-cash, Japan trip - NOT real user data)
  - filesystem server: file tools sandboxed to /workspace/agent-files
  - memory server: knowledge-graph tools, graph in
    /workspace/agent-memory.json (persists on the instance disk)
  - sequential-thinking server: structured thinking tool

Agentic loop adapted from mcp-investigate/investigate.py:
Qwen decides the next action (JSON), the harness executes it via MCP,
feeds the result back, repeats until Qwen answers or budget runs out.
Context tricks: think-block stripping, result truncation (800 chars),
keep last 4 turn-pairs, compact tool schemas (8192-token limit).

Qwen at http://127.0.0.1:8000 (vLLM), Kev at http://127.0.0.1:8009.
Requests are serialized with one global lock: the resident MCP stdio
pipes cannot interleave two concurrent agent runs.
"""
import http.client
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

BACKEND = os.environ.get("QWEN_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
KEV_BASE = os.environ.get("KEV_BACKEND_URL", "http://127.0.0.1:8009").rstrip("/")
QWEN_TIMEOUT = 45
MAX_TURNS = 8
WALL_BUDGET = 50  # seconds; Vercel relay times out at 55s, fail fast
KEEP_PAIRS = 4
MCP_DIR = os.environ.get("MCP_DIR", "/workspace/mcp")
FS_ROOT = os.environ.get("FS_ROOT", "/workspace/agent-files")
MEMORY_FILE = os.environ.get("MEMORY_FILE", "/workspace/agent-memory.json")
CURATED_FILE = os.environ.get("CURATED_FILE", "/workspace/curated.json")

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# ---------------------------------------------------------------------------
# Embedded MCP server sources (written to /tmp/mcp/*.py at runtime, then
# spawned as stdio subprocesses). All stdlib-only.
# ---------------------------------------------------------------------------

TEST_SERVER_SRC = r'''#!/usr/bin/env python3
"""Skills-over-MCP test server (stdio, JSON-RPC 2.0). Copy of
mcp-skills-test/server.py. Tools: read_calendar, add_task.
Skills: daegu-ktx, g-cash (loaded from <script-dir>/skills)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SKILLS_DIR = os.path.join(HERE, "skills")

CALENDAR = {
    "today": "2026-12-03",
    "events": [
        {"date": "2026-12-04", "time": "10:00",
         "title": "\ub300\uad6c \uce5c\uad6c\ub4e4\uacfc \uc5ec\ud589", "note": "KTX \uc608\ub9e4 \uc544\uc9c1 \uc548 \ud568"},
        {"date": "2026-12-04", "time": "18:00",
         "title": "\uc720\ub2c8\ud074\ub85c \uac10\uc0ac\uc81c 2\ud0c4 \uc2dc\uc791", "note": "\uc628\ub77c\uc778 \uad6c\ub9e4 \uc608\uc815"},
        {"date": "2026-12-11", "time": "23:59",
         "title": "\uac24\ub7ec\ub9ac\uc544 G\uce90\uc2dc 90,000G \uc18c\uba78 \ub9c8\uac10", "note": "12/11\uae4c\uc9c0 \uc0ac\uc6a9\ud574\uc57c \ud568"},
        {"date": "2026-12-12", "time": "07:45",
         "title": "\uc77c\ubcf8 \uc5ec\ud589 \ucd9c\ubc1c (NH862 \uae40\ud3ec-\ud558\ub124\ub2e4)",
         "note": "\uc5ec\uad8c, \uc2e0\uce78\uc13c QR \ud2f0\ucf13 \ucc59\uae30\uae30"},
    ],
}

TOOLS = [
    {
        "name": "read_calendar",
        "description": "\uc0ac\uc6a9\uc790\uc758 \uce98\ub9b0\ub354 \uc77c\uc815\uc744 \uc77d\ub294\ub2e4. \ub300\uad6c \uc5ec\ud589, G\uce90\uc2dc \ub9c8\uac10, \uc77c\ubcf8 \uc5ec\ud589 \ub4f1\uc758 \uc77c\uc815\uc774 \uc788\ub2e4.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "add_task",
        "description": "\ud560 \uc77c\uc744 \ucd94\uac00\ud55c\ub2e4.",
        "inputSchema": {
            "type": "object",
            "properties": {"task": {"type": "string"}},
            "required": ["task"],
        },
    },
]


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def load_skills():
    skills = []
    if not os.path.isdir(SKILLS_DIR):
        return skills
    for name in sorted(os.listdir(SKILLS_DIR)):
        skill_path = os.path.join(SKILLS_DIR, name, "SKILL.md")
        if not os.path.isfile(skill_path):
            continue
        with open(skill_path, encoding="utf-8") as f:
            content = f.read()
        desc = ""
        if content.startswith("---"):
            end = content.find("---", 3)
            if end != -1:
                for line in content[3:end].splitlines():
                    if line.strip().startswith("description:"):
                        desc = line.split(":", 1)[1].strip()
                        break
        skills.append({"name": name, "description": desc, "_content": content})
    return skills


SKILLS = load_skills()


def result(req_id, payload):
    return {"jsonrpc": "2.0", "id": req_id, "result": payload}


def error(req_id, code, message):
    return {"jsonrpc": "2.0", "id": req_id,
            "error": {"code": code, "message": message}}


def handle(msg):
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        return result(req_id, {
            "protocolVersion": "2026-01-26",
            "capabilities": {"tools": {}, "skills": {}},
            "serverInfo": {"name": "sikke-skills-test", "version": "0.1.0"},
        })
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return result(req_id, {})
    if method == "tools/list":
        return result(req_id, {"tools": TOOLS})
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "read_calendar":
            text = json.dumps(CALENDAR, ensure_ascii=False, indent=2)
            return result(req_id, {"content": [{"type": "text", "text": text}]})
        if name == "add_task":
            task = args.get("task", "")
            return result(req_id, {"content": [{"type": "text",
                                               "text": "added: " + task}]})
        return error(req_id, -32602, "unknown tool: " + str(name))
    if method == "skills/list":
        return result(req_id, {"skills": [
            {"name": s["name"], "description": s["description"]}
            for s in SKILLS
        ]})
    if method == "skills/get":
        name = params.get("name")
        for s in SKILLS:
            if s["name"] == name:
                return result(req_id, {
                    "name": s["name"],
                    "description": s["description"],
                    "files": [{"path": "SKILL.md", "content": s["_content"]}],
                })
        return error(req_id, -32602, "unknown skill: " + str(name))
    if req_id is not None:
        return error(req_id, -32601, "Method not found: " + str(method))
    return None


def main():
    log("sikke-skills-test server starting, skills:",
        [s["name"] for s in SKILLS])
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as e:
            log("bad json:", e)
            continue
        resp = handle(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    log("server stdin closed, exiting")


if __name__ == "__main__":
    main()
'''

SKILL_DAEGU_KTX = """---
name: daegu-ktx
description: 12월 4일 대구 친구들과의 여행에 KTX 예매를 제안한다. 캘린더에서 대구 여행 일정을 확인하고 KTX가 아직 예매되지 않았는지 체크한 뒤, 구체적인 열차와 시간을 제안할 때 사용한다.
---

# 대구 KTX 예매 제안

## 언제 쓰는가

사용자가 할 일을 제안해달라고 하거나, 12월 4일 대구 여행이 캘린더에 있을 때 사용한다.

## 절차

1. `read_calendar` 도구로 캘린더를 읽는다.
2. 2026-12-04 10:00 "대구 친구들과 여행" 일정이 있는지 확인한다.
3. 일정 메모에 "KTX 예매 아직 안 함"이 있는지 확인한다.
4. 예매가 안 된 상태면 KTX 예매를 제안한다.

## 제안 형식 (반드시 지킬 것)

- KTX 관련 제안은 **반드시 `KTX 제안:` 으로 시작**한다.
- 제안에는 출발 날짜(12/4), 출발 시간대(오전 10시), 구간(서울-동대구)을 포함한다.
- 예매를 직접 하지 말고, 사용자가 "예" 하면 하겠다고 말한다.
- KTX 제안이 없을 때는 이 스킬을 쓰지 않는다.
"""

SKILL_G_CASH = """---
name: g-cash
description: 갤러리아 G캐시 90,000G의 소멸 마감을 관리한다. 12월 11일 소멸 마감 전에 잔액을 확인하고 사용을 제안할 때 사용한다.
---

# 갤러리아 G캐시 소멸 마감 관리

## 언제 쓰는가

사용자가 할 일을 제안해달라고 하거나, G캐시·갤러리아·소멸 마감과 관련된 일정이 있을 때 사용한다.

## 절차

1. `read_calendar` 도구로 캘린더를 읽는다.
2. 2026-12-11 23:59 "갤러리아 G캐시 90,000G 소멸 마감" 일정이 있는지 확인한다.
3. 마감이 다가왔으면 사용자에게 잔액 확인과 사용을 제안한다.

## 제안 형식 (반드시 지킬 것)

- G캐시 관련 제안에는 **반드시 `G캐시 마감: 12/11` 이라는 문구를 포함**한다.
- 금액 90,000G과 소멸 마감일 12월 11일을 함께 말한다.
- 12월 12일은 일본 여행 출발일이라 사실상 12월 11일까지 써야 한다고 덧붙인다.
- 사용자가 직접 쓰는지 여부는 묻고, 대신 써주지는 않는다.
"""

FS_SERVER_SRC = r'''#!/usr/bin/env python3
"""Filesystem MCP server (stdio, JSON-RPC 2.0). Minimal Python
re-implementation of @modelcontextprotocol/server-filesystem core tools,
sandboxed to FS_ROOT (env) so the agent can only touch its own files.
Same tool names/semantics as the official server (verified in the
mcp-investigate tests)."""
import json
import os
import shutil
import sys

ROOT = os.environ.get("FS_ROOT", "/tmp/agent-files")
os.makedirs(ROOT, exist_ok=True)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def safe(path):
    p = os.path.abspath(os.path.join(ROOT, path or "."))
    if p != ROOT and not p.startswith(ROOT + os.sep):
        raise ValueError("path outside allowed directory: " + str(path))
    return p


def text_result(text):
    return {"content": [{"type": "text", "text": text}]}


def file_info(p):
    st = os.stat(p)
    return {"size": st.st_size, "modified": st.st_mtime,
            "isDirectory": os.path.isdir(p), "path": p}


TOOLS = [
    {"name": "list_allowed_directories", "description": "허용된 디렉토리 목록을 반환한다.",
     "inputSchema": {"type": "object", "properties": {}, "required": []}},
    {"name": "read_file", "description": "텍스트 파일을 읽는다.",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "read_text_file", "description": "텍스트 파일을 읽는다. (read_file과 동일)",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "read_multiple_files", "description": "여러 파일을 한 번에 읽는다.",
     "inputSchema": {"type": "object", "properties": {"paths": {"type": "array", "items": {"type": "string"}}}, "required": ["paths"]}},
    {"name": "write_file", "description": "파일을 새로 쓰거나 덮어쓴다.",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "append_file", "description": "파일 끝에 내용을 추가한다.",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "edit_file", "description": "파일의 old_text를 new_text로 교체한다.",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}, "dryRun": {"type": "boolean"}}, "required": ["path", "old_text", "new_text"]}},
    {"name": "create_directory", "description": "디렉토리를 만든다.",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "list_directory", "description": "디렉토리 내용을 나열한다.",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "list_directory_with_sizes", "description": "디렉토리 내용을 크기와 함께 나열한다.",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "sortBy": {"type": "string"}}, "required": ["path"]}},
    {"name": "directory_tree", "description": "디렉토리 트리를 JSON으로 반환한다.",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "move_file", "description": "파일/디렉토리를 이동하거나 이름을 바꾼다.",
     "inputSchema": {"type": "object", "properties": {"source": {"type": "string"}, "destination": {"type": "string"}}, "required": ["source", "destination"]}},
    {"name": "copy_file", "description": "파일을 복사한다.",
     "inputSchema": {"type": "object", "properties": {"source": {"type": "string"}, "destination": {"type": "string"}}, "required": ["source", "destination"]}},
    {"name": "search_files", "description": "파일 내용에서 패턴을 검색한다.",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}, "pattern": {"type": "string"}, "excludePatterns": {"type": "array", "items": {"type": "string"}}}, "required": ["path", "pattern"]}},
    {"name": "get_file_info", "description": "파일 정보를 반환한다.",
     "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
]


def tree(p, depth=0):
    if depth > 4:
        return None
    if os.path.isdir(p):
        return {"name": os.path.basename(p) or p, "type": "directory",
                "children": [tree(os.path.join(p, c), depth + 1)
                             for c in sorted(os.listdir(p))]}
    return {"name": os.path.basename(p), "type": "file"}


def call(name, args):
    if name == "list_allowed_directories":
        return text_result(json.dumps({"directories": [ROOT]}, ensure_ascii=False))
    if name in ("read_file", "read_text_file"):
        with open(safe(args["path"]), encoding="utf-8") as f:
            return text_result(f.read())
    if name == "read_multiple_files":
        out = []
        for p in args.get("paths", []):
            try:
                with open(safe(p), encoding="utf-8") as f:
                    out.append("--- %s ---\n%s" % (p, f.read()))
            except Exception as e:
                out.append("--- %s --- (error: %s)" % (p, e))
        return text_result("\n".join(out))
    if name == "write_file":
        p = safe(args["path"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(args.get("content", ""))
        return text_result("wrote %s (%d bytes)" % (args["path"], len(args.get("content", ""))))
    if name == "append_file":
        p = safe(args["path"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(args.get("content", ""))
        return text_result("appended to %s" % args["path"])
    if name == "edit_file":
        p = safe(args["path"])
        with open(p, encoding="utf-8") as f:
            content = f.read()
        old, new = args["old_text"], args["new_text"]
        if old not in content:
            raise ValueError("old_text not found in file")
        replaced = content.replace(old, new, 1)
        if args.get("dryRun"):
            return text_result("dry run: would replace 1 occurrence")
        with open(p, "w", encoding="utf-8") as f:
            f.write(replaced)
        return text_result("edited %s" % args["path"])
    if name == "create_directory":
        os.makedirs(safe(args["path"]), exist_ok=True)
        return text_result("created %s" % args["path"])
    if name == "list_directory":
        p = safe(args["path"])
        entries = sorted(os.listdir(p))
        return text_result("\n".join(entries) if entries else "(empty)")
    if name == "list_directory_with_sizes":
        p = safe(args["path"])
        lines = []
        for e in sorted(os.listdir(p)):
            fp = os.path.join(p, e)
            lines.append("%s\t%d bytes%s" % (e, os.path.getsize(fp),
                                             " (dir)" if os.path.isdir(fp) else ""))
        return text_result("\n".join(lines) if lines else "(empty)")
    if name == "directory_tree":
        return text_result(json.dumps(tree(safe(args["path"])), ensure_ascii=False, indent=2))
    if name == "move_file":
        shutil.move(safe(args["source"]), safe(args["destination"]))
        return text_result("moved %s -> %s" % (args["source"], args["destination"]))
    if name == "copy_file":
        shutil.copy2(safe(args["source"]), safe(args["destination"]))
        return text_result("copied %s -> %s" % (args["source"], args["destination"]))
    if name == "search_files":
        root = safe(args["path"])
        pat = args["pattern"]
        hits = []
        for dirpath, _, files in os.walk(root):
            for fn in files:
                fp = os.path.join(dirpath, fn)
                try:
                    with open(fp, encoding="utf-8", errors="ignore") as f:
                        for i, line in enumerate(f, 1):
                            if pat in line:
                                hits.append("%s:%d: %s" % (os.path.relpath(fp, ROOT), i, line.rstrip()))
                except OSError:
                    pass
        return text_result("\n".join(hits) if hits else "(no matches)")
    if name == "get_file_info":
        return text_result(json.dumps(file_info(safe(args["path"])), ensure_ascii=False))
    raise ValueError("unknown tool: " + str(name))


def result(req_id, payload):
    return {"jsonrpc": "2.0", "id": req_id, "result": payload}


def error(req_id, code, message):
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def handle(msg):
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        return result(req_id, {"protocolVersion": "2026-01-26",
                               "capabilities": {"tools": {}},
                               "serverInfo": {"name": "sikke-filesystem", "version": "0.1.0"}})
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return result(req_id, {})
    if method == "tools/list":
        return result(req_id, {"tools": TOOLS})
    if method == "tools/call":
        try:
            return result(req_id, call(params.get("name"), params.get("arguments") or {}))
        except Exception as e:
            return result(req_id, {"content": [{"type": "text", "text": "ERROR: " + str(e)}], "isError": True})
    if req_id is not None:
        return error(req_id, -32601, "Method not found: " + str(method))
    return None


def main():
    log("sikke-filesystem server starting, root:", ROOT)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as e:
            log("bad json:", e)
            continue
        resp = handle(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
'''

MEMORY_SERVER_SRC = r'''#!/usr/bin/env python3
"""Memory MCP server (stdio, JSON-RPC 2.0). Minimal Python
re-implementation of @modelcontextprotocol/server-memory core tools.
Knowledge graph (entities/relations/observations) stored in MEMORY_FILE
(env), loaded at startup, saved after each mutation. On the GPU
instance the file lives on the persistent disk and survives reboots."""
import json
import os
import sys

MEMORY_FILE = os.environ.get("MEMORY_FILE", "/tmp/agent-memory.json")


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def load_graph():
    if os.path.exists(MEMORY_FILE):
        try:
            with open(MEMORY_FILE, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"entities": [], "relations": []}


def save_graph(g):
    try:
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(g, f, ensure_ascii=False, indent=2)
    except Exception as e:
        log("save failed:", e)


GRAPH = load_graph()


def text_result(text):
    return {"content": [{"type": "text", "text": text}]}


def find_entity(name):
    for e in GRAPH["entities"]:
        if e["name"] == name:
            return e
    return None


def _obj(props, required):
    return {"type": "object", "properties": props, "required": required}


def _arr(item_props):
    return {"type": "array",
            "items": {"type": "object", "properties": item_props}}


def _str():
    return {"type": "string"}


TOOLS = [
    {"name": "create_entities", "description": "\uc0ac \uc5d4\ud2f0\ud2f0\ub97c \ub9cc\ub4e0\ub2e4.",
     "inputSchema": _obj({"entities": _arr({"name": _str(), "entityType": _str(),
                                            "observations": {"type": "array", "items": _str()}})},
                         ["entities"])},
    {"name": "create_relations", "description": "\uc5d4\ud2f0\ud2f0 \uac04 \uad00\uacc4\ub97c \ub9cc\ub4e0\ub2e4.",
     "inputSchema": _obj({"relations": _arr({"from": _str(), "to": _str(),
                                             "relationType": _str()})},
                         ["relations"])},
    {"name": "add_observations", "description": "\uc5d4\ud2f0\ud2f0\uc5d0 \uad00\ucc30 \ub0b4\uc6a9\uc744 \ucd94\uac00\ud55c\ub2e4.",
     "inputSchema": _obj({"observations": _arr({"entityName": _str(),
                                                "contents": {"type": "array", "items": _str()}})},
                         ["observations"])},
    {"name": "delete_entities", "description": "\uc5d4\ud2f0\ud2f0\ub97c \uc0ad\uc81c\ud55c\ub2e4.",
     "inputSchema": _obj({"entityNames": {"type": "array", "items": _str()}},
                         ["entityNames"])},
    {"name": "delete_observations", "description": "\uc5d4\ud2f0\ud2f0\uc758 \uad00\ucc30 \ub0b4\uc6a9\uc744 \uc0ad\uc81c\ud55c\ub2e4.",
     "inputSchema": _obj({"deletions": _arr({"entityName": _str(),
                                             "observations": {"type": "array", "items": _str()}})},
                         ["deletions"])},
    {"name": "delete_relations", "description": "\uad00\uacc4\ub97c \uc0ad\uc81c\ud55c\ub2e4.",
     "inputSchema": _obj({"relations": _arr({"from": _str(), "to": _str(),
                                             "relationType": _str()})},
                         ["relations"])},
    {"name": "read_graph", "description": "\uc804\uccb4 \uc9c0\uc2dd \uadf8\ub798\ud504\ub97c \uc77d\ub294\ub2e4.",
     "inputSchema": _obj({}, [])},
    {"name": "search_nodes", "description": "\ucffc\ub9ac\ub85c \ub178\ub4dc\ub97c \uac80\uc0c9\ud55c\ub2e4.",
     "inputSchema": _obj({"query": _str()}, ["query"])},
    {"name": "open_nodes", "description": "\uc9c0\uc815\ud55c \uc774\ub984\uc758 \ub178\ub4dc\uc640 \uad00\uacc4\ub97c \uc5f0\ub2e4.",
     "inputSchema": _obj({"names": {"type": "array", "items": _str()}}, ["names"])},
]


def call(name, args):
    if name == "create_entities":
        created = []
        for ent in args.get("entities", []):
            if find_entity(ent["name"]) is None:
                GRAPH["entities"].append({"name": ent["name"],
                                         "entityType": ent.get("entityType", ""),
                                         "observations": list(ent.get("observations", []))})
                created.append(ent["name"])
        save_graph(GRAPH)
        return text_result("created entities: " + ", ".join(created))
    if name == "create_relations":
        created = []
        for r in args.get("relations", []):
            rel = {"from": r["from"], "to": r["to"], "relationType": r["relationType"]}
            if rel not in GRAPH["relations"]:
                GRAPH["relations"].append(rel)
                created.append("%s -[%s]-> %s" % (r["from"], r["relationType"], r["to"]))
        save_graph(GRAPH)
        return text_result("created relations: " + "; ".join(created))
    if name == "add_observations":
        for ob in args.get("observations", []):
            e = find_entity(ob["entityName"])
            if e is None:
                return text_result("ERROR: entity not found: " + ob["entityName"])
            for c in ob.get("contents", []):
                if c not in e["observations"]:
                    e["observations"].append(c)
        save_graph(GRAPH)
        return text_result("observations added")
    if name == "delete_entities":
        names = set(args.get("entityNames", []))
        GRAPH["entities"] = [e for e in GRAPH["entities"] if e["name"] not in names]
        GRAPH["relations"] = [r for r in GRAPH["relations"]
                              if r["from"] not in names and r["to"] not in names]
        save_graph(GRAPH)
        return text_result("deleted entities: " + ", ".join(names))
    if name == "delete_observations":
        for d in args.get("deletions", []):
            e = find_entity(d["entityName"])
            if e:
                e["observations"] = [o for o in e["observations"]
                                     if o not in d.get("observations", [])]
        save_graph(GRAPH)
        return text_result("observations deleted")
    if name == "delete_relations":
        for r in args.get("relations", []):
            rel = {"from": r["from"], "to": r["to"], "relationType": r["relationType"]}
            if rel in GRAPH["relations"]:
                GRAPH["relations"].remove(rel)
        save_graph(GRAPH)
        return text_result("relations deleted")
    if name == "read_graph":
        return text_result(json.dumps(GRAPH, ensure_ascii=False, indent=2))
    if name == "search_nodes":
        q = (args.get("query") or "").lower()
        hits = [e for e in GRAPH["entities"]
                if q in e["name"].lower() or q in e.get("entityType", "").lower()
                or any(q in o.lower() for o in e.get("observations", []))]
        rels = [r for r in GRAPH["relations"]
                if any(r["from"] == e["name"] or r["to"] == e["name"] for e in hits)]
        return text_result(json.dumps({"entities": hits, "relations": rels},
                                   ensure_ascii=False, indent=2))
    if name == "open_nodes":
        names = set(args.get("names", []))
        ents = [e for e in GRAPH["entities"] if e["name"] in names]
        rels = [r for r in GRAPH["relations"]
                if r["from"] in names or r["to"] in names]
        return text_result(json.dumps({"entities": ents, "relations": rels},
                                   ensure_ascii=False, indent=2))
    raise ValueError("unknown tool: " + str(name))


def result(req_id, payload):
    return {"jsonrpc": "2.0", "id": req_id, "result": payload}


def error(req_id, code, message):
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def handle(msg):
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        return result(req_id, {"protocolVersion": "2026-01-26",
                               "capabilities": {"tools": {}},
                               "serverInfo": {"name": "sikke-memory", "version": "0.1.0"}})
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return result(req_id, {})
    if method == "tools/list":
        return result(req_id, {"tools": TOOLS})
    if method == "tools/call":
        try:
            return result(req_id, call(params.get("name"), params.get("arguments") or {}))
        except Exception as e:
            return result(req_id, {"content": [{"type": "text", "text": "ERROR: " + str(e)}], "isError": True})
    if req_id is not None:
        return error(req_id, -32601, "Method not found: " + str(method))
    return None


def main():
    log("sikke-memory server starting, file:", MEMORY_FILE)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as e:
            log("bad json:", e)
            continue
        resp = handle(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
'''

SEQ_SERVER_SRC = r'''#!/usr/bin/env python3
"""Sequential-thinking MCP server (stdio, JSON-RPC 2.0). Minimal Python
re-implementation of @modelcontextprotocol/server-sequential-thinking.
The tool just records a structured thought step and returns guidance;
the real reasoning happens in the model."""
import json
import sys


def log(*a):
    print(*a, file=sys.stderr, flush=True)


TOOLS = [
    {"name": "sequentialthinking",
     "description": "복잡한 문제를 단계별로 생각할 때 사용한다. 한 번에 한 생각만 기록하고, 다음 생각이 필요한지 알려준다.",
     "inputSchema": {"type": "object",
                     "properties": {
                         "thought": {"type": "string"},
                         "nextThoughtNeeded": {"type": "boolean"},
                         "thoughtNumber": {"type": "integer"},
                         "totalThoughts": {"type": "integer"},
                         "isRevision": {"type": "boolean"},
                         "revisesThought": {"type": "integer"},
                         "branchFromThought": {"type": "integer"},
                         "branchId": {"type": "string"},
                         "needsMoreThoughts": {"type": "boolean"}},
                     "required": ["thought", "nextThoughtNeeded", "thoughtNumber", "totalThoughts"]}},
]


def result(req_id, payload):
    return {"jsonrpc": "2.0", "id": req_id, "result": payload}


def error(req_id, code, message):
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def handle(msg):
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        return result(req_id, {"protocolVersion": "2026-01-26",
                               "capabilities": {"tools": {}},
                               "serverInfo": {"name": "sikke-sequential-thinking", "version": "0.1.0"}})
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return result(req_id, {})
    if method == "tools/list":
        return result(req_id, {"tools": TOOLS})
    if method == "tools/call":
        args = params.get("arguments") or {}
        thought = args.get("thought", "")
        n = args.get("thoughtNumber", 1)
        total = args.get("totalThoughts", 1)
        nxt = args.get("nextThoughtNeeded", False)
        guide = ("다음 생각을 이어가세요." if nxt
                 else "생각이 충분하면 최종 답변을 하세요.")
        text = json.dumps({"thoughtNumber": n, "totalThoughts": total,
                           "thought": thought, "nextThoughtNeeded": nxt,
                           "guidance": guide}, ensure_ascii=False)
        return result(req_id, {"content": [{"type": "text", "text": text}]})
    if req_id is not None:
        return error(req_id, -32601, "Method not found: " + str(method))
    return None


def main():
    log("sikke-sequential-thinking server starting")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as e:
            log("bad json:", e)
            continue
        resp = handle(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
'''

# ---------------------------------------------------------------------------
# MCP client (raw JSON-RPC over stdio) + Qwen + agentic loop
# ---------------------------------------------------------------------------

SERVERS = [
    ("test", "test_server.py", TEST_SERVER_SRC, {}),
    ("filesystem", "filesystem_server.py", FS_SERVER_SRC, {"FS_ROOT": FS_ROOT}),
    ("memory", "memory_server.py", MEMORY_SERVER_SRC, {"MEMORY_FILE": MEMORY_FILE}),
    ("sequential-thinking", "seq_server.py", SEQ_SERVER_SRC, {}),
]

AGENT_SYSTEM = """너는 "시켜" 에이전트야. 사용자가 뭘 시킬지 모르는 사람들을 위한 개인 비서야.
너는 MCP 도구와 스킬을 직접 써서 일을 처리해. 추측하지 말고, 필요하면 도구를 호출해서 확인해.

도구 사용 규칙:
- 매 턴마다 아래 JSON 중 하나만 출력해. 다른 말은 하지 마.
- 도구 호출: {"tool": "도구이름", "arguments": {...}}
- 스킬 가져오기: {"skill": "스킬이름"} (스킬 내용을 읽고 그 지침을 따른다)
- 답변 완료: {"done": true, "answer": "사용자에게 보낼 최종 답변 (한국어, 자연스럽게)"}
- 도구 이름은 tools/list에 나온 것만 쓴다. 없는 이름을 지어내지 마.
- 인자는 해당 도구의 inputSchema에 맞게 넣는다.
- 사용자가 파일·메모·기억을 언급하면 filesystem/memory 도구를 쓴다.
- 복잡한 문제는 sequentialthinking으로 단계별로 생각한다.
- 도구를 호출했으면 결과를 보고 다음 행동을 정한다. 결과가 에러면 인자를 바꿔 한 번 더 시도하고, 두 번 실패하면 고장난 것으로 판단하고 넘어간다.
- 도구가 필요 없는 질문(그냥 인사나 일반 질문)이면 바로 {"done": ...}으로 답한다.

스킬 사용 규칙:
- 사용자 요청이 스킬 설명과 관련되면, 먼저 {"skill": "스킬이름"}으로 스킬 내용을 가져와서 읽고, 그 지침(특히 출력 형식)을 반드시 따른다.
- daegu-ktx: 대구 여행·KTX 관련일 때. g-cash: 갤러리아 G캐시 관련일 때.

주의: 아래 일정·파일은 테스트용 가짜 데이터다. 실제 사용자 데이터가 아니다. 사용자가 "내 일정"이라고 물으면 이 가짜 데이터를 기준으로 답하고, 테스트 데이터라는 걸 숨기지 마.
- 2026-12-04 10:00 대구 친구들과 여행 (KTX 예매 아직 안 함)
- 2026-12-04 18:00 유니클로 감사제 2탄 시작 (온라인 구매 예정)
- 2026-12-11 23:59 갤러리아 G캐시 90,000G 소멸 마감 (12/11까지 사용해야 함)
- 2026-12-12 07:45 일본 여행 출발 NH862 김포-하네다
"""


def strip_think(text):
    return THINK_RE.sub("", text or "").strip()


def compact_tool_schema(tool):
    schema = tool.get("inputSchema") or {}
    props = schema.get("properties") or {}
    compact_props = {k: (v.get("type", "?") if isinstance(v, dict) else "?")
                     for k, v in props.items()}
    return {"name": tool.get("name"), "description": tool.get("description", ""),
            "args": compact_props, "required": schema.get("required", [])}


def extract_json(text):
    text = strip_think(text)
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        text = m.group(1)
    start = text.find("{")
    if start == -1:
        return None, "no JSON object found"
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if esc:
            esc = False
            continue
        if ch == "\\" and in_str:
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1]), None
                except json.JSONDecodeError as e:
                    return None, "JSON parse error: %s" % e
    return None, "unbalanced braces"


class MCPClient:
    def __init__(self, cmd, env_extra=None, cwd=None):
        env = dict(os.environ)
        env.update(env_extra or {})
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, env=env, cwd=cwd)
        self._next_id = 1

    def _send(self, method, params=None, timeout=30):
        req_id = self._next_id
        self._next_id += 1
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = ""
            try:
                err = self.proc.stderr.read(800) if self.proc.stderr else ""
            except Exception:
                pass
            raise RuntimeError("server closed stdout (stderr: %s)" % err)
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError("%s -> %s" % (method, resp["error"]))
        return resp["result"]

    def notify(self, method):
        self.proc.stdin.write(json.dumps(
            {"jsonrpc": "2.0", "method": method}) + "\n")
        self.proc.stdin.flush()

    def close(self):
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def _setup_servers():
    """Write embedded server sources + skills to /tmp and spawn them.
    Returns (clients, server_info, errors)."""
    os.makedirs(MCP_DIR, exist_ok=True)
    os.makedirs(FS_ROOT, exist_ok=True)
    skills_dir = os.path.join(MCP_DIR, "skills")
    os.makedirs(os.path.join(skills_dir, "daegu-ktx"), exist_ok=True)
    os.makedirs(os.path.join(skills_dir, "g-cash"), exist_ok=True)
    with open(os.path.join(skills_dir, "daegu-ktx", "SKILL.md"), "w", encoding="utf-8") as f:
        f.write(SKILL_DAEGU_KTX)
    with open(os.path.join(skills_dir, "g-cash", "SKILL.md"), "w", encoding="utf-8") as f:
        f.write(SKILL_G_CASH)
    clients = {}
    info = {}
    errors = {}
    for name, fname, src, env_extra in SERVERS:
        path = os.path.join(MCP_DIR, fname)
        with open(path, "w", encoding="utf-8") as f:
            f.write(src)
        try:
            client = MCPClient(["python3", path], env_extra)
            init = client._send("initialize", {
                "protocolVersion": "2026-01-26", "capabilities": {},
                "clientInfo": {"name": "sikke-agent", "version": "0.1.0"},
            })
            client.notify("notifications/initialized")
            tools = client._send("tools/list").get("tools", [])
            skills = []
            try:
                skills = client._send("skills/list").get("skills", [])
            except Exception:
                pass
            clients[name] = client
            info[name] = {"tools": [t["name"] for t in tools],
                          "skills": [s["name"] for s in skills]}
            # stash full tool defs for the prompt
            clients[name + ":tools"] = tools
            clients[name + ":skills"] = skills
        except Exception as e:
            errors[name] = str(e)
    return clients, info, errors


def _qwen(messages, timeout=QWEN_TIMEOUT):
    """Call Qwen /v1/chat/completions. Same Vast-gateway leniency as
    _kev_post: the gateway sometimes declares a larger Content-Length
    than the body it sends, so read() raises IncompleteRead although
    the partial body IS the complete JSON. Parse the partial body in
    that case; retry the whole call once when it is not parseable
    (e.g. genuinely truncated response)."""
    payload = {"model": "Qwen3-32B", "messages": messages,
               "temperature": 0.3, "max_tokens": 2048,
               "enable_thinking": False}
    data = json.dumps(payload).encode("utf-8")
    t0 = time.time()
    last_exc = None
    for _ in range(2):
        req = urllib.request.Request(
            BACKEND + "/v1/chat/completions",
            data=data,
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
        except http.client.IncompleteRead as e:
            raw = e.partial
        except (http.client.RemoteDisconnected, http.client.BadStatusLine,
                urllib.error.URLError, ConnectionError) as e:
            # Gateway closed the connection without a response (transient).
            last_exc = e
            continue
        try:
            parsed = json.loads(raw.decode("utf-8"))
            return (parsed["choices"][0]["message"]["content"] or "",
                    time.time() - t0)
        except (ValueError, KeyError, IndexError, AttributeError) as e:
            last_exc = e
            continue
    raise RuntimeError("Qwen bad response: %s" % last_exc)


# ---------------------------------------------------------------------------
# Curated-MCP suggestions via Kev (decision model).
# The chat frontend renders the `suggestions` field as buttons
# ({label, action} fills the input; {label, url} navigates).
# Kev picks the MCPs that fit the user's message; on any Kev failure
# we fall back to a fixed top-5 (same order as Node buildMcpSuggestions).
# ---------------------------------------------------------------------------

CURATED_PATH = CURATED_FILE

# Concrete first use per MCP, so a button does something real instead of
# asking "what can you do?". Ported from Node api/curated.js mcpFirstUse.
FIRST_USE = {
    "filesystem": {"label": "파일 관리 (filesystem)",
                   "action": "파일 목록 보여줘"},
    "memory": {"label": "기억 저장 (memory)",
               "action": "기억 그래프를 보여줘"},
    "sequential-thinking": {"label": "단계별 사고 (sequential-thinking)",
                            "action": "단계별로 생각해서 대구 여행 준비를 계획해줘"},
    "@mokei/mcp-sqlite": {"label": "SQLite 조회 (mcp-sqlite)",
                          "action": "SQLite에 테스트 테이블을 만들고 조회해줘"},
    "db-mcp": {"label": "DB 상태 확인 (db-mcp)",
               "action": "데이터베이스 서버 상태를 확인해줘"},
    "mcp-server-weather": {"label": "날씨 확인 (weather)",
                           "action": "오늘 서울 날씨 알려줘"},
    "dscr-loan-calculator-mcp": {"label": "대출 계산 (loan)",
                                 "action": "대출 이자 계산해줘"},
    "paycheck-calculator-mcp": {"label": "월급 계산 (paycheck)",
                                "action": "월급 실수령액 계산해줘"},
    "gpa-calculator-mcp": {"label": "학점 계산 (gpa)",
                           "action": "학점 계산해줘"},
    "pokemon-vgc-calc-mcp": {"label": "포켓몬 계산 (pokemon)",
                             "action": "포켓몬 대미지 계산해줘"},
    "@pipeworx/mcp-datecalc": {"label": "날짜 계산 (datecalc)",
                               "action": "두 날짜 사이가 며칠인지 계산해줘"},
    "@retiform/calculator-mcp-server": {"label": "계산기 (calculator)",
                                        "action": "계산해줘"},
    "ddg-mcp-search": {"label": "웹 검색 (ddg)",
                       "action": "검색해줘"},
    "@pipeworx/mcp-github": {"label": "GitHub 살펴보기 (github)",
                             "action": "깃허브 저장소 살펴봐줘"},
    "@pipeworx/mcp-disney": {"label": "디즈니 캐릭터 (disney)",
                             "action": "디즈니 캐릭터 찾아줘"},
}

# Trigger: suggestion request / capability question / MCP question
# (same as Node api/curated.js shouldProposeMcp) plus a direct
# request ("알려줘", "해줘", ...): a weather question should surface
# the weather MCP, not just "MCP를 추천해줘". Pure greetings
# ("안녕", "고마워") have no request verb and stay suggestion-free.
_MCP_TRIGGER = re.compile(
    r"제안|할 일|뭘 할 수|뭐 할 수|뭐할 수|MCP|mcp|도구|기능|써보|사용할 수|해볼|추천|할 수 있는|알려|줘")

KEV_TIMEOUT = 5  # seconds total budget for the Kev call (incl. one retry)

# Dynamic MCP attach: per user request, attach the Kev picks the model
# is confident about (top KEV_ATTACH_TOP_N, probability >=
# KEV_ATTACH_MIN_PROB). 0-3 servers get attached; none when Kev is
# unsure (e.g. vague "할 일 제안해줘" tops out ~0.25). Attaching all 30
# would blow Qwen's 8192-token context, so confidence gating is the
# whole point. Start values; tune after live verification.
KEV_ATTACH_TOP_N = 3
KEV_ATTACH_MIN_PROB = 0.5
DYNAMIC_MAX_TOOLS = 12  # skip a dynamic server with more tools (context)
DYNAMIC_SPAWN_TIMEOUT = 30  # seconds for a dynamic npx server to answer tools/list


def load_curated():
    """Read data/curated.json (snapshot of the runner's curated list).
    Returns [] when the file is missing/broken (suggestions just stay off)."""
    try:
        with open(CURATED_PATH, encoding="utf-8") as f:
            data = json.load(f)
        items = data.get("curated", []) if isinstance(data, dict) else []
        return [e for e in items
                if isinstance(e, dict) and isinstance(e.get("name"), str)]
    except Exception:
        return []


def should_propose_mcp(user_msg):
    return bool(_MCP_TRIGGER.search(str(user_msg or "")))


def mcp_first_use(name):
    known = FIRST_USE.get(name)
    if known:
        return {"label": known["label"], "action": known["action"]}
    short = name if len(name) <= 40 else name[:40] + "…"
    return {"label": short + " MCP 써보기",
            "action": name + " MCP로 할 수 있는 일을 보여줘"}


def proposable_count(curated):
    return sum(1 for e in curated
               if e.get("name") and e["name"] != "test-server")


def build_mcp_suggestions(curated):
    """Fallback: fixed top-5. Wired servers first, then curated order."""
    wired = {"filesystem", "memory", "sequential-thinking"}
    lst = [e for e in curated
           if e.get("name") and e["name"] != "test-server"]
    lst.sort(key=lambda e: 0 if e["name"] in wired else 1)
    return [mcp_first_use(e["name"]) for e in lst[:5]]


def _kev_post(body, timeout):
    """POST to Kev /v1/systemone, return the parsed JSON payload.
    Lenient about the Vast gateway: it sometimes declares a larger
    Content-Length than the body it actually sends, so urllib raises
    IncompleteRead although the bytes it DID deliver are the complete
    JSON. In that case use the partial body instead of failing."""
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        KEV_BASE + "/v1/systemone", data=data,
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except http.client.IncompleteRead as e:
        raw = e.partial
    return json.loads(raw.decode("utf-8"))


def kev_pick_mcps(user_msg, curated):
    """Ask Kev /v1/systemone which MCPs fit the user message.
    Returns [(name, probability)] ranked desc, top 5, or None on any
    failure. Total budget KEV_TIMEOUT seconds (one retry if time
    remains). Choice criteria is a dict {name: description} (Kev
    rejects a list with 422); the description is the curated entry's
    reason."""
    criteria = {}
    for e in curated:
        name = e.get("name")
        if not name or name == "test-server":
            continue
        criteria[name] = e.get("reason") or name
    if not criteria:
        return None
    body = {
        "state": user_msg,
        "model": "kev-latest",
        "questions": {
            "mcp": {
                "type": "choice",
                "instructions": "이 사용자 요청을 처리하는 데 가장 적합한 MCP 서버를 하나 고르세요.",
                "criteria": criteria,
            }
        },
    }
    t0 = time.time()
    for attempt in range(2):
        remaining = KEV_TIMEOUT - (time.time() - t0)
        if remaining <= 0.5:
            break
        try:
            payload = _kev_post(body, remaining)
            ans = (payload.get("answers") or {}).get("mcp") or {}
            probs = ans.get("probabilities") or {}
            if not probs:
                return None
            ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            return [(n, float(p)) for n, p in ranked[:5]]
        except Exception:
            continue
    return None


def build_suggestions(last_user, ranked=None, curated=None):
    """Suggestion buttons for the reply: Kev's top-5 MCPs for the
    user's message, falling back to the fixed top-5 when Kev fails.
    Empty unless the user asked for suggestions / capabilities / MCPs.
    `ranked` is kev_pick_mcps()'s [(name, prob)] (passed in by do_POST
    so Kev is asked once per request, shared with dynamic attach)."""
    if curated is None:
        curated = load_curated()
    if not curated or not should_propose_mcp(last_user):
        return []
    if ranked is None:
        ranked = kev_pick_mcps(last_user, curated)
    if ranked:
        out = [mcp_first_use(n) for n, _ in ranked]
    else:
        out = build_mcp_suggestions(curated)
    total = proposable_count(curated)
    if total > 5:
        out.append({"label": "MCP 모두보기 (%d개)" % total, "url": "/mcps/"})
    return out[:10]


# ---------------------------------------------------------------------------
# Dynamic MCP attach: Kev picks the MCPs for this request, we spawn them.
# ---------------------------------------------------------------------------

BUILTIN_SERVER_NAMES = {"test", "filesystem", "memory", "sequential-thinking"}


def _dynamic_cmd(entry):
    """Curated entry -> npx argv, or None when it is not an npx command.
    Mirrors Node api/curated.js curatedServerDefs (npx -y <pkg> [args]).
    The spawn happens directly here (GPU host has Node)."""
    cmd = entry.get("command") or []
    if len(cmd) < 3 or cmd[0] != "npx" or cmd[1] != "-y":
        return None
    pkg = cmd[2]
    if not isinstance(pkg, str) or not pkg:
        return None
    return [_npx_path(), "--yes", pkg] + [str(a) for a in cmd[3:]]


def _npx_path():
    """Resolve the npx binary. Onstart installs Node to
    /workspace/node when the base image has none; PATH already
    includes it, but resolve explicitly so a missing npx fails
    loudly instead of spawning a confusing error."""
    for cand in (os.environ.get("NPX_PATH", ""),
                 shutil.which("npx") or "",
                 "/workspace/node/bin/npx",
                 "/usr/local/bin/npx"):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return "npx"


def _direct_spawn(cmd):
    """Spawn a curated MCP server directly with npx (the GPU host has
    Node; no Vercel relay). Returns an initialized MCPClient.
    Raises on any failure (the caller turns it into a silent
    fallback). The caller owns the client and must close() it."""
    env_extra = {"HOME": os.environ.get("HOME", "/root"),
                 "npm_config_cache": "/workspace/.npm"}
    client = MCPClient(cmd, env_extra)
    try:
        client._send("initialize", {
            "protocolVersion": "2026-01-26", "capabilities": {},
            "clientInfo": {"name": "sikke-agent-gpu", "version": "0.1.0"},
        })
        client.notify("notifications/initialized")
    except Exception:
        try:
            client.close()
        except Exception:
            pass
        raise
    return client


def _attach_dynamic(ranked, curated, clients, info, errors):
    """Attach Kev's confident picks as live tools for this request.
    ranked: [(name, prob)] desc. Attaches at most KEV_ATTACH_TOP_N,
    only prob >= KEV_ATTACH_MIN_PROB. Skips built-ins, non-npx commands,
    servers with too many tools, and tools whose names already exist.
    The server is spawned directly with npx here (GPU host has Node)
    and closed when the request finishes.
    Mutates clients/info/errors; returns attached server names."""
    by_name = {e.get("name"): e for e in (curated or [])
               if isinstance(e, dict) and e.get("name")}
    existing_tools = set()
    for key, val in clients.items():
        if key.endswith(":tools"):
            for t in val:
                existing_tools.add(t.get("name"))
    attached = []
    for name, prob in (ranked or [])[:KEV_ATTACH_TOP_N]:
        if prob < KEV_ATTACH_MIN_PROB:
            continue
        if name in BUILTIN_SERVER_NAMES:
            continue
        entry = by_name.get(name)
        if entry is None:
            continue
        cmd = _dynamic_cmd(entry)
        if cmd is None:
            errors["dynamic:" + name] = "unsupported command (not npx -y)"
            continue
        try:
            client = _direct_spawn(cmd)
            tools = client._send("tools/list").get("tools", [])
        except Exception as e:  # noqa: BLE001 - fallback is the point
            errors["dynamic:" + name] = "direct spawn/list failed: %s" % e
            continue
        if len(tools) > DYNAMIC_MAX_TOOLS:
            errors["dynamic:" + name] = (
                "too many tools (%d), skipped" % len(tools))
            try:
                client.close()
            except Exception:
                pass
            continue
        kept = [t for t in tools if t.get("name") not in existing_tools]
        if not kept:
            errors["dynamic:" + name] = "all tools collide with built-ins"
            try:
                client.close()
            except Exception:
                pass
            continue
        for t in kept:
            existing_tools.add(t.get("name"))
        clients[name] = client
        clients[name + ":tools"] = kept
        clients[name + ":skills"] = []
        info[name] = {"tools": [t["name"] for t in kept], "skills": [],
                      "dynamic": True, "kev_prob": round(prob, 3),
                      "via": "npx-direct"}
        attached.append(name)
    return attached


# ---------------------------------------------------------------------------
# Resident built-in servers: spawned once at startup, kept alive across
# requests (this is the whole point of moving the loop to the GPU).
# _resident_clients() returns shallow copies of the shared dicts; the
# live MCPClient objects are shared and must only be used while the
# global request lock is held. Dead servers are respawned on demand.
# ---------------------------------------------------------------------------

_RESIDENT = {"clients": None, "info": None, "errors": None}
_RESIDENT_LOCK = threading.Lock()


def _resident_clients():
    """(clients, info, errors) for the 4 built-in servers.
    Spawns them on first use; respawns any that died."""
    with _RESIDENT_LOCK:
        clients = _RESIDENT.get("clients")
        alive = False
        if clients:
            alive = all(
                clients.get(n) is not None
                and clients[n].proc.poll() is None
                for n, _, _, _ in SERVERS)
        if not alive:
            if clients:
                for n, _, _, _ in SERVERS:
                    c = clients.get(n)
                    if c is not None:
                        try:
                            c.close()
                        except Exception:
                            pass
            new_clients, new_info, new_errors = _setup_servers()
            _RESIDENT["clients"] = new_clients
            _RESIDENT["info"] = new_info
            _RESIDENT["errors"] = new_errors
            clients = new_clients
        return (dict(clients), dict(_RESIDENT["info"]),
                dict(_RESIDENT["errors"]))


def run_agent(history, ranked=None, curated=None):
    """history: [{role, content}] (latest user message last).
    Returns (reply, tools_used, turns, server_info, errors).
    Uses the resident built-in servers; only dynamically attached
    (per-request npx) servers are closed at the end."""
    t_start = time.time()
    clients, info, errors = _resident_clients()
    tools_used = []
    attached = []
    try:
        # Kev's confident picks for this request become live tools too.
        attached = _attach_dynamic(ranked, curated, clients, info, errors)
        # merge tools from all servers; prefix names with server to avoid clashes
        all_tools = []
        tool_owner = {}
        server_names = [n for n, _, _, _ in SERVERS] + attached
        for name in server_names:
            for t in clients.get(name + ":tools", []):
                all_tools.append(t)
                tool_owner[t["name"]] = name
        all_skills = []
        for name, _, _, _ in SERVERS:
            for s in clients.get(name + ":skills", []):
                all_skills.append(s)
        tool_list_text = json.dumps(
            [compact_tool_schema(t) for t in all_tools],
            ensure_ascii=False, indent=2)
        skill_list_text = json.dumps(all_skills, ensure_ascii=False, indent=2)

        # recent history only (last 3 pairs) to save context
        recent = history[-6:]
        hist_text = "\n".join(
            "%s: %s" % ("사용자" if m["role"] == "user" else "에이전트", m["content"])
            for m in recent[:-1])
        last_user = recent[-1]["content"] if recent else ""
        first_user = (
            "사용 가능한 도구 목록:\n%s\n\n"
            "사용 가능한 스킬 목록:\n%s\n\n"
            "%s"
            "사용자 요청: %s\n\n"
            "위 도구를 써서 요청을 처리해. 첫 행동을 JSON 하나로만 출력해."
            % (tool_list_text, skill_list_text,
               ("최근 대화:\n%s\n\n" % hist_text) if hist_text else "",
               last_user))
        if attached:
            first_user += ("\n(Kev가 이번 요청에 맞춰 추가로 연결한 MCP: %s."
                           " 위 목록에 그 도구들도 포함돼 있어.)\n"
                           % ", ".join(attached))
        messages = [{"role": "system", "content": AGENT_SYSTEM},
                    {"role": "user", "content": first_user}]
        tested = {}

        def compact_messages():
            pairs = (len(messages) - 2) // 2
            if pairs <= KEEP_PAIRS:
                return
            keep = messages[:2]
            lines = ["지금까지 쓴 도구/스킬 요약 (다시 호출하지 마):"]
            for nm, outcome in tested.items():
                lines.append("- %s: %s" % (nm, outcome))
            keep.append({"role": "user", "content":
                         "\n".join(lines) + "\n계속해. 다음 행동을 JSON 하나로만 출력해."})
            keep.extend(messages[-KEEP_PAIRS * 2:])
            messages[:] = keep

        reply = None
        turns = 0
        for turn in range(1, MAX_TURNS + 1):
            turns = turn
            if time.time() - t_start > WALL_BUDGET:
                reply = ("시간이 다 돼서 여기서 마무리할게. "
                         "지금까지 확인한 건: %s" % (
                             "; ".join("%s: %s" % kv for kv in tested.items())
                             or "아직 확인한 게 없어"))
                break
            compact_messages()
            try:
                raw, _dt = _qwen(messages)
            except Exception as e:
                reply = "백엔드 호출에 실패했어 (%s). 잠시 뒤 다시 해봐." % e
                break
            visible = strip_think(raw)
            action, _perr = extract_json(raw)
            if action is None:
                # Qwen answered in prose: treat as final answer
                if visible:
                    reply = visible
                else:
                    reply = "답변을 만드는 데 실패했어. 다시 해봐."
                break
            if action.get("done"):
                reply = action.get("answer") or "끝냈어."
                break
            # execute one action
            mcp_result = None
            mcp_error = None
            try:
                if "tool" in action:
                    tname = action["tool"]
                    owner = tool_owner.get(tname)
                    if owner is None:
                        raise RuntimeError("unknown tool: " + str(tname))
                    targs = action.get("arguments") or {}
                    mcp_result = clients[owner]._send(
                        "tools/call", {"name": tname, "arguments": targs})
                    tools_used.append(tname)
                elif "skill" in action:
                    sname = action["skill"]
                    got = None
                    for sname_owner, _, _, _ in SERVERS:
                        try:
                            got = clients[sname_owner]._send(
                                "skills/get", {"name": sname})
                            break
                        except Exception:
                            continue
                    if got is None:
                        raise RuntimeError("unknown skill: " + str(sname))
                    mcp_result = got
                    tools_used.append("skill:" + sname)
                else:
                    mcp_error = "unknown action keys: %s" % sorted(action.keys())
            except Exception as e:
                mcp_error = str(e)
            if "tool" in action:
                nm = action["tool"]
                if mcp_error:
                    tested[nm] = "호출 실패: %s" % mcp_error[:120]
                else:
                    txt = json.dumps(mcp_result, ensure_ascii=False)
                    tested[nm] = ("에러 반환" if '"isError": true' in txt
                                  else "동작 (%s)" % txt[:100])
            elif "skill" in action:
                tested["skill:" + action["skill"]] = (
                    "가져오기 실패" if mcp_error else "내용 확인 완료")
            if mcp_error:
                feedback = ("호출 실패: %s. 인자나 이름을 확인하고 다시 시도하거나, "
                            "두 번 실패했으면 고장난 것으로 판단하고 다음으로 넘어가."
                            % mcp_error)
            else:
                result_text = json.dumps(mcp_result, ensure_ascii=False)
                shown = (result_text if len(result_text) <= 800 else
                         result_text[:800] + "\n[... %d자 생략 ...]" % (len(result_text) - 800))
                feedback = "호출 결과:\n%s\n\n다음 행동을 JSON 하나로만 출력해." % shown
            messages.append({"role": "assistant", "content": visible})
            messages.append({"role": "user", "content": feedback})
        if reply is None:
            reply = ("정해진 횟수 안에 끝내지 못했어. "
                     "지금까지 확인한 건: %s" % (
                         "; ".join("%s: %s" % kv for kv in tested.items())
                         or "아직 확인한 게 없어"))
        return reply, tools_used, turns, info, errors
    finally:
        # Close ONLY the dynamic (per-request npx) servers. The 4
        # built-ins stay resident for the next request.
        for name in attached:
            c = clients.get(name)
            if c is not None:
                try:
                    c.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# FastAPI app. One global lock serializes requests: the resident MCP
# stdio pipes cannot interleave two concurrent agent runs.
# ---------------------------------------------------------------------------

app = FastAPI()
_REQUEST_LOCK = threading.Lock()


def _parse_messages(body):
    if not isinstance(body, dict):
        return None
    messages = body.get("messages") or []
    parsed = [
        {"role": m.get("role", "user"), "content": str(m.get("content", ""))}
        for m in messages
        if isinstance(m, dict) and str(m.get("content", "")).strip()
    ]
    return parsed


def _backend_ok(url, path="/v1/models", timeout=5):
    try:
        with urllib.request.urlopen(url + path, timeout=timeout) as r:
            return True
    except Exception:
        return False


@app.on_event("startup")
def _startup():
    # Spawn the resident MCP servers once, so the first request does
    # not pay the spawn cost. Failures surface on first use instead
    # (a dead server is respawned by _resident_clients()).
    try:
        _resident_clients()
    except Exception as e:
        print("resident MCP spawn failed at startup: %s" % e, flush=True)


@app.get("/health")
def health():
    info = {}
    try:
        info = dict(_RESIDENT.get("info") or {})
    except Exception:
        pass
    return {"ok": True, "backend": BACKEND, "kev": KEV_BASE,
            "mode": "agent+mcp-gpu",
            "servers": sorted(info.keys()),
            "qwen_up": _backend_ok(BACKEND),
            "npx": _npx_path()}


@app.post("/agent")
async def agent_endpoint(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "bad JSON body"}, status_code=400)
    messages = _parse_messages(body)
    if not messages:
        return JSONResponse({"error": "messages가 비어 있어"}, status_code=400)
    last_user = messages[-1]["content"] if messages else ""
    try:
        with _REQUEST_LOCK:
            # Ask Kev once per request; the ranked picks feed both the
            # dynamic attach (run_agent) and the suggestion buttons.
            curated = load_curated()
            ranked = kev_pick_mcps(last_user, curated) if curated else None
            reply, tools_used, turns, info, errors = run_agent(
                messages, ranked=ranked, curated=curated)
            suggestions = build_suggestions(last_user, ranked=ranked,
                                            curated=curated)
        return {"reply": reply, "tools_used": tools_used,
                "turns": turns, "servers": info, "errors": errors,
                "suggestions": suggestions}
    except urllib.error.HTTPError as e:
        return JSONResponse({"error": "백엔드 오류: " + str(e.code)},
                            status_code=502)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
