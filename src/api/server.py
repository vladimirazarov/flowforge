"""HTTP API for the FlowForge web UI

Runs the generation pipeline stage by stage and returns the whole state as JSON
(graph, generated code, test paths, fragment forest, metrics). Uses only the
standard library. The pipeline relies on a global config, so a single shared
session is kept and requests are serialized with a lock.

    python -m src.api            # serves the API (and web/dist if built) on :5050
"""
from __future__ import annotations

import contextlib
import io
import json
import mimetypes
import re
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from loguru import logger

from src.config.config import config
from src.core.cfg.cfg import CFG
from src.utils import pipeline_logic
from src.utils.serializers import serialize_test_paths

__author__ = "Vladimir Azarov"
__email__ = "azarov.swe@gmail.com"
__version__ = "1.0.0"
__license__ = "MIT"

STAGES = ["generate", "paths", "conditions", "operations"]
CRITERIA = ["NC", "EC", "EPC", "PPC"]
WEB_DIST = Path(__file__).resolve().parents[2] / "web" / "dist"
# Explicit, because on Windows mimetypes reads the registry, which may map .js to
# text/plain, and browsers refuse to run such a script as a module
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
}
NODE_MARKER = re.compile(r"^\s*/\* Node ID: (\d+) \*/\s*$")


class Session:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.cfg: Optional[CFG] = None
        self.stage: Optional[str] = None
        self.settings: Dict[str, Any] = {"seed": 1, "complexity": 2, "criterion": "NC"}

    def apply_settings(self, body: Dict[str, Any]) -> None:
        seed = body.get("seed", self.settings["seed"])
        complexity = body.get("complexity", self.settings["complexity"])
        criterion = body.get("criterion", self.settings["criterion"])
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError("seed must be an integer")
        if complexity not in (1, 2, 3, 4):
            raise ValueError("complexity must be 1-4")
        if criterion not in CRITERIA:
            raise ValueError(f"criterion must be one of {CRITERIA}")
        self.settings = {"seed": seed, "complexity": complexity, "criterion": criterion}
        config.apply_overrides({
            "seed": seed,
            "test_input_complexity": complexity,
            "coverage_criterion": criterion,
        })

    def reset(self, body: Dict[str, Any]) -> None:
        self.apply_settings(body)
        self.cfg = pipeline_logic.reset_cfg()
        self.stage = "reset"

    def run_stage(self, stage: str) -> None:
        if self.cfg is None:
            raise ValueError("reset first")
        expected = STAGES[STAGES.index(stage) - 1] if stage != "generate" else "reset"
        if self.stage != expected:
            raise ValueError(f"stage '{stage}' must follow '{expected}' (current: {self.stage})")
        steps: Dict[str, Callable[[], Any]] = {
            "generate": lambda: pipeline_logic.generate_random_structure(self.cfg, config),
            "paths": lambda: pipeline_logic.find_test_paths(self.cfg, config),
            "conditions": lambda: pipeline_logic.build_conditions(self.cfg, config),
            "operations": lambda: pipeline_logic.build_operations(self.cfg, config),
        }
        if steps[stage]() is False:
            raise ValueError(f"stage '{stage}' could not run on this graph")
        self.stage = stage

    def run_all(self, body: Dict[str, Any]) -> None:
        self.reset(body)
        for stage in STAGES:
            self.run_stage(stage)


def _code_lines(cfg: CFG) -> List[Dict[str, Any]]:
    """Generated C code split into lines, each tagged with the CFG node it belongs to"""
    if cfg.entry_node is None or cfg.exit_node is None:
        return []  # nothing to print before the structure is generated
    options = config.developer_options
    saved = (options.log_node_ids_in_code, options.log_branch_labels_in_code)
    object.__setattr__(options, "log_node_ids_in_code", True)
    object.__setattr__(options, "log_branch_labels_in_code", False)
    try:
        code = cfg.code
    finally:
        object.__setattr__(options, "log_node_ids_in_code", saved[0])
        object.__setattr__(options, "log_branch_labels_in_code", saved[1])

    lines: List[Dict[str, Any]] = []
    current: Optional[int] = None
    for raw in code.splitlines():
        marker = NODE_MARKER.match(raw)
        if marker:
            current = int(marker.group(1))
            continue
        stripped = raw.strip()
        if stripped.startswith("}") or stripped.startswith("int foo(") or stripped.startswith("int main("):
            node = None
            if stripped.startswith("}"):
                current = None
        else:
            node = current
        lines.append({"text": raw, "node": node})
    return lines


def _state(session: Session) -> Dict[str, Any]:
    cfg = session.cfg
    state: Dict[str, Any] = {
        "stage": session.stage,
        "stages": STAGES,
        "settings": session.settings,
        "nodes": [], "edges": [], "forest": {"nodes": [], "edges": []},
        "code": [], "paths": [], "parameters": [],
        "metrics": {"cc": 0, "shtv": 0.0, "max_shtv": 0.0, "nodes": 0, "edges": 0},
    }
    if cfg is None:
        return state

    loop_headers = set(cfg.analysis.get_loop_info().keys()) if cfg.analysis else set()
    for node in sorted(cfg.graph.nodes, key=lambda n: n.node_id):
        ops = node.instructions.operations if node.instructions else []
        state["nodes"].append({
            "id": node.node_id,
            "depth": node.depth,
            "isEntry": bool(node.is_entry),
            "isExit": bool(node.is_exit),
            "isLoopHeader": node in loop_headers,
            "isBranch": cfg.graph.out_degree(node) > 1,
            "ops": [op.to_c() for op in ops],
            "shtv": round(float(node.shtv), 2),
            "maxShtv": round(float(node.max_shtv), 2),
        })
    for u, v, data in cfg.graph.edges(data=True):
        condition = data.get("condition")
        state["edges"].append({
            "id": f"{u.node_id}-{v.node_id}",
            "source": u.node_id,
            "target": v.node_id,
            "label": data.get("label") or "",
            "condition": condition.to_c() if condition is not None else "",
        })

    forest = cfg.fragment_forest
    if forest is not None:
        for frag_id, fragment in forest._fragments.items():
            entry = fragment.entry_node
            state["forest"]["nodes"].append({
                "id": frag_id,
                "role": fragment.fragment_role.name if fragment.fragment_role else "UNKNOWN",
                "entry": entry.node_id if entry is not None else None,
                "isRoot": forest.is_root(frag_id),
            })
            for child in forest._nodes.get(frag_id).child_ids if frag_id in forest._nodes else []:
                state["forest"]["edges"].append({"source": frag_id, "target": child})

    state["code"] = _code_lines(cfg)
    if cfg.test_paths:
        _, paths = serialize_test_paths(cfg)
        state["paths"] = paths["test_paths"]
        state["parameters"] = paths.get("function_parameters", [])
    state["metrics"] = {
        "cc": cfg.cc,
        "shtv": round(float(cfg.shtv), 2),
        "max_shtv": round(float(getattr(cfg, "max_shtv", 0.0) or 0.0), 2),
        "nodes": cfg.graph.number_of_nodes(),
        "edges": cfg.graph.number_of_edges(),
    }
    return state


SESSION = Session()


class Handler(BaseHTTPRequestHandler):
    server_version = "FlowForge/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet default access log
        logger.debug(fmt % args)

    def _send_json(self, status: HTTPStatus, payload: Any) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        data = json.loads(self.rfile.read(length))
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        return data

    def _with_session(self, action: Callable[[], None]) -> None:
        with SESSION.lock:
            try:
                # The pipeline prints rich tables; keep the server output clean
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    action()
                    state = _state(SESSION)
            except ValueError as e:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
                return
            except Exception as e:  # pipeline failure: report, keep serving
                logger.error(traceback.format_exc())
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"{type(e).__name__}: {e}"})
                return
        self._send_json(HTTPStatus.OK, state)

    def do_GET(self) -> None:
        if self.path == "/api/state":
            self._with_session(lambda: None)
            return
        self._serve_static()

    def do_POST(self) -> None:
        try:
            body = self._read_body()
        except (ValueError, json.JSONDecodeError) as e:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON: {e}"})
            return
        if self.path == "/api/reset":
            self._with_session(lambda: SESSION.reset(body))
        elif self.path == "/api/run":
            self._with_session(lambda: SESSION.run_all(body))
        elif self.path.startswith("/api/stage/") and self.path.rsplit("/", 1)[-1] in STAGES:
            stage = self.path.rsplit("/", 1)[-1]
            self._with_session(lambda: SESSION.run_stage(stage))
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})

    def _serve_static(self) -> None:
        if not WEB_DIST.is_dir():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "web UI not built; run `npm run build` in web/"})
            return
        relative = self.path.split("?", 1)[0].lstrip("/") or "index.html"
        target = (WEB_DIST / relative).resolve()
        if WEB_DIST.resolve() not in target.parents or not target.is_file():
            target = WEB_DIST / "index.html"  # single-page app fallback
        body = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        content_type = (CONTENT_TYPES.get(target.suffix) or mimetypes.guess_type(target.name)[0]
                        or "application/octet-stream")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        # Built assets have content hashes in their names; the page itself must always be fresh
        hashed = target.parent.name == "assets"
        self.send_header("Cache-Control", "public, max-age=31536000, immutable" if hashed else "no-cache")
        self.end_headers()
        self.wfile.write(body)


def serve(host: str = "127.0.0.1", port: int = 5050) -> None:
    logger.remove()
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"FlowForge API on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
