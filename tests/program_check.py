"""Helpers for end-to-end checks of generated programs.

`generate()` runs the FlowForge pipeline in-process and returns the generated C
code together with the serialized test paths. `check_program()` instruments the
code (every `/* Node ID: N */` comment becomes a trace call), compiles it with
gcc, runs every test input and compares the visited nodes with the nodes the
test path claims to cover.
"""
from __future__ import annotations

import contextlib
import io
import itertools
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

from loguru import logger

from src.config.config import config
from src.utils import pipeline_logic
from src.utils.serializers import serialize_test_paths

NODE_ID_RE = re.compile(r"/\* Node ID: (\d+) \*/")
MAX_TRACE_STEPS = 20000

TRACE_PRELUDE = f"""
#include <stdio.h>
#include <stdlib.h>
static long __ff_steps = 0;
static void __ff_trace(int n) {{
    printf("%d\\n", n);
    if (++__ff_steps > {MAX_TRACE_STEPS}) {{ printf("HANG\\n"); exit(0); }}
}}
"""

GCC = shutil.which("gcc") or shutil.which("cc")


def generate(seed: int, complexity: int, criterion: str) -> Tuple[str, Dict[str, Any]]:
    """Run the whole pipeline in-process and return (C code, test paths dict)"""
    logger.remove()
    object.__setattr__(config.developer_options, "log_node_ids_in_code", True)
    config.apply_overrides({
        "seed": seed,
        "test_input_complexity": complexity,
        "coverage_criterion": criterion,
    })
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = pipeline_logic.reset_cfg()
        pipeline_logic.generate_random_structure(cfg, config)
        pipeline_logic.find_test_paths(cfg, config)
        pipeline_logic.build_conditions(cfg, config)
        pipeline_logic.build_operations(cfg, config)
        code = cfg.code
        _, paths = serialize_test_paths(cfg)
    return code, paths


@dataclass
class PathResult:
    path_id: int
    expected: List[int]
    visited: List[int]
    hang: bool

    @property
    def ok(self) -> bool:
        """Every node of the path is executed (loops may run extra iterations)"""
        return not self.hang and set(self.expected) <= set(self.visited)

    @property
    def exact(self) -> bool:
        """Execution visits exactly the path's nodes"""
        return not self.hang and self.expected == self.visited


@dataclass
class ProgramReport:
    missing_nodes: List[int] = field(default_factory=list)
    duplicated_nodes: List[int] = field(default_factory=list)
    compile_error: str = ""
    paths: List[PathResult] = field(default_factory=list)
    paths_without_inputs: int = 0

    @property
    def hangs(self) -> List[PathResult]:
        return [p for p in self.paths if p.hang]

    @property
    def wrong_paths(self) -> List[PathResult]:
        return [p for p in self.paths if not p.hang and not p.ok]


def check_program(code: str, paths: Dict[str, Any]) -> ProgramReport:
    """Compile instrumented code and run every test input"""
    report = ProgramReport()
    params = paths.get("function_parameters", [])
    test_paths = paths.get("test_paths", [])

    code_ids = [int(x) for x in NODE_ID_RE.findall(code)]
    path_ids = set(itertools.chain.from_iterable(t["nodes"] for t in test_paths))
    report.missing_nodes = sorted(path_ids - set(code_ids))
    report.duplicated_nodes = sorted(n for n, c in Counter(code_ids).items() if c > 1)

    instrumented = TRACE_PRELUDE + NODE_ID_RE.sub(r"__ff_trace(\1);", code)
    if "int main(" not in instrumented:
        args = ", ".join(f"atoi(argv[{i + 1}])" for i in range(len(params)))
        instrumented += f"\nint main(int argc, char **argv) {{ (void)argc; foo({args}); return 0; }}\n"

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "prog.c"
        binary = Path(tmp) / "prog"
        src.write_text(instrumented)
        compiled = subprocess.run(
            [GCC, "-w", "-O0", "-fwrapv", "-o", str(binary), str(src)],
            capture_output=True, text=True,
        )
        if compiled.returncode != 0:
            report.compile_error = compiled.stderr.strip()
            return report

        for t in test_paths:
            inputs = t.get("test_inputs")
            if not inputs:
                report.paths_without_inputs += 1
                continue
            argv = [str(inputs.get(name, 0)) for name in params]
            run = subprocess.run([str(binary), *argv], capture_output=True, text=True, timeout=10)
            lines = run.stdout.split()
            visited = sorted({int(x) for x in lines if x.isdigit()})
            expected = sorted(set(t["nodes"]) & set(code_ids))
            report.paths.append(PathResult(t["path_id"], expected, visited, "HANG" in lines))
    return report
