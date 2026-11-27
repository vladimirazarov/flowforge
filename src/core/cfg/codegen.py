"""Structured C code generation directly from the CFG

The CFG produced by FlowBuilder is always structured: every branch node has
`true`/`false` successors that rejoin at the branch's immediate postdominator,
and every loop header has a `loop` successor (the body, which eventually jumps
back to the header) and an `exit` successor. That makes it possible to print
the program by walking the graph itself, so the emitted C code always matches
the CFG node for node, including empty branches and merge (latch) nodes.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set, TYPE_CHECKING

import networkx as nx

from src.config.config import config
from src.core.cfg_content.operation import DeclarationOperation
from src.core.nodes.cfg_basic_block_node import CFGBasicBlockNode
from src.core.nodes.cfg_jump_node import CFGForLoopJump

if TYPE_CHECKING:
    from src.core.cfg.cfg import CFG
    from src.core.cfg.cfg_context import CFGContext

__author__ = "Vladimir Azarov"
__email__ = "azarov.swe@gmail.com"
__version__ = "1.0.0"
__license__ = "MIT"

INDENT = "    "
DEFAULT_LOOP_VAR_NAMES = ["i", "j", "k", "l", "m", "n"]


class CodegenError(RuntimeError):
    """Raised when the CFG is not in the structured form the generator expects"""


class _CodeGenerator:
    def __init__(self, cfg: CFG):
        if cfg.entry_node is None or cfg.exit_node is None:
            raise CodegenError("CFG has no entry or exit node")
        self.cfg = cfg
        self.graph = cfg.graph
        self.emitted: Set[CFGBasicBlockNode] = set()
        self.ipdom: Dict[CFGBasicBlockNode, CFGBasicBlockNode] = nx.immediate_dominators(
            self.graph.reverse(copy=False), cfg.exit_node
        )
        self.loop_var_names = self._available_loop_var_names()
        self.loop_depth = 0

    def _available_loop_var_names(self) -> List[str]:
        configured = getattr(config.complexity_tuner, "for_loop_variable_names", None) or DEFAULT_LOOP_VAR_NAMES
        taken = {v.name for v in self.cfg.context.used_variables}
        return [n for n in configured if n not in taken]

    def _successor_by_label(self, node: CFGBasicBlockNode, label: str) -> Optional[CFGBasicBlockNode]:
        for succ in self.graph.successors(node):
            if self.cfg.get_edge_label(node, succ) == label:
                return succ
        return None

    def _condition(self, node: CFGBasicBlockNode) -> str:
        expression = node.jump.expression if node.jump else None
        return expression.to_c() if expression is not None else "/* condition? */"

    def _ops(self, node: CFGBasicBlockNode, indent: str, role_label: Optional[str],
             include=lambda op: True) -> List[str]:
        lines: List[str] = []
        if config.developer_options.log_branch_labels_in_code and role_label:
            lines.append(f"{indent}/* {role_label} */")
        if config.developer_options.log_node_ids_in_code:
            lines.append(f"{indent}/* Node ID: {node.node_id} */")
        if node.instructions:
            lines.extend(f"{indent}{op.to_c()}" for op in node.instructions.operations if include(op))
        return lines

    def emit_sequence(self, node: Optional[CFGBasicBlockNode], stop: Optional[CFGBasicBlockNode],
                      level: int, role_label: Optional[str] = None) -> List[str]:
        """Emit nodes starting at `node` until `stop` (exclusive) is reached"""
        lines: List[str] = []
        while node is not None and node is not stop:
            if node in self.emitted:
                raise CodegenError(f"Node {node.node_id} reached twice during code generation")
            self.emitted.add(node)
            indent = INDENT * level

            body = self._successor_by_label(node, "loop")
            if body is not None:
                lines += self._emit_loop(node, body, level, role_label)
                header, node = node, self._successor_by_label(node, "exit")
                if node is None:
                    raise CodegenError(f"Loop header {header.node_id} has no exit edge")
                role_label = "LOOP EXIT"
                continue

            true_succ = self._successor_by_label(node, "true")
            if true_succ is not None:
                lines += self._ops(node, indent, role_label)
                lines += self._emit_branch(node, true_succ, level)
                node = self.ipdom[node]
                role_label = None
                continue

            lines += self._ops(node, indent, role_label)
            successors = list(self.graph.successors(node))
            if len(successors) > 1:
                raise CodegenError(f"Node {node.node_id} has {len(successors)} unlabeled successors")
            node = successors[0] if successors else None
            role_label = None
        return lines

    def _emit_branch(self, node: CFGBasicBlockNode, true_succ: CFGBasicBlockNode, level: int) -> List[str]:
        indent = INDENT * level
        merge = self.ipdom[node]
        false_succ = next((s for s in self.graph.successors(node) if s is not true_succ), None)
        condition = self._condition(node)
        lines: List[str] = []
        if true_succ is merge:
            # Only the false side has code: invert the test instead of printing an empty block
            lines.append(f"{indent}if (!({condition})) {{")
            lines += self.emit_sequence(false_succ, merge, level + 1, "FALSE BRANCH")
            lines.append(f"{indent}}}")
            return lines
        lines.append(f"{indent}if ({condition}) {{")
        lines += self.emit_sequence(true_succ, merge, level + 1, "TRUE BRANCH")
        if false_succ is not None and false_succ is not merge:
            lines.append(f"{indent}}} else {{")
            lines += self.emit_sequence(false_succ, merge, level + 1, "FALSE BRANCH")
        lines.append(f"{indent}}}")
        return lines

    def _emit_loop(self, header: CFGBasicBlockNode, body: CFGBasicBlockNode, level: int,
                   role_label: Optional[str]) -> List[str]:
        indent = INDENT * level
        condition = self._condition(header)
        is_declaration = lambda op: isinstance(op, DeclarationOperation)
        per_iteration_ops = [op for op in (header.instructions.operations if header.instructions else [])
                             if not is_declaration(op)]

        # Declarations belong before the loop, everything else runs on every condition check
        lines = self._ops(header, indent, role_label, include=is_declaration)
        self.loop_depth += 1
        if per_iteration_ops:
            lines.append(f"{indent}while (1) {{")
            lines += [f"{indent}{INDENT}{op.to_c()}" for op in per_iteration_ops]
            lines.append(f"{indent}{INDENT}if (!({condition})) break;")
        elif isinstance(header.jump, CFGForLoopJump) and self.loop_depth <= len(self.loop_var_names):
            var = self.loop_var_names[self.loop_depth - 1]
            lines.append(f"{indent}for (int {var} = 0; {condition}; {var}++) {{")
        else:
            lines.append(f"{indent}while ({condition}) {{")
        lines += self.emit_sequence(body, header, level + 1, "LOOP BODY")
        lines.append(f"{indent}}}")
        self.loop_depth -= 1
        return lines


def _signature(context: Optional[CFGContext]) -> str:
    params = []
    if context and context.used_parameters:
        for param in sorted(context.used_parameters, key=lambda v: v.name):
            c_type = "int" if param.type.value == "bool" else param.type.value
            params.append(f"{c_type} {param.name}")
    name = "foo" if params else "main"
    return f"int {name}({', '.join(params)}) {{"


def generate_c_code(cfg: CFG, context: Optional[CFGContext] = None) -> str:
    """Generate a C function whose control flow mirrors `cfg` exactly"""
    generator = _CodeGenerator(cfg)
    lines = [_signature(context or cfg.context)]
    lines += generator.emit_sequence(cfg.entry_node, None, 1)
    missing = set(cfg.graph.nodes) - generator.emitted
    if missing:
        raise CodegenError(f"Nodes not reachable by structured walk: {sorted(n.node_id for n in missing)}")
    lines.append("}")
    return "\n".join(lines) + "\n"
