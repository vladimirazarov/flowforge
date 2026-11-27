"""Symbolic execution of a test path with node operations

Earlier stages solve a path's edge conditions over the parameter values at
function entry. Once operations are placed in the nodes, those values change
along the path (assignments, loop counters, ...), so the entry-time solution may
drive the program somewhere else. This module re-derives test inputs by
executing the path symbolically: every operation updates a symbolic store, every
edge condition is evaluated against the current store, and Z3 solves for the
parameter values at entry.

Arithmetic uses 32-bit bit-vectors, matching C `int` (two's complement wraparound,
truncating division, remainder with the sign of the dividend). Division by zero
and INT_MIN / -1 are excluded from solutions.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, TYPE_CHECKING

import networkx as nx
import z3

from src.core.cfg_content.expression import (
    ArithmeticExpression, ComparisonExpression, Constant, Expression,
    LogicalExpression, VariableExpression,
)
from src.core.cfg_content.operation import (
    ArithmeticOperation, DeclarationOperation, LogicalOperation, Operation,
    ReturnOperation, UnaryOperation,
)
from src.core.cfg_content.operator import (
    ArithmeticOperator, ComparisonOperator, LogicalOperator, UnaryOperator,
)

if TYPE_CHECKING:
    from src.core.cfg.cfg import CFG
    from src.core.nodes.cfg_basic_block_node import CFGBasicBlockNode

__author__ = "Vladimir Azarov"
__email__ = "azarov.swe@gmail.com"
__version__ = "1.0.0"
__license__ = "MIT"

INT_BITS = 32
INT_MIN = -(2 ** (INT_BITS - 1))
SOLVER_TIMEOUT_MS = 5000
# Prefer small, readable inputs; fall back to the full int range if needed
INPUT_BOUNDS: Sequence[Optional[int]] = (100, None)
# Extra iterations a loop may take beyond the path (0 = follow the path exactly)
LOOP_UNROLL_STEPS: Sequence[int] = (0, 3, 10)
# Unroll bound for loops entered inside an extra iteration (keeps formulas small)
NESTED_UNROLL = 4


class UnsupportedConstruct(Exception):
    """An operation or expression the executor cannot model"""


class _PathExecutor:
    def __init__(self, ctx: z3.Context, params: List[str]):
        self.ctx = ctx
        self.inputs = {name: z3.BitVec(name, INT_BITS, ctx=ctx) for name in params}
        self.store: Dict[str, z3.BitVecRef] = dict(self.inputs)
        self.constraints: List[z3.BoolRef] = []
        # Constraints only apply on executions that actually reach the current point
        self.guard: z3.BoolRef = z3.BoolVal(True, ctx=ctx)

    def require(self, condition: z3.BoolRef) -> None:
        self.constraints.append(z3.Implies(self.guard, condition))

    def guarded(self, condition: z3.BoolRef, action) -> None:
        """Run `action` only on executions where `condition` holds"""
        before, outer_guard = dict(self.store), self.guard
        self.guard = z3.And(outer_guard, condition)
        action()
        after = self.store
        self.store = {
            name: z3.If(condition, after.get(name, before.get(name, self.const(0))),
                        before.get(name, self.const(0)))
            for name in set(before) | set(after)
        }
        self.guard = outer_guard

    def const(self, value: int) -> z3.BitVecRef:
        return z3.BitVecVal(value, INT_BITS, ctx=self.ctx)

    def to_int(self, value: z3.ExprRef) -> z3.BitVecRef:
        if z3.is_bool(value):
            return z3.If(value, self.const(1), self.const(0))
        return value

    def to_bool(self, value: z3.ExprRef) -> z3.BoolRef:
        if z3.is_bool(value):
            return value
        return value != self.const(0)

    def read(self, name: str) -> z3.BitVecRef:
        if name not in self.store:
            # Read before any assignment: generated code initializes locals to 0
            self.store[name] = self.const(0)
        return self.store[name]

    def arith(self, op: ArithmeticOperator, left: z3.BitVecRef, right: z3.BitVecRef) -> z3.BitVecRef:
        if op == ArithmeticOperator.ADD:
            return left + right
        if op == ArithmeticOperator.SUB:
            return left - right
        if op == ArithmeticOperator.MUL:
            return left * right
        if op in (ArithmeticOperator.DIV, ArithmeticOperator.MOD):
            # Undefined behaviour in C: keep it out of generated inputs
            self.require(right != self.const(0))
            self.require(z3.Not(z3.And(left == self.const(INT_MIN), right == self.const(-1))))
            return left / right if op == ArithmeticOperator.DIV else z3.SRem(left, right)
        raise UnsupportedConstruct(f"arithmetic operator {op}")

    def eval(self, expr: Expression) -> z3.ExprRef:
        if isinstance(expr, Constant):
            if isinstance(expr.value, bool):
                return z3.BoolVal(expr.value, ctx=self.ctx)
            return self.const(int(expr.value))
        if isinstance(expr, VariableExpression):
            return self.read(expr.variable.name)
        if isinstance(expr, ArithmeticExpression):
            left = self.to_int(self.eval(expr.left))
            right = self.to_int(self.eval(expr.right))
            return self.arith(expr.operator, left, right)
        if isinstance(expr, ComparisonExpression):
            left = self.to_int(self.eval(expr.left))
            right = self.to_int(self.eval(expr.right))
            return {
                ComparisonOperator.GREATER: lambda: left > right,
                ComparisonOperator.GREATER_EQUAL: lambda: left >= right,
                ComparisonOperator.LESS: lambda: left < right,
                ComparisonOperator.LESS_EQUAL: lambda: left <= right,
                ComparisonOperator.EQUAL: lambda: left == right,
                ComparisonOperator.NOT_EQUAL: lambda: left != right,
            }[expr.operator]()
        if isinstance(expr, LogicalExpression):
            operands = [self.to_bool(self.eval(o)) for o in expr.operands]
            if expr.operator == LogicalOperator.NOT:
                return z3.Not(operands[0])
            if expr.operator == LogicalOperator.AND:
                return z3.And(*operands)
            return z3.Or(*operands)
        raise UnsupportedConstruct(f"expression {type(expr).__name__}")

    def execute(self, op: Operation) -> None:
        name = op.variable.name
        if isinstance(op, ReturnOperation):
            return
        if isinstance(op, DeclarationOperation):
            if name in self.store:
                # Declarations sit before a loop in C; revisiting the header must not reset them
                return
            self.store[name] = self.to_int(self.eval(op.expression)) if op.expression is not None else self.const(0)
            return
        if isinstance(op, ArithmeticOperation):
            value = self.to_int(self.eval(op.expression))
            if op.operator != ArithmeticOperator.ASSIGN:
                value = self.arith(op.operator, self.read(name), value)
            self.store[name] = value
            return
        if isinstance(op, LogicalOperation):
            value = self.to_bool(self.eval(op.expression))
            if op.operator == LogicalOperator.AND:
                value = z3.And(self.to_bool(self.read(name)), value)
            elif op.operator == LogicalOperator.OR:
                value = z3.Or(self.to_bool(self.read(name)), value)
            elif op.operator == LogicalOperator.NOT:
                value = z3.Not(value)
            self.store[name] = self.to_int(value)
            return
        if isinstance(op, UnaryOperation):
            current = self.read(name)
            self.store[name] = {
                UnaryOperator.INCREMENT: lambda: current + 1,
                UnaryOperator.DECREMENT: lambda: current - 1,
                UnaryOperator.NEGATE: lambda: -current,
                UnaryOperator.NOT: lambda: self.to_int(current == self.const(0)),
            }[op.operator]()
            return
        raise UnsupportedConstruct(f"operation {type(op).__name__}")


def immediate_postdominators(cfg: CFG) -> Dict[CFGBasicBlockNode, CFGBasicBlockNode]:
    return nx.immediate_dominators(cfg.graph.reverse(copy=False), cfg.exit_node)


def _successor_by_label(cfg: CFG, node: CFGBasicBlockNode, label: str) -> Optional[CFGBasicBlockNode]:
    for succ in cfg.graph.successors(node):
        if cfg.get_edge_label(node, succ) == label:
            return succ
    return None


def _has_runtime_ops(node: CFGBasicBlockNode) -> bool:
    ops = node.instructions.operations if node.instructions else []
    return any(not isinstance(op, (DeclarationOperation, ReturnOperation)) for op in ops)


class _PathRunner:
    """Executes a node sequence; loops may take extra iterations before exiting"""

    def __init__(self, cfg: CFG, executor: _PathExecutor, extra_iterations: int, ipdom=None):
        self.cfg = cfg
        self.ex = executor
        self.extra_iterations = extra_iterations
        self.ipdom = ipdom if ipdom is not None else immediate_postdominators(cfg)

    def edge(self, u: CFGBasicBlockNode, v: CFGBasicBlockNode) -> None:
        data = self.cfg.graph.get_edge_data(u, v) or {}
        condition = data.get("condition")
        if condition is not None:
            self.ex.require(self.ex.to_bool(self.ex.eval(condition)))

    def ops(self, node: CFGBasicBlockNode) -> None:
        if node.instructions:
            for op in node.instructions.operations:
                self.ex.execute(op)

    def run(self, seq: Sequence[CFGBasicBlockNode]) -> None:
        k = 0
        while k < len(seq):
            node = seq[k]
            self.ops(node)
            if k + 1 == len(seq):
                return
            nxt = seq[k + 1]
            body_entry = _successor_by_label(self.cfg, node, "loop")
            back = next((j for j in range(k + 1, len(seq)) if seq[j] is node), None)
            if nxt is body_entry and back is not None:
                body = list(seq[k + 1:back])
                self.iteration(node, body)
                exit_node = _successor_by_label(self.cfg, node, "exit")
                if (back + 1 < len(seq) and seq[back + 1] is exit_node
                        and self.extra_iterations and not _has_runtime_ops(node)):
                    self.repeat(node, body)
                k = back
                continue
            self.edge(node, nxt)
            k += 1

    def iteration(self, header: CFGBasicBlockNode, body: List[CFGBasicBlockNode]) -> None:
        self.edge(header, body[0])
        self.run(body)
        self.edge(body[-1], header)

    def condition(self, u: CFGBasicBlockNode, v: CFGBasicBlockNode) -> Optional[z3.BoolRef]:
        expression = (self.cfg.graph.get_edge_data(u, v) or {}).get("condition")
        return None if expression is None else self.ex.to_bool(self.ex.eval(expression))

    def repeat(self, header: CFGBasicBlockNode, body: List[CFGBasicBlockNode]) -> None:
        """Let the loop run more iterations before the exit the path takes

        Extra iterations execute the whole loop body with every branch modelled,
        so each of them may take a different route than the one in the path
        """
        self.unrolled_loop(header, body[0], self.extra_iterations, must_exit=False)

    def unrolled_loop(self, header: CFGBasicBlockNode, body_entry: CFGBasicBlockNode,
                      iterations: int, must_exit: bool) -> None:
        active = z3.BoolVal(True, ctx=self.ex.ctx)
        for _ in range(iterations):
            self.ops(header)
            loop_condition = self.condition(header, body_entry)
            if loop_condition is None:
                return
            active = z3.And(active, loop_condition)
            self.ex.guarded(active, lambda: self.region(body_entry, header))
        if must_exit:
            # A loop inside an extra iteration has to finish within the bound
            self.ops(header)
            loop_condition = self.condition(header, body_entry)
            if loop_condition is not None:
                self.ex.require(z3.Not(z3.And(active, loop_condition)))

    def region(self, node: Optional[CFGBasicBlockNode], stop: CFGBasicBlockNode) -> None:
        """Execute every route from `node` up to `stop` (structured CFG walk)"""
        while node is not None and node is not stop:
            body_entry = _successor_by_label(self.cfg, node, "loop")
            if body_entry is not None:
                self.unrolled_loop(node, body_entry, min(self.extra_iterations, NESTED_UNROLL), must_exit=True)
                node = _successor_by_label(self.cfg, node, "exit")
                continue
            self.ops(node)
            true_succ = _successor_by_label(self.cfg, node, "true")
            if true_succ is not None:
                merge = self.ipdom[node]
                false_succ = next((n for n in self.cfg.graph.successors(node) if n is not true_succ), None)
                taken = self.condition(node, true_succ)
                if taken is None:
                    raise UnsupportedConstruct(f"branch {node.node_id} without condition")
                self.ex.guarded(taken, lambda: self.region(true_succ, merge))
                self.ex.guarded(z3.Not(taken), lambda: self.region(false_succ, merge))
                node = merge
                continue
            successors = list(self.cfg.graph.successors(node))
            node = successors[0] if successors else None


def solve_path_inputs(cfg: CFG, nodes: Sequence[CFGBasicBlockNode], params: List[str]) -> Optional[Dict[str, int]]:
    """Find parameter values whose execution follows `nodes`

    The exact path is tried first. If it is infeasible, loops are allowed to run
    the last iteration listed in the path a few more times before exiting, which
    still covers every node and edge of the path. Returns a mapping for every
    parameter, or None if no input was found (or Z3 hit the timeout)
    """
    ipdom = immediate_postdominators(cfg)
    for extra_iterations in LOOP_UNROLL_STEPS:
        ctx = z3.Context()
        executor = _PathExecutor(ctx, params)
        _PathRunner(cfg, executor, extra_iterations, ipdom).run(nodes)
        for bound in INPUT_BOUNDS:
            solver = z3.Solver(ctx=ctx)
            solver.set("timeout", SOLVER_TIMEOUT_MS)
            solver.add(*executor.constraints)
            if bound is not None:
                for var in executor.inputs.values():
                    solver.add(var >= executor.const(-bound), var <= executor.const(bound))
            if solver.check() == z3.sat:
                model = solver.model()
                return {
                    name: model.eval(var, model_completion=True).as_signed_long()
                    for name, var in executor.inputs.items()
                }
    return None


def solve_all_paths(cfg: CFG) -> None:
    """Recompute inputs of every test path, taking node operations into account"""
    if not cfg.test_paths:
        return
    params = sorted(p.name for p in cfg.context.used_parameters)
    for path in cfg.test_paths:
        try:
            inputs = solve_path_inputs(cfg, path.nodes, params)
        except UnsupportedConstruct:
            # Keep the entry-time solution from the condition stage
            continue
        path.test_inputs = inputs
        path.is_feasible = inputs is not None
