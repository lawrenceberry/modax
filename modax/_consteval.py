"""``consteval`` for the CPU target: literals and unrolled loops by rewriting a function's source.

On CUDA the kernels unroll with numba-cuda-mlir's experimental ``consteval``
(:mod:`modax._codegen`), an AST transform that package applies when it
compiles a function. Plain numba has no such transform, and numba-cuda-mlir
has no macOS build, so the CPU target applies this one before it hands a
function to ``numba.njit`` (:func:`modax._target.cuda.jit`). It covers the
forms modax, DISCO-EB and DISCO-CMB write:

* ``consteval(expr)`` becomes the value of ``expr``, evaluated in the
  function's globals and closure: a literal when the value is a number, a
  string, ``None`` or a tuple of those, and otherwise a name bound to the
  object in the rewritten function's globals;
* ``name = consteval(expr)`` also makes ``name`` known to the expressions
  after it;
* ``for target in consteval(iterable):`` copies the body once per item with
  the target's names replaced by the item's values, and ``target`` may be a
  nested tuple;
* an ``if`` whose test is then a literal keeps the branch it selects.

``with consteval():`` blocks and ``current_target_options()`` are not
supported, and neither is ``break`` or ``continue`` in an unrolled loop.
The rewritten function reads its closure's values as globals, as
numba-cuda-mlir's does, so it sees them as they are when it is rewritten.
"""

from __future__ import annotations

import ast
import copy
import inspect
import textwrap
import types
from typing import Any, Callable

NAMES = frozenset({"consteval", "literally"})
_LITERALS = (int, float, str, bool, type(None), bytes)


class ConstevalError(Exception):
    """A ``consteval`` expression that cannot be evaluated when the function is rewritten."""


def consteval(value: Any = None) -> Any:
    """The marker the rewrite replaces. Calling it means a function was compiled without the rewrite."""
    raise RuntimeError(
        "consteval() was not rewritten: compile the function with modax's cuda.jit"
    )


def uses_consteval(function: Callable[..., Any]) -> bool:
    """Whether ``function``'s own code names ``consteval``."""
    code = getattr(function, "__code__", None)
    return code is not None and not NAMES.isdisjoint(code.co_names)


def _is_literal(value: Any) -> bool:
    if isinstance(value, tuple):
        return all(_is_literal(v) for v in value)
    return isinstance(value, _LITERALS)


def _is_marker(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    called = node.func
    if isinstance(called, ast.Name):
        return called.id in NAMES
    return isinstance(called, ast.Attribute) and called.attr in NAMES


class _Substitute(ast.NodeTransformer):
    """Replace the loads of some names with expressions."""

    def __init__(self, replacements: dict[str, ast.expr]):
        self.replacements = replacements

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.replacements:
            return ast.copy_location(copy.deepcopy(self.replacements[node.id]), node)
        return node


class _Rewrite(ast.NodeTransformer):
    def __init__(self, function: types.FunctionType):
        self.scope: dict[str, Any] = dict(function.__globals__)
        for name, cell in zip(
            function.__code__.co_freevars, function.__closure__ or ()
        ):
            try:
                self.scope[name] = cell.cell_contents
            except ValueError:  # a cell not yet filled
                pass
        self.stored: dict[str, Any] = {}
        self.changed = False

    # -- values ------------------------------------------------------------------------

    def _evaluate(self, node: ast.expr) -> Any:
        source = ast.unparse(node)
        try:
            return eval(source, {**self.scope, **self.stored})  # noqa: S307
        except Exception as exc:
            raise ConstevalError(f"cannot evaluate consteval({source}): {exc}") from exc

    def _expression(self, value: Any) -> ast.expr:
        """``value`` as source: a literal, or a name bound to it."""
        if _is_literal(value):
            return ast.Constant(value=value)
        name = f"__consteval_{len(self.stored)}__"
        self.stored[name] = value
        return ast.Name(id=name, ctx=ast.Load())

    def _value_of(self, node: ast.expr) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        return self.stored[node.id]  # ty: ignore[unresolved-attribute]

    def _marker(self, node: ast.Call) -> ast.expr:
        if len(node.args) != 1 or node.keywords:
            raise ConstevalError("consteval takes one positional argument")
        self.changed = True
        return ast.copy_location(self._expression(self._evaluate(node.args[0])), node)

    # -- statements --------------------------------------------------------------------

    def _statements(self, statements: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for statement in statements:
            result = self._statement(statement)
            out.extend(result if isinstance(result, list) else [result])
        return out

    def _statement(self, statement: ast.stmt) -> ast.stmt | list[ast.stmt]:
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and _is_marker(statement.value)
        ):
            statement.value = self._marker(statement.value)  # ty: ignore[invalid-argument-type]
            self.scope[statement.targets[0].id] = self._value_of(statement.value)
            return statement
        if isinstance(statement, ast.For) and _is_marker(statement.iter):
            return self._unroll(statement)
        if isinstance(statement, ast.With) and any(
            _is_marker(item.context_expr) for item in statement.items
        ):
            raise ConstevalError(
                "'with consteval():' is not supported on the CPU target"
            )
        return self.visit(statement)

    def _bind(self, target: ast.expr, value: Any) -> dict[str, Any]:
        if isinstance(target, ast.Name):
            return {target.id: value}
        if not isinstance(target, (ast.Tuple, ast.List)):
            raise ConstevalError(
                f"an unrolled loop's target is a name or a tuple of names, not {ast.unparse(target)}"
            )
        values = list(value)
        if len(values) != len(target.elts):
            raise ConstevalError(
                f"cannot unpack {len(values)} values into {ast.unparse(target)}"
            )
        bound: dict[str, Any] = {}
        for element, element_value in zip(target.elts, values):
            bound.update(self._bind(element, element_value))
        return bound

    def _unroll(self, loop: ast.For) -> list[ast.stmt]:
        for statement in loop.body:
            for node in ast.walk(statement):
                if isinstance(node, (ast.Break, ast.Continue)):
                    raise ConstevalError(
                        "an unrolled loop cannot hold break or continue"
                    )
        call = loop.iter
        assert isinstance(call, ast.Call)
        if len(call.args) != 1 or call.keywords:
            raise ConstevalError("consteval takes one positional argument")
        items = list(self._evaluate(call.args[0]))
        self.changed = True
        out: list[ast.stmt] = []
        for item in items:
            outer = dict(self.scope)
            bound = self._bind(loop.target, item)
            self.scope.update(bound)
            substitute = _Substitute(
                {name: self._expression(value) for name, value in bound.items()}
            )
            for statement in loop.body:
                copied = substitute.visit(copy.deepcopy(statement))
                ast.fix_missing_locations(copied)
                result = self._statement(copied)
                out.extend(result if isinstance(result, list) else [result])
            self.scope = outer
        return out

    # -- the tree ----------------------------------------------------------------------

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.body = self._statements(node.body) or [ast.Pass()]
        return node

    def visit_If(self, node: ast.If) -> Any:
        node.test = self.visit(node.test)
        if isinstance(node.test, ast.Constant):
            # only the branch the literal selects is rewritten, and kept
            self.changed = True
            return self._statements(node.body if node.test.value else node.orelse)
        node.body = self._statements(node.body) or [ast.Pass()]
        node.orelse = self._statements(node.orelse)
        return node

    def visit_For(self, node: ast.For) -> ast.AST:
        node.iter = self.visit(node.iter)
        node.body = self._statements(node.body) or [ast.Pass()]
        node.orelse = self._statements(node.orelse)
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        node.test = self.visit(node.test)
        node.body = self._statements(node.body) or [ast.Pass()]
        node.orelse = self._statements(node.orelse)
        return node

    def visit_With(self, node: ast.With) -> ast.AST:
        node.body = self._statements(node.body) or [ast.Pass()]
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        node = self.generic_visit(node)  # ty: ignore[invalid-assignment]
        return self._marker(node) if _is_marker(node) else node


def rewrite(function: types.FunctionType) -> types.FunctionType:
    """``function`` with its ``consteval`` calls evaluated and its ``consteval`` loops unrolled.

    Returns ``function`` itself when its source cannot be read or nothing in
    it changes. The rewritten source is kept as ``__consteval_source__``.

    Raises:
        ConstevalError: An expression cannot be evaluated, or a form is not
            supported.
    """
    try:
        source = textwrap.dedent(inspect.getsource(function))
        tree = ast.parse(source)
    except (OSError, TypeError, SyntaxError):
        return function
    definition = tree.body[0]
    if not isinstance(definition, ast.FunctionDef):
        return function
    definition.decorator_list = []
    rewriter = _Rewrite(function)
    rewriter.visit(definition)
    if not rewriter.changed:
        return function
    # empty statements a pruned branch leaves (a bare literal) would be harmless: none are made
    ast.fix_missing_locations(tree)
    text = ast.unparse(tree)
    code = compile(tree, inspect.getfile(function), "exec")
    inner = next(
        c
        for c in code.co_consts
        if isinstance(c, types.CodeType) and c.co_name == function.__name__
    )
    # the closure's values become globals: the recompiled code has no cells
    namespace = dict(function.__globals__)
    for name, cell in zip(function.__code__.co_freevars, function.__closure__ or ()):
        try:
            namespace[name] = cell.cell_contents
        except ValueError:
            pass
    namespace.update(rewriter.stored)
    rewritten = types.FunctionType(
        inner, namespace, function.__name__, function.__defaults__
    )
    rewritten.__qualname__ = function.__qualname__
    rewritten.__module__ = function.__module__
    rewritten.__doc__ = function.__doc__
    rewritten.__kwdefaults__ = function.__kwdefaults__
    rewritten.__consteval_source__ = text  # ty: ignore[unresolved-attribute]
    return rewritten
