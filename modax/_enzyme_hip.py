"""Enzyme's forward sweeps on the HIP target, linked into the kernels as LLVM bitcode.

``numba.hip`` lowers a device function with llvmlite, as numba's CPU target
does, and only then hands the IR to ROCm's LLVM. So the IR Enzyme needs is
there for the taking, in the dialect the LLVM 15 tools of
:mod:`modax._enzyme_cpu` read, and this module differentiates the device's
own code:

1. ``entry(out, y, t, p)``, which calls the user's function and stores what
   it returns, compiles as a HIP device function for 1-D float64 arrays. Its
   module and those of everything it calls are numba.hip's, unprocessed
   (:func:`_lowered`).
2. The device library's maths (``NUMBA_HIP__ZL3sind``) is renamed to the libm
   names Enzyme has derivatives for, and the stack address space is taken
   out of the data layout, so that Enzyme's own allocas need no casts.
   LLVM's ``O3`` then runs over the function (:data:`PREPASSES`), as
   numba-enzyme runs it on CUDA.
3. A driver states which arguments move (:func:`_first_driver`), and
   ``opt -passes=enzyme`` writes the sweep. The second order is Enzyme again,
   forward over that sweep (:func:`_second_driver`), as on CUDA and the CPU.
4. The result goes back to the device's conventions (:func:`_retarget`):
   maths to the device library, with LLVM's intrinsics for the functions
   AMD's backend has no instruction for; every alloca to address space 5
   behind a cast; the data layout and the architecture's function
   attributes restored; definitions renamed apart and made internal.
5. The module is serialised as bitcode, which ROCm's newer LLVM upgrades as
   it reads, and added to the code library of the device function that
   calls the sweep. numba.hip links it with the kernel.

The calling conventions are modax's: ``tangent(out, y, t, p, dy, dt, dp)``
and ``second(out, y, t, p, u_y, u_t, u_p, v_y, v_t, v_p, w_y, w_t, w_p)``,
one direction per call.

Requirements: numba 0.61 and llvmlite 0.44, whose IR the LLVM 15 tools read,
and those tools with the Enzyme plugin (:func:`modax._enzyme_cpu.find_tools`:
the ``numba-enzyme-cuda`` wheel carries them on Linux). :func:`unavailable`
says what is missing. An explicit solve with no derivative needs none of it.

Double precision only. Nothing here has run on an AMD device yet: the
pipeline is checked as far as ROCm's compiler takes a kernel without one
(``MODAX_HIP_ARCH``, ``tests/test_hip_target.py``).
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from modax._enzyme_cpu import (
    BUILDS,
    PREPASSES_ENV_VAR,
    EnzymeBuildError,
    EnzymeUnavailable,
    _check_array,
    _check_scalar,
    _check_tools,
    _counter,
    _label,
    _Lazy,
    _python_function,
    _run,
    _Work,
    tools,
)

_WRAPPER = "NUMBA_HIP__ZL"
"""How numba.hip names a device-library function: this, then its C++ mangling (``3sind``)."""

_LIBM = frozenset(
    """sin cos tan asin acos atan atan2 sinh cosh tanh asinh acosh atanh
    exp exp2 exp10 expm1 log log2 log10 log1p pow sqrt cbrt hypot erf erfc
    lgamma tgamma fabs floor ceil trunc round rint nearbyint fmod remainder
    copysign fmin fmax fdim fma""".split()
)
"""The device-library functions renamed for Enzyme, which knows them by their libm names."""

_NOT_INSTRUCTIONS = frozenset(
    "sin cos tan asin acos atan sinh cosh tanh exp exp2 exp10 log log2 log10 pow".split()
)
"""LLVM intrinsics AMD's backend cannot select in double: after Enzyme they call the device library."""

PREPASSES = "default<O3>,function(sroa,instcombine)"
"""What runs over the lowered function before Enzyme: numba-enzyme's pipeline on CUDA.

As numba lowers it, a function keeps its tuples in memory and indexes them
through integers Enzyme's type analysis cannot place, and it then refuses an
integer ``add`` as an "unknown binary operator".
``MODAX_ENZYME_PREPASSES`` replaces the pipeline, and an empty value runs
none.
"""

_ARRAY = "i8*, i8*, i64, i64, double*, i64, i64"
"""A 1-D float64 array as numba passes it: meminfo, parent, nitems, itemsize, data, shape, stride."""

_STACK = 5
"""AMD's address space for a thread's stack."""


def unavailable() -> str | None:
    """Why Enzyme cannot run for the HIP target here, or ``None`` when it can."""
    import llvmlite
    import numba

    if not numba.__version__.startswith("0.61.") or not llvmlite.__version__.startswith(
        "0.44."
    ):
        return (
            f"numba {numba.__version__} / llvmlite {llvmlite.__version__} is installed, and "
            "the LLVM 15 tools read the IR of numba 0.61 / llvmlite 0.44"
        )
    try:
        _check_tools(tools())
    except EnzymeUnavailable as exc:
        return str(exc)
    return None


_REASON: list[str | None] = []


def _require() -> None:
    if not _REASON:
        _REASON.append(unavailable())
    reason = _REASON[0]
    if reason is not None:
        raise EnzymeUnavailable(
            f"the HIP target cannot differentiate here: {reason}. An explicit "
            "method (modax.Tsit5) with no derivative taken needs no Enzyme."
        )


# --- lowering -----------------------------------------------------------------------------


def _entry(fn: Any, n_out: int) -> Any:
    """``entry(out, y, t, p)``: ``fn``'s values stored into ``out``, as a HIP device function."""
    from modax._numba_common import as_cuda_device
    from modax._target import cuda

    lines = ["def entry(out, y, t, p):", "    r = fn(y, t, p)"]
    lines += [f"    out[{j}] = r[{j}]" for j in range(n_out)]
    scope: dict[str, Any] = {"fn": as_cuda_device(fn)}
    exec("\n".join(lines), scope)  # noqa: S102
    return cuda.jit(device=True)(scope["entry"])


def _lowered(fn: Any, n_out: int, label: str) -> tuple[str, str, str]:
    """numba.hip's IR of ``entry`` and all it calls, its symbol and the device's data layout."""
    import llvmlite.binding as llvm
    from numba.core import types

    from modax._target import hip_module

    HIPCodeLibrary = hip_module("codegen").HIPCodeLibrary
    array = types.Array(types.float64, 1, "C")
    compiled = _entry(fn, n_out).compile_device((array, array, types.float64, array))
    libraries, seen = [compiled.library], {id(compiled.library)}
    for library in HIPCodeLibrary._walk_linking_dependencies(compiled.library):
        if not isinstance(library, HIPCodeLibrary):
            raise EnzymeBuildError(
                f"{label}: it links {library!r}, and Enzyme differentiates only "
                "what numba.hip compiled from Python"
            )
        if id(library) not in seen:
            seen.add(id(library))
            libraries.append(library)
    linked, layout = None, ""
    for library in libraries:
        text = str(library._module)
        found = re.search(r'^target datalayout = "(.*)"$', text, flags=re.M)
        if found:
            layout = found.group(1)
            # Enzyme allocates with the layout's stack address space and
            # then uses the pointer as an ordinary one
            text = text.replace(layout, layout.replace(f"-A{_STACK}", ""))
        module = llvm.parse_assembly(text)
        if linked is None:
            linked = module
        else:
            linked.link_in(module)
    assert linked is not None
    for function in linked.functions:
        if function.is_declaration:
            name = _libm_name(function.name)
            if name is not None:
                function.name = name
    return str(linked), compiled.fndesc.llvm_func_name, layout


def _libm_name(symbol: str) -> str | None:
    """``sin`` for ``NUMBA_HIP__ZL3sind``: the libm name of a device-library function of doubles."""
    if not symbol.startswith(_WRAPPER):
        return None
    found = re.match(r"(\d+)", symbol[len(_WRAPPER) :])
    if found is None:
        return None
    start = len(_WRAPPER) + len(found.group(1))
    name = symbol[start : start + int(found.group(1))]
    arguments = symbol[start + int(found.group(1)) :]
    if name in _LIBM and arguments and set(arguments) == {"d"}:
        return name
    return None


def _device_name(symbol: str, n_arguments: int) -> str | None:
    """The device-library function a declaration left by Enzyme stands for, if any."""
    name = symbol
    found = re.fullmatch(r"llvm\.(\w+)\.f64", symbol)
    if found is not None:
        if found.group(1) not in _NOT_INSTRUCTIONS:
            return None
        name = found.group(1)
    elif symbol not in _LIBM:
        return None
    return f"{_WRAPPER}{len(name)}{name}{'d' * n_arguments}"


# --- the drivers --------------------------------------------------------------------------

_MARKERS = """@enzyme_dup = external global i32
@enzyme_const = external global i32
"""


def _array_arguments(data: str, shadow: str, count: str) -> str:
    """An array argument of ``entry`` for Enzyme: its data moves along ``shadow``, the rest is constant."""
    return (
        "i32 %con, i8* null, i32 %con, i8* null, "
        f"i32 %con, i64 {count}, i32 %con, i64 8, "
        f"i32 %dup, double* {data}, double* {shadow}, "
        f"i32 %con, i64 {count}, i32 %con, i64 8"
    )


_FIRST_ARGUMENTS = (
    "double* %out, double* %y, double* %dy, i64 %ny, double %t, double %dt, "
    "double* %p, double* %dp, i64 %np, double* %primal, i64 %nout"
)
_FIRST_TYPE = (
    "void (double*, double*, double*, i64, double, double, "
    "double*, double*, i64, double*, i64)"
)


def _first_driver(symbol: str, entry: str) -> str:
    """``entry(out, y, dy, ny, t, dt, p, dp, np, primal, nout)``: ``Df[(dy, dt, dp)]`` into ``out``.

    ``primal`` is scratch of ``nout`` values, where the function's own
    result goes. numba's calling convention returns through the first
    argument, and a function that returns ``None`` still stores a null there,
    so the driver gives it a slot of its own. Passing a null pointer made
    that store a write to address zero, which the device's compiler is free
    to treat as unreachable: the first kernels to call a sweep on an MI300X
    hung or rejected every step.
    """
    kind = f"i32 (i8*, {_ARRAY}, {_ARRAY}, double, {_ARRAY})"
    return f"""{_MARKERS}
declare i32 @"{symbol}"(i8*, {_ARRAY}, {_ARRAY}, double, {_ARRAY})
declare void @__enzyme_fwddiff(i8*, ...)

define void @{entry}({_FIRST_ARGUMENTS}) {{
entry:
  %dup = load i32, i32* @enzyme_dup, align 4
  %con = load i32, i32* @enzyme_const, align 4
  %returned = alloca i8*, align 8
  %slot = bitcast i8** %returned to i8*
  call void (i8*, ...) @__enzyme_fwddiff(i8* bitcast ({kind}* @"{symbol}" to i8*),
      i32 %con, i8* %slot,
      {_array_arguments("%primal", "%out", "%nout")},
      {_array_arguments("%y", "%dy", "%ny")},
      i32 %dup, double %t, double %dt,
      {_array_arguments("%p", "%dp", "%np")})
  ret void
}}
"""


def _second_driver(first: str, entry: str) -> str:
    """``entry``: Enzyme's forward sweep of the first-order sweep ``first``, ``D2f[u, v] + Df[w]`` into ``out``.

    The first-order sweep takes its primal arguments ``(y, t, p)`` and its
    direction ``u``. Moving the first along ``v`` and the second along ``w``
    gives the second derivative along ``(u, v)`` plus the first along ``w``.
    ``tmp``, ``primal`` and ``dprimal`` are scratch of ``nout`` values.
    """
    return f"""
declare void @__enzyme_fwddiff_second(i8*, ...)

define void @{entry}(double* %out, double* %y, double* %vy, double* %uy, double* %wy, i64 %ny,
                     double %t, double %vt, double %ut, double %wt,
                     double* %p, double* %vp, double* %up, double* %wp, i64 %np,
                     double* %tmp, double* %primal, double* %dprimal, i64 %nout) {{
entry:
  %dup = load i32, i32* @enzyme_dup, align 4
  %con = load i32, i32* @enzyme_const, align 4
  call void (i8*, ...) @__enzyme_fwddiff_second(i8* bitcast ({_FIRST_TYPE}* @{first} to i8*),
      i32 %dup, double* %tmp, double* %out,
      i32 %dup, double* %y, double* %vy, i32 %dup, double* %uy, double* %wy, i32 %con, i64 %ny,
      i32 %dup, double %t, double %vt, i32 %dup, double %ut, double %wt,
      i32 %dup, double* %p, double* %vp, i32 %dup, double* %up, double* %wp, i32 %con, i64 %np,
      i32 %dup, double* %primal, double* %dprimal, i32 %con, i64 %nout)
  ret void
}}
"""


_SECOND_TYPE = (
    "void (double*, double*, double*, double*, double*, i64, "
    "double, double, double, double, "
    "double*, double*, double*, double*, i64, double*, double*, double*, i64)"
)


def _third_driver(second: str, entry: str) -> str:
    """``entry``: Enzyme's forward sweep of the second-order sweep ``second``.

    The second-order sweep takes the point ``x = (y, t, p)`` and the
    directions ``v``, ``u`` and ``w``. Moving ``x`` along ``a``, ``v`` along
    ``c``, ``u`` along ``b`` and ``w`` along ``d`` gives ``D3f[u, v, a] +
    D2f[b, v] + D2f[u, c] + D2f[w, a] + Df[d]`` into ``out``. ``s0`` to
    ``s6`` are scratch of ``nout`` values: the second-order result, then
    that sweep's own three scratch arrays, each with its direction.
    """

    def group(suffix: str, kind: str) -> tuple[str, str]:
        declared, passed = [], []
        for primal, shadow in (("", "a"), ("v", "c"), ("u", "b"), ("w", "d")):
            declared += [f"{kind} %{primal}{suffix}", f"{kind} %{shadow}{suffix}"]
            passed.append(
                f"i32 %dup, {kind} %{primal}{suffix}, {kind} %{shadow}{suffix}"
            )
        return ", ".join(declared), ", ".join(passed)

    declared_y, passed_y = group("y", "double*")
    declared_t, passed_t = group("t", "double")
    declared_p, passed_p = group("p", "double*")
    scratch = ", ".join(f"double* %s{k}" for k in range(7))
    return f"""
declare void @__enzyme_fwddiff_third(i8*, ...)

define void @{entry}(double* %out, {declared_y}, i64 %ny,
                     {declared_t},
                     {declared_p}, i64 %np,
                     {scratch}, i64 %nout) {{
entry:
  %dup = load i32, i32* @enzyme_dup, align 4
  %con = load i32, i32* @enzyme_const, align 4
  call void (i8*, ...) @__enzyme_fwddiff_third(i8* bitcast ({_SECOND_TYPE}* @{second} to i8*),
      i32 %dup, double* %s0, double* %out,
      {passed_y}, i32 %con, i64 %ny,
      {passed_t},
      {passed_p}, i32 %con, i64 %np,
      i32 %dup, double* %s1, double* %s2, i32 %dup, double* %s3, double* %s4,
      i32 %dup, double* %s5, double* %s6, i32 %con, i64 %nout)
  ret void
}}
"""


# Dead loads of the activity markers and the declarations they leave would
# otherwise reach the device linker as undefined symbols.
_PASSES = "enzyme,function(dce),globaldce"


@dataclass(frozen=True)
class Sweep:
    """Enzyme's output for one function, before it is retargeted: IR text defining ``symbol``."""

    text: str
    symbol: str
    layout: str
    n_out: int
    label: str


def build_first_order(fn: Any, n_out: int) -> Sweep:
    """Lower ``fn`` for the device and run Enzyme over it (steps 1 to 3 of the module docstring)."""
    _require()
    label = _label(_python_function(fn))
    record: dict[str, Any] = {
        "what": "first order (hip)",
        "function": label,
        "n_out": n_out,
    }
    started = time.perf_counter()
    primal, symbol, layout = _lowered(fn, n_out, label)
    record["lower_s"] = time.perf_counter() - started
    entry = "modax_tangent"
    found = tools()
    prepasses = os.environ.get(PREPASSES_ENV_VAR, PREPASSES)
    with _Work(label + ".hip") as work:
        (work / "primal.ll").write_text(primal)
        if prepasses:
            _run(
                [str(found.opt), f"-passes={prepasses}", "-S",
                 str(work / "primal.ll"), "-o", str(work / "primal_opt.ll")],
                "prepasses", label, record,
            )  # fmt: skip
            (work / "primal_opt.ll").replace(work / "primal.ll")
        (work / "driver.ll").write_text(_first_driver(symbol, entry))
        _run(
            [str(found.llvm_link), str(work / "primal.ll"), str(work / "driver.ll"),
             "-S", "-o", str(work / "combined.ll")],
            "llvm-link", label, record,
        )  # fmt: skip
        _run(
            [str(found.opt), f"-load-pass-plugin={found.plugin}", f"-passes={_PASSES}",
             "-S", str(work / "combined.ll"), "-o", str(work / "enzyme.ll")],
            "enzyme", label, record,
        )  # fmt: skip
        text = (work / "enzyme.ll").read_text()
    record["total_s"] = time.perf_counter() - started
    BUILDS.append(record)
    return Sweep(text, entry, layout, n_out, label)


def build_second_order(first: Sweep) -> Sweep:
    """Enzyme over :func:`_second_driver`."""
    entry = "modax_second_order"
    record: dict[str, Any] = {
        "what": "second order (hip)",
        "function": first.label,
        "n_out": first.n_out,
    }
    started = time.perf_counter()
    found = tools()
    with _Work(first.label + ".hip.second") as work:
        # the first-order module lost its markers to globaldce
        text = first.text
        if "@enzyme_dup" not in text:
            text = _with_markers(text)
        (work / "second.ll").write_text(text + _second_driver(first.symbol, entry))
        _run(
            [str(found.opt), f"-load-pass-plugin={found.plugin}",
             f"-passes={_PASSES}",
             "-S", str(work / "second.ll"), "-o", str(work / "enzyme.ll")],
            "enzyme", first.label, record,
        )  # fmt: skip
        out = (work / "enzyme.ll").read_text()
    record["total_s"] = time.perf_counter() - started
    BUILDS.append(record)
    return Sweep(out, entry, first.layout, first.n_out, first.label)


def build_third_order(first: Sweep) -> Sweep:
    """Enzyme over :func:`_third_driver`, of the second-order sweep."""
    second = build_second_order(first)
    entry = "modax_third_order"
    record: dict[str, Any] = {
        "what": "third order (hip)",
        "function": first.label,
        "n_out": first.n_out,
    }
    started = time.perf_counter()
    found = tools()
    with _Work(first.label + ".hip.third") as work:
        text = second.text
        if "@enzyme_dup" not in text:
            text = _with_markers(text)
        (work / "third.ll").write_text(text + _third_driver(second.symbol, entry))
        _run(
            [str(found.opt), f"-load-pass-plugin={found.plugin}", f"-passes={_PASSES}",
             "-S", str(work / "third.ll"), "-o", str(work / "enzyme.ll")],
            "enzyme", first.label, record,
        )  # fmt: skip
        out = (work / "enzyme.ll").read_text()
    record["total_s"] = time.perf_counter() - started
    BUILDS.append(record)
    return Sweep(out, entry, first.layout, first.n_out, first.label)


def _with_markers(text: str) -> str:
    """``text`` with Enzyme's activity markers declared, after its target lines."""
    lines = text.splitlines(keepends=True)
    last = max(
        (
            k
            for k, line in enumerate(lines)
            if line.startswith(("target ", "source_filename"))
        ),
        default=-1,
    )
    return "".join(lines[: last + 1]) + "\n" + _MARKERS + "".join(lines[last + 1 :])


# --- back to the device -------------------------------------------------------------------

_ALLOCA = re.compile(r'^(\s*)(%(?:"[^"]*"|[^\s=]+)) = alloca (.*)$')


def _stack_allocas(text: str) -> str:
    """Every alloca of ``text`` moved to the stack address space, behind a cast to an ordinary pointer."""
    import llvmlite.binding as llvm

    kinds: dict[str, str] = {}
    for function in llvm.parse_assembly(text).functions:
        for block in function.blocks:
            for instruction in block.instructions:
                if instruction.opcode == "alloca":
                    kinds[str(instruction).strip()] = str(instruction.type)
    out = []
    for line in text.splitlines():
        kind = kinds.get(line.strip())
        found = _ALLOCA.match(line) if kind is not None else None
        if found is None or kind is None:
            out.append(line)
            continue
        indent, name, rest = found.groups()
        bare = name[2:-1] if name.startswith('%"') else name[1:]
        moved = f'%"modax.stack.{bare}"'
        pointee = kind[:-1]
        out.append(f"{indent}{moved} = alloca {rest}, addrspace({_STACK})")
        out.append(
            f"{indent}{name} = addrspacecast {pointee} addrspace({_STACK})* {moved} to {kind}"
        )
    return "\n".join(out) + "\n"


def _to_device_library(text: str, renames: dict[str, str]) -> str:
    """``text`` with each declared function of ``renames`` called by its device-library name.

    In the text, not through llvmlite: ``sin`` and ``llvm.sin.f64`` can both
    be declared, they become one function, and a second declaration of a
    name is renamed apart there.
    """
    for old, new in renames.items():
        text = re.sub(rf"@{re.escape(old)}(?![\w.$-])", f"@{new}", text)
    seen: set[str] = set()
    lines = []
    for line in text.splitlines():
        found = re.match(r"declare [^@]*@([\w.$-]+)\(", line)
        if found is not None and found.group(1) in renames.values():
            if found.group(1) in seen:
                continue
            seen.add(found.group(1))
        lines.append(line)
    return "\n".join(lines) + "\n"


def _device_library_has(symbol: str, arch: str) -> bool:
    from modax._target import hip_module

    hipdevicelib = hip_module("typing_lowering.hipdevicelib")
    return symbol.encode() in bytes(hipdevicelib.get_llvm_bc(arch))


def _retarget(sweep: Sweep, arch: str) -> tuple[bytes, str]:
    """``sweep`` as bitcode numba.hip can link for ``arch``, and the symbol it exports (step 4)."""
    import llvmlite.binding as llvm

    from modax._target import hip_module

    comgrutils = hip_module("util.comgrutils")
    module = llvm.parse_assembly(sweep.text)
    suffix = f".modax_ez{next(_counter)}"
    exported = sweep.symbol + suffix
    renames: dict[str, str] = {}
    for function in module.functions:
        if function.is_declaration:
            name = _device_name(function.name, len(list(function.arguments)))
            if name is None:
                continue
            if not _device_library_has(name, arch):
                raise EnzymeBuildError(
                    f"{sweep.label}: its derivative calls {function.name}, and "
                    f"numba.hip's device library has no {name}"
                )
            renames[function.name] = name
            continue
        keep = function.name == sweep.symbol
        function.name = function.name + suffix
        # One copy when two device functions link the same sweep. Not
        # linkonce: numba.hip links its inputs last to first, so the sweep
        # arrives before its caller, and LLVM drops a linkonce definition
        # nothing has referenced yet.
        function.linkage = "weak_odr" if keep else "internal"
    for variable in module.global_variables:
        if not variable.is_declaration:
            variable.name = variable.name + suffix
            variable.linkage = "internal"
    text = _stack_allocas(_to_device_library(str(module), renames))
    stripped = sweep.layout.replace(f"-A{_STACK}", "")
    text = text.replace(f'"{stripped}"', f'"{sweep.layout}"', 1)
    attributes = " ".join(comgrutils.get_target_specific_attributes(arch))
    text = re.sub(
        r"^(define [^\n]*?)( \{)$",
        lambda found: f"{found.group(1)} {attributes}{found.group(2)}",
        text,
        flags=re.M,
    )
    retargeted = llvm.parse_assembly(text)
    retargeted.verify()
    return retargeted.as_bitcode(), exported


# --- what the kernels call ----------------------------------------------------------------

_FIRST: dict[tuple[Any, int], _Lazy] = {}


def first_order(fn: Any, n_out: int) -> _Lazy:
    """The shared, lazily built first-order :class:`Sweep` of ``fn``, keyed on the function object."""
    from numba.core.compiler_lock import global_compiler_lock

    with global_compiler_lock:
        key = (_python_function(fn), n_out)
        if key not in _FIRST:
            _FIRST[key] = _Lazy(lambda: build_first_order(fn, n_out))
        return _FIRST[key]


def clear_caches() -> None:
    """Forget the first-order builds (derivatives already linked into kernels stay there)."""
    _FIRST.clear()


def _linked(build: Callable[[], Sweep], what: str, label: str) -> _Lazy:
    def link() -> tuple[bytes, str]:
        from modax._target import hip_arch

        sweep = build()
        started = time.perf_counter()
        bitcode, symbol = _retarget(sweep, hip_arch())
        BUILDS.append(
            {
                "what": f"retarget {what} (hip)",
                "function": label,
                "total_s": time.perf_counter() - started,
            }
        )
        return bitcode, symbol

    return _Lazy(link)


def _call(
    linked: _Lazy,
    label: str,
    names: tuple[str, ...],
    order: Callable[[dict[str, Any], dict[str, Any]], list[Any]],
    kinds: list[Any],
) -> Any:
    """An intrinsic calling the linked sweep with ``names``, the arrays by their data, in ``order``."""
    from llvmlite import ir
    from numba.core import cgutils, types
    from numba.extending import intrinsic

    scalars = {name for name in names if name.endswith("t") and name != "out"}
    source = (
        f"def sweep(typingctx, {', '.join(names)}):\n"
        f"    return typing(({', '.join(names)},))\n"
    )

    def typing(given: tuple[Any, ...]) -> Any:
        for typ, what in zip(given, names):
            if what in scalars:
                _check_scalar(typ, what, label)
            else:
                _check_array(typ, what, label)
        bitcode, symbol = linked.get()
        function_type = ir.FunctionType(ir.VoidType(), kinds)

        def codegen(context, builder, signature, args):
            arrays, values = {}, {}
            for what, typ, value in zip(names, signature.args, args):
                if what in scalars:
                    values[what] = context.cast(builder, value, typ, types.float64)
                else:
                    arrays[what] = context.make_array(typ)(context, builder, value)
            callee = cgutils.get_or_insert_function(
                builder.module, function_type, symbol
            )
            builder.call(callee, order(arrays, values))
            context.active_code_library.add_linking_dependency((bitcode, len(bitcode)))
            return context.get_dummy_value()

        return types.void(*given), codegen

    scope: dict[str, Any] = {"typing": typing}
    exec(source, scope)  # noqa: S102
    return intrinsic(scope["sweep"])


def make_tangent(fn: Any, n_out: int) -> Callable[..., None]:
    """``tangent(out, y, t, p, dy, dt, dp)``: ``out = Df(y, t, p)[(dy, dt, dp)]``, Enzyme, built on first use."""
    from llvmlite import ir

    from modax._target import cuda, types

    label = _label(_python_function(fn))
    first = first_order(fn, n_out)
    f64, i64 = ir.DoubleType(), ir.IntType(64)
    p64 = f64.as_pointer()
    count = ir.Constant(i64, n_out)

    def order(arrays, values):
        return [
            arrays["out"].data, arrays["y"].data, arrays["dy"].data, arrays["y"].nitems,
            values["t"], values["dt"],
            arrays["p"].data, arrays["dp"].data, arrays["p"].nitems,
            arrays["primal"].data, count,
        ]  # fmt: skip

    sweep = _call(
        _linked(first.get, "first order", label),
        label,
        ("out", "y", "t", "p", "dy", "dt", "dp", "primal"),
        order,
        [p64, p64, p64, i64, f64, f64, p64, p64, i64, p64, i64],
    )

    @cuda.jit(device=True)
    def tangent(out, y, t, p, dy, dt, dp):
        primal = cuda.local.array(n_out, types.float64)
        sweep(out, y, t, p, dy, dt, dp, primal)

    return tangent


def make_second_tangent(fn: Any, n_out: int) -> Callable[..., None]:
    """``second(out, y, t, p, u_y, u_t, u_p, v_y, v_t, v_p, w_y, w_t, w_p)``: ``D2f[u, v] + Df[w]``, built on first use."""
    from llvmlite import ir

    from modax._target import cuda, types

    label = _label(_python_function(fn))
    first = first_order(fn, n_out)
    f64, i64 = ir.DoubleType(), ir.IntType(64)
    p64 = f64.as_pointer()
    count = ir.Constant(i64, n_out)

    def order(arrays, values):
        return [
            arrays["out"].data,
            arrays["y"].data, arrays["vy"].data, arrays["uy"].data, arrays["wy"].data,
            arrays["y"].nitems,
            values["t"], values["vt"], values["ut"], values["wt"],
            arrays["p"].data, arrays["vp"].data, arrays["up"].data, arrays["wp"].data,
            arrays["p"].nitems,
            arrays["tmp"].data, arrays["primal"].data, arrays["dprimal"].data, count,
        ]  # fmt: skip

    sweep = _call(
        _linked(lambda: build_second_order(first.get()), "second order", label),
        label,
        ("out", "y", "t", "p", "uy", "ut", "up", "vy", "vt", "vp", "wy", "wt", "wp",
         "tmp", "primal", "dprimal"),
        order,
        [p64, p64, p64, p64, p64, i64, f64, f64, f64, f64,
         p64, p64, p64, p64, i64, p64, p64, p64, i64],
    )  # fmt: skip

    @cuda.jit(device=True)
    def second(out, y, t, p, u_y, u_t, u_p, v_y, v_t, v_p, w_y, w_t, w_p):
        tmp = cuda.local.array(n_out, types.float64)
        primal = cuda.local.array(n_out, types.float64)
        dprimal = cuda.local.array(n_out, types.float64)
        sweep(
            out, y, t, p, u_y, u_t, u_p, v_y, v_t, v_p, w_y, w_t, w_p,
            tmp, primal, dprimal,
        )  # fmt: skip

    return second


_THIRD_GROUPS = ("", "u", "v", "w", "a", "b", "c", "d")
"""A third-order sweep's ``(y, t, p)`` arguments, in the order a kernel passes them."""

_THIRD_ORDER = ("", "a", "v", "c", "u", "b", "w", "d")
"""The same, as :func:`_third_driver`'s entry takes them: each argument, then its direction."""


def make_third_tangent(fn: Any, n_out: int) -> Callable[..., None]:
    """``third(out, x, u, v, w, a, b, c, d)``, each a ``(y, t, p)``: ``D3f[u, v, a] + D2f[b, v] + D2f[u, c] + D2f[w, a] + Df[d]``.

    The sweep of the second-order sweep, as ``jvp(jvp(jvp(f)))`` is on CUDA,
    built on first use.
    """
    from llvmlite import ir

    from modax._target import cuda, types

    label = _label(_python_function(fn))
    first = first_order(fn, n_out)
    f64, i64 = ir.DoubleType(), ir.IntType(64)
    p64 = f64.as_pointer()
    count = ir.Constant(i64, n_out)
    scratch = tuple(f"s{k}" for k in range(7))
    given = tuple(f"{group}{part}" for group in _THIRD_GROUPS for part in "ytp")

    def order(arrays, values):
        return (
            [arrays["out"].data]
            + [arrays[f"{group}y"].data for group in _THIRD_ORDER]
            + [arrays["y"].nitems]
            + [values[f"{group}t"] for group in _THIRD_ORDER]
            + [arrays[f"{group}p"].data for group in _THIRD_ORDER]
            + [arrays["p"].nitems]
            + [arrays[name].data for name in scratch]
            + [count]
        )

    sweep = _call(
        _linked(lambda: build_third_order(first.get()), "third order", label),
        label,
        ("out", *given, *scratch),
        order,
        [p64] * 9 + [i64] + [f64] * 8 + [p64] * 8 + [i64] + [p64] * 7 + [i64],
    )
    arguments = ", ".join(("out", *given))
    lines = [f"def third({arguments}):"]
    lines += [f"    {name} = cuda.local.array({n_out}, real)" for name in scratch]
    lines.append(f"    sweep({arguments}, {', '.join(scratch)})")
    scope: dict[str, Any] = {
        "sweep": sweep,
        "cuda": cuda,
        "real": types.float64,
    }
    exec("\n".join(lines), scope)  # noqa: S102
    return cuda.jit(device=True)(scope["third"])
