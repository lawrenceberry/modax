"""Patches that cut numba-cuda-mlir's compile time: callees compiled once, a cheaper inliner.

numba-cuda-mlir (0.5.1) compiles a device function called from another twice.
Typing the caller compiles the callee with no ABI name
(``MLIRDispatcher.get_call_template``) to learn its return type. Lowering then
asks for it under its mangled link name, ``<qualname>_<id(dispatcher)>`` plus
the argument types (``build_user_defined_function_call``). The cache only
matches the same name, so the whole function compiles again. For an
Einstein-Boltzmann kernel that cost some 6 s of a 36 s build.

:func:`install` makes the typing-time compile use the name lowering will ask
for, so lowering finds it cached. If a call's argument types fold differently
in the two places, the names differ and the callee compiles twice as before.
"""

from __future__ import annotations

_INSTALLED: list[bool] = []


def install() -> None:
    """Patch ``MLIRDispatcher.get_call_template``, once per process.

    Does nothing when the installed numba-cuda-mlir lacks the methods the
    patch relies on.
    """
    if _INSTALLED:
        return
    from numba_cuda_mlir import descriptor
    from numba_cuda_mlir.numba_cuda import typing
    from numba_cuda_mlir.tools import generate_mangled_name

    dispatcher_cls = descriptor.MLIRDispatcher
    if not all(
        hasattr(dispatcher_cls, name)
        for name in (
            "get_call_template",
            "_compile_as_device_callee",
            "_compile_device_callee",
        )
    ):
        return  # a numba-cuda-mlir this was not written against: leave it alone

    def lowering_dispatcher(self):
        """Return the dispatcher ``build_user_defined_function_call`` compiles through."""
        if self.targetoptions.get("device", False):
            return self
        # The device twin _compile_as_device_callee keeps, created with its
        # options so it is not replaced (lowering reuses the same attribute).
        opts = self.targetoptions.copy()
        opts["device"] = True
        opts["lto"] = False
        twin = getattr(self, "_device_dispatcher", None)
        if twin is None or twin.targetoptions != opts:
            twin = descriptor.MLIRDispatcher(self.py_func, targetoptions=opts)
            self._device_dispatcher = twin
        return twin

    def get_call_template(self, args, kws):
        pysig, args = self._compiler.fold_argument_types(args, kws)
        kws = {}
        if self._can_compile:
            fn = lowering_dispatcher(self)
            abi_name = generate_mangled_name(
                f"{fn.py_func.__qualname__}_{id(fn)}", tuple(args)
            )
            self._compile_as_device_callee(tuple(args), abi_name=abi_name)
        func_name = self.py_func.__name__
        name = "CallTemplate({0})".format(func_name)
        call_template = typing.make_concrete_template(
            name, key=func_name, signatures=self.nopython_signatures
        )
        return call_template, pysig, args, kws

    dispatcher_cls.get_call_template = get_call_template
    _INSTALLED.append(True)


_INLINER: list[bool] = []


def install_inliner() -> None:
    """Make numba's IR inliner do each callee's work once, once per process.

    numba-cuda-mlir inlines every device function into its callers at the
    numba IR level (``inline="always"`` is its default). numba's inliner runs
    the untyped passes on the callee at every call site, the callee's own
    inlining included, so a function called from sixteen places is built
    sixteen times and each build repeats those of the functions it calls. It
    then deep-copies the callee's blocks twice, one block at a time, and every
    block's copy copies the callee's scope again. For an Einstein-Boltzmann
    kernel this is most of a cold build.

    The patch keeps a function's inlinable IR after the first build (the
    inliner copies it before it changes anything), copies a callee's blocks
    with one memo so its scope is copied once, and skips the second copy,
    which no caller reads.
    """
    if _INLINER:
        return
    import copy as real_copy
    import threading
    import weakref

    from numba_cuda_mlir.numba_cuda.core import inline_closurecall

    worker = inline_closurecall.InlineWorker
    if not all(hasattr(worker, name) for name in ("run_untyped_passes", "inline_ir")):
        return  # a numba-cuda-mlir this was not written against: leave it alone
    if getattr(inline_closurecall, "copy", None) is not real_copy:
        return

    built: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
    run_untyped_passes = worker.run_untyped_passes
    inline_ir = worker.inline_ir
    state = threading.local()

    def cached_untyped_passes(self, func, enable_ssa=False):
        per_function = built.setdefault(func, {})
        if enable_ssa not in per_function:
            per_function[enable_ssa] = run_untyped_passes(self, func, enable_ssa)
        # numba's own run sets this on the caller's flags: keep doing so
        self.flags.enable_ssa = enable_ssa
        return per_function[enable_ssa]

    class Copy:
        """The ``copy`` module as the inliner sees it, with ``deepcopy`` steered by ``state``."""

        def __getattr__(self, name):
            return getattr(real_copy, name)

        def deepcopy(self, x, memo=None):
            left = getattr(state, "left", None)
            if left is None:
                return real_copy.deepcopy(x, memo)
            if left > 0:  # a block of the first copy: one memo for all of them
                state.left = left - 1
                return real_copy.deepcopy(x, state.memo)
            return x  # the second copy, which is returned and never read

    def single_copy_inline_ir(
        self, caller_ir, block, i, callee_ir, callee_freevars, arg_typs=None
    ):
        before = getattr(state, "left", None), getattr(state, "memo", None)
        state.left, state.memo = len(callee_ir.blocks), {}
        try:
            return inline_ir(
                self, caller_ir, block, i, callee_ir, callee_freevars, arg_typs=arg_typs
            )
        finally:
            state.left, state.memo = before

    worker.run_untyped_passes = cached_untyped_passes
    worker.inline_ir = single_copy_inline_ir
    _transform_inlined_callees(worker)
    inline_closurecall.copy = Copy()  # ty: ignore[invalid-assignment]
    _INLINER.append(True)


def _transform_inlined_callees(worker) -> None:
    """Apply ``consteval`` to a device function numba inlines, as it does to one it compiles.

    numba-cuda-mlir runs its AST transforms, ``consteval`` among them, when it
    compiles a function, but its IR inliner reads the callee's original
    bytecode. An inlined callee that unrolls a loop with ``consteval`` then
    fails to type ("Untyped global name 'consteval'"). The patch hands the
    inliner the transformed function instead, built once per callee.
    """
    import weakref

    from numba_cuda_mlir.ast_transforms import apply_ast_transforms

    transformed: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
    inline_function = worker.inline_function

    def inline_transformed(self, caller_ir, block, i, function, arg_typs=None):
        if "consteval" in function.__code__.co_names:
            if function not in transformed:
                options = {"experimental_ast_transforms": True}
                transformed[function] = apply_ast_transforms(function, options, ())[0]
            function = transformed[function]
        return inline_function(self, caller_ir, block, i, function, arg_typs=arg_typs)

    worker.inline_function = inline_transformed
