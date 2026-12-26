"""JAX custom-call bridge for launching numba-cuda kernels.

Compile a CUDA kernel, register a typed XLA FFI launcher for it, and call it
from JAX. The C++ FFI shim builds lazily into the temp directory on first use,
so the package needs no build step.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import re
import subprocess
import sysconfig
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence, cast

import jax
import numpy as np
from jax.typing import ArrayLike

from modax import _precision
from modax._target import DeviceFunction as MLIRDispatcher
from modax._target import Type

_CAPSULE_NAME = b"xla._CUSTOM_CALL_TARGET"
_TARGET_NAME = "modax_numba_cuda_abi_launch"
_CUSTOM_CALL_API_VERSION = 4

ABI_ARRAY = 0
ABI_SCALAR_F64 = 1
ABI_SCALAR_F32 = 4  # a single precision kernel's real scalar, from scalar_f64_values
ABI_SCALAR_I32 = 2


@dataclass(frozen=True)
class CudaLaunch:
    """A compiled kernel's ``CUfunction`` pointer and launch geometry."""

    function: int
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_mem: int = 0


@dataclass(frozen=True)
class CpuLaunch:
    """A kernel's CPU form: the parallel loop over trajectories, called on host arrays."""

    driver: Callable[..., None]


@dataclass(frozen=True)
class HipLaunch:
    """A kernel's HIP form: launched on device copies of the host arrays it is called with.

    ``block`` is the lanes per block of a launch. An ensemble's lane count
    is its first array's length; a graph names its blocks' counts in
    ``stages`` and runs one launch per block, each after those it reads,
    which is the order the kernel numbers them in.
    """

    kernel: Any
    block: int
    stages: tuple[int, ...] | None = None

    def run(self, args: Sequence[Any], outputs: Sequence[np.ndarray]) -> None:
        """Copy the arrays to the device, launch, and copy the outputs back into ``outputs``."""
        from modax._target import _LAUNCH_LOCK, hip_module

        hip = hip_module()

        def grid(lanes: int) -> int:
            return max(1, (int(lanes) + self.block - 1) // self.block)

        with _LAUNCH_LOCK:
            device = [
                hip.to_device(_allocatable(a)) if isinstance(a, np.ndarray) else a
                for a in (*args, *outputs)
            ]
            if self.stages is None:
                self.kernel[grid(args[0].shape[0]), self.block](*device)
            else:
                for stage, lanes in enumerate(self.stages):
                    self.kernel[grid(lanes), self.block](np.int32(stage), *device)
                    hip.synchronize()
            for host, on_device in zip(outputs, device[len(args) :]):
                if host.size:
                    on_device.copy_to_host(host)

    def _library(self, args: Sequence[Any], outputs: Sequence[np.ndarray]) -> Any:
        """The kernel's code library for the arguments of a launch, compiled with no device."""
        import numba

        from modax._target import hip_arch, hip_module, types

        compiler = hip_module("compiler")

        python = self.kernel.py_func
        stage = () if self.stages is None else (types.int32,)
        arrays = [_allocatable(a) if isinstance(a, np.ndarray) else a for a in args]
        arrays += [_allocatable(a) for a in outputs]
        argtypes = (*stage, *(numba.typeof(a) for a in arrays))
        options = {"fastmath": False, "opt": 3}
        compiled = compiler.compile_hip(
            python, types.void, argtypes, options=options, amdgpu_arch=hip_arch()
        )
        library, _ = compiled.target_context.prepare_hip_kernel(
            compiled.library,
            compiled.fndesc,
            False,
            False,
            options,
            python.__code__.co_filename,
            python.__code__.co_firstlineno,
        )
        return library

    def code_object(self, args: Sequence[Any], outputs: Sequence[np.ndarray]) -> bytes:
        """The kernel compiled for the arguments of a launch, as ROCm's code object.

        What :meth:`run` would load, built without a device: with
        ``MODAX_HIP_ARCH`` naming an architecture this takes a kernel through
        typing, lowering, linking and AMD's backend on any machine with
        ROCm's compiler.
        """
        from modax._target import hip_arch

        return bytes(self._library(args, outputs).get_codeobj(hip_arch()))

    def undefined_symbols(
        self, args: Sequence[Any], outputs: Sequence[np.ndarray]
    ) -> list[str]:
        """The functions the linked kernel declares and nothing defines, LLVM's intrinsics aside.

        Empty for a kernel that can load. A sweep whose maths missed the
        device library, or that was never linked, shows here.
        """
        from modax._target import hip_arch, hip_module

        llvmutils = hip_module("util.llvmutils")
        linked = self._library(args, outputs).get_linked_llvm_ir(hip_arch())
        text = llvmutils.to_ir_fast(linked).decode("utf-8")
        declared = re.findall(r'^declare [^@\n]*@"?([^"(\s]+)"?\(', text, flags=re.M)
        return sorted(name for name in declared if not name.startswith("llvm."))


def _allocatable(array: np.ndarray) -> np.ndarray:
    """``array``, or one element a dimension in place of none.

    A kernel never reads an empty array (the hook's rows of an unhooked
    solve, the parameters of a system without any), and a device allocation
    of no bytes is the driver's to refuse.
    """
    if array.size:
        return array
    return np.zeros(tuple(max(1, n) for n in array.shape), array.dtype)


def _as_3d(value: int | Sequence[int]) -> tuple[int, int, int]:
    parts = (int(value),) if isinstance(value, int) else tuple(int(v) for v in value)
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"launch dimensions must have rank 1, 2, or 3; got {value!r}")
    x, y, z = (*parts, 1, 1)[:3]
    return x, y, z


def _pycapsule_new(ptr: int) -> object:
    ctypes.pythonapi.PyCapsule_New.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
    ]
    ctypes.pythonapi.PyCapsule_New.restype = ctypes.py_object
    return ctypes.pythonapi.PyCapsule_New(ctypes.c_void_p(ptr), _CAPSULE_NAME, None)


def _source() -> str:
    return r"""
#include <cstdint>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <vector>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

using CuLaunchKernel = int (*)(void*, unsigned int, unsigned int, unsigned int,
                               unsigned int, unsigned int, unsigned int,
                               unsigned int, void*, void**, void**);

static CuLaunchKernel LoadCuLaunchKernel() {
  static std::once_flag once;
  static CuLaunchKernel fn = nullptr;
  std::call_once(once, []() {
    void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (lib == nullptr) return;
    fn = reinterpret_cast<CuLaunchKernel>(dlsym(lib, "cuLaunchKernel"));
  });
  return fn;
}

// numba-cuda-mlir lowers an array parameter to an MLIR MemRef descriptor,
// passed flattened as {allocated, aligned, offset, sizes..., strides...} --
// 3 + 2*rank kernel parameters.  The offset and strides count ELEMENTS, unlike
// the byte strides of the numba-cuda array ABI this replaced (which also led
// with a meminfo/parent pair, for 5 + 2*rank parameters).
struct ArrayArg {
  void* allocated = nullptr;
  void* aligned = nullptr;
  int64_t offset = 0;
  std::vector<int64_t> sizes;
  std::vector<int64_t> strides;
};

struct KernelArgStorage {
  ArrayArg array;
  double f64 = 0.0;
  float f32 = 0.0f;
  int32_t i32 = 0;
};

static void AddArrayParams(ffi::AnyBuffer buf, KernelArgStorage& storage,
                           std::vector<void*>& params) {
  storage.array.allocated = buf.untyped_data();
  storage.array.aligned = buf.untyped_data();
  storage.array.offset = 0;
  auto dims = buf.dimensions();
  storage.array.sizes.assign(dims.begin(), dims.end());
  storage.array.strides.resize(storage.array.sizes.size());
  // Row-major element counts, so the innermost stride is 1.
  int64_t stride = 1;
  for (int64_t i = static_cast<int64_t>(storage.array.sizes.size()) - 1; i >= 0; --i) {
    storage.array.strides[static_cast<size_t>(i)] = stride;
    stride *= storage.array.sizes[static_cast<size_t>(i)];
  }

  params.push_back(&storage.array.allocated);
  params.push_back(&storage.array.aligned);
  params.push_back(&storage.array.offset);
  for (int64_t& size : storage.array.sizes) params.push_back(&size);
  for (int64_t& stride_value : storage.array.strides) params.push_back(&stride_value);
}

static ffi::Error AddBufferParam(ffi::AnyBuffer buf, int64_t kind,
                                 KernelArgStorage& storage,
                                 std::vector<void*>& params) {
  if (kind != 0) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                      "unknown Numba CUDA ABI argument kind");
  }
  AddArrayParams(buf, storage, params);
  return ffi::Error::Success();
}

static ffi::Error LaunchNumbaCudaAbi(
    void* stream, int64_t function, int64_t grid_x, int64_t grid_y,
    int64_t grid_z, int64_t block_x, int64_t block_y, int64_t block_z,
    int64_t shared_mem, ffi::Span<const int64_t> arg_kinds,
    ffi::Span<const double> scalar_f64_values,
    ffi::Span<const int32_t> scalar_i32_values,
    ffi::RemainingArgs args, ffi::RemainingRets rets) {
  CuLaunchKernel cuLaunchKernel = LoadCuLaunchKernel();
  if (cuLaunchKernel == nullptr) {
    return ffi::Error(ffi::ErrorCode::kInternal,
                      "could not load cuLaunchKernel from libcuda.so.1");
  }
  std::vector<KernelArgStorage> storage(arg_kinds.size());
  std::vector<void*> params;
  params.reserve(arg_kinds.size() * 12);
  size_t arg_idx = 0;
  size_t ret_idx = 0;
  size_t f64_idx = 0;
  size_t i32_idx = 0;

  for (size_t i = 0; i < arg_kinds.size(); ++i) {
    const int64_t kind = arg_kinds[i];
    if (kind == 1 || kind == 4) {
      if (f64_idx >= scalar_f64_values.size()) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "not enough real scalar values");
      }
      if (kind == 1) {
        storage[i].f64 = scalar_f64_values[f64_idx++];
        params.push_back(&storage[i].f64);
      } else {
        storage[i].f32 = static_cast<float>(scalar_f64_values[f64_idx++]);
        params.push_back(&storage[i].f32);
      }
    } else if (kind == 2) {
      if (i32_idx >= scalar_i32_values.size()) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                          "not enough i32 scalar values");
      }
      storage[i].i32 = scalar_i32_values[i32_idx++];
      params.push_back(&storage[i].i32);
    } else if (arg_idx < args.size()) {
      auto arg = args.get<ffi::AnyBuffer>(arg_idx++);
      if (!arg.has_value()) return arg.error();
      ffi::Error err = AddBufferParam(arg.value(), kind, storage[i], params);
      if (!err.success()) return err;
    } else {
      auto ret = rets.get<ffi::AnyBuffer>(ret_idx++);
      if (!ret.has_value()) return ret.error();
      ffi::Error err = AddBufferParam(*ret.value(), kind, storage[i], params);
      if (!err.success()) return err;
    }
  }
  if (arg_idx != args.size() || ret_idx != rets.size()) {
    return ffi::Error(ffi::ErrorCode::kInvalidArgument,
                      "kernel ABI kinds did not consume all buffers");
  }

  int err = cuLaunchKernel(reinterpret_cast<void*>(function),
                           static_cast<unsigned int>(grid_x),
                           static_cast<unsigned int>(grid_y),
                           static_cast<unsigned int>(grid_z),
                           static_cast<unsigned int>(block_x),
                           static_cast<unsigned int>(block_y),
                           static_cast<unsigned int>(block_z),
                           static_cast<unsigned int>(shared_mem),
                           stream, params.data(), nullptr);
  if (err != 0) {
    return ffi::Error(ffi::ErrorCode::kInternal,
                      "cuLaunchKernel failed with CUDA driver error " +
                          std::to_string(err));
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    modax_numba_cuda_abi_launch, LaunchNumbaCudaAbi,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<void*>>()
        .Attr<int64_t>("function")
        .Attr<int64_t>("grid_x")
        .Attr<int64_t>("grid_y")
        .Attr<int64_t>("grid_z")
        .Attr<int64_t>("block_x")
        .Attr<int64_t>("block_y")
        .Attr<int64_t>("block_z")
        .Attr<int64_t>("shared_mem")
        .Attr<ffi::Span<const int64_t>>("arg_kinds")
        .Attr<ffi::Span<const double>>("scalar_f64_values")
        .Attr<ffi::Span<const int32_t>>("scalar_i32_values")
        .RemainingArgs()
        .RemainingRets());
"""


def _build_bridge() -> Path:
    include_dir = Path(jax.ffi.include_dir())
    build_dir = Path(tempfile.gettempdir()) / "modax_jax_numba_cuda_bridge"
    build_dir.mkdir(parents=True, exist_ok=True)
    source = _source()
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    src_path = build_dir / f"bridge-{digest}.cc"
    so_path = build_dir / f"bridge-{digest}{sysconfig.get_config_var('EXT_SUFFIX')}"
    if so_path.exists():
        return so_path
    src_path.write_text(source)
    cmd = [
        "g++",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-O2",
        f"-I{include_dir}",
        str(src_path),
        "-ldl",
        "-o",
        str(so_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return so_path


@functools.cache
def register_target() -> ctypes.CDLL:
    """Build the C++ shim and register its launcher with JAX, once per process."""

    lib = ctypes.CDLL(str(_build_bridge()))
    symbol = getattr(lib, _TARGET_NAME)
    address = ctypes.cast(symbol, ctypes.c_void_p).value
    # A symbol resolved out of a loaded library always has one; the
    # `None` is what `c_void_p` carries for a null pointer.
    assert address is not None
    capsule = _pycapsule_new(address)
    jax.ffi.register_ffi_target(_TARGET_NAME, capsule, platform="CUDA", api_version=1)
    return lib


# Loaded modules are held for the process lifetime: the ``CUfunction`` handed to
# the FFI target stays valid only while its module is loaded, and these kernels
# live as long as the JAX primitives that launch them.
_LOADED_MODULES: list[ctypes.c_void_p] = []


_ENZYME_CC_ENV_VAR = "NUMBA_ENZYME_CUDA_CC"
_NEWEST_LLVM7_TARGET = (9, 0)


@functools.cache
def compile_target() -> tuple[int, int]:
    """The compute capability modax compiles kernels and derivatives for.

    This is the current GPU's own, except on Blackwell (10.0 and up), where it
    is 9.0. numba-cuda-mlir lowers a Blackwell target through its LLVM 20
    dialect, but the Enzyme derivatives' LLVM 15 toolchain reads only the
    LLVM 7 dialect it uses below 10.0. Compiling both for 9.0 keeps them on
    that dialect, and numba-cuda-mlir still links the result for the device.

    ``NUMBA_ENZYME_CUDA_CC``, the variable numba-enzyme reads for its own
    target, overrides it for both. The first compile reads it once.

    Returns:
        ``(major, minor)``.
    """
    from numba_cuda_mlir import tools

    if os.environ.get(_ENZYME_CC_ENV_VAR):
        # Parsed and validated exactly as numba-enzyme takes it.
        from numba_enzyme.cuda import _compute_capability

        return _compute_capability(None, tools)
    # Its overloads both match `tuple`, so ty picks the `str` one.
    device = cast(tuple[int, int], tools.get_gpu_compute_capability(tuple))
    return device if device < (10, 0) else _NEWEST_LLVM7_TARGET


def target_kernel(kernel: MLIRDispatcher) -> MLIRDispatcher:
    """Point ``kernel`` at `compile_target` where it is not the GPU's own.

    Sets the kernel's ``chip`` option, which numba-cuda-mlir compiles for and
    then links for the device. That keeps a Blackwell kernel and its Enzyme
    derivatives on one dialect (see `compile_target`). Elsewhere it leaves the
    kernel alone.

    Args:
        kernel: A ``cuda.jit`` kernel, not yet compiled.

    Returns:
        The same kernel.
    """
    from numba_cuda_mlir import tools

    target = compile_target()
    if target != tools.get_gpu_compute_capability(tuple):
        kernel.targetoptions["chip"] = f"sm_{target[0]}{target[1]}"
    return kernel


def compile_kernel(kernel: MLIRDispatcher, argtypes: Sequence[Type]) -> int:
    """Compile a ``cuda.jit`` kernel and return its ``CUfunction`` pointer.

    Compiles for `compile_target`, which differs from the GPU only on
    Blackwell. numba-cuda-mlir has no ``get_cufunc()``, so this loads the
    cubin from the compile result's metadata through the driver and looks the
    entry point up by its mangled name.

    Raises:
        RuntimeError: If the driver fails to load the module or find the
            function.
    """

    _precision.mark_built()
    cres = target_kernel(kernel).compile(tuple(argtypes)).cres
    cubin = cres.metadata["cubin"]
    func_name = cres.metadata["func_name"]

    libcuda = ctypes.CDLL("libcuda.so.1")
    module = ctypes.c_void_p()
    err = libcuda.cuModuleLoadData(ctypes.byref(module), ctypes.c_char_p(cubin))
    if err != 0:
        raise RuntimeError(f"cuModuleLoadData failed with CUDA driver error {err}")
    _LOADED_MODULES.append(module)

    function = ctypes.c_void_p()
    err = libcuda.cuModuleGetFunction(
        ctypes.byref(function), module, func_name.encode()
    )
    if err != 0:
        raise RuntimeError(f"cuModuleGetFunction failed with CUDA driver error {err}")
    if function.value is None:
        raise RuntimeError("cuModuleGetFunction returned a null function pointer")
    return int(function.value)


_CU_FUNC_LOCAL_SIZE_BYTES = 3
_CU_FUNC_PREFERRED_SHARED_MEMORY_CARVEOUT = 9
_CU_DEVICE_MULTIPROCESSOR_COUNT = 16
_CU_DEVICE_L2_CACHE_SIZE = 38
_CU_DEVICE_COMPUTE_CAPABILITY_MAJOR = 75
_CU_DEVICE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR = 81
_CU_DEVICE_RESERVED_SHARED_MEMORY_PER_BLOCK = 111
_CARVEOUT_BYTES = 8192  # the smallest shared memory carveout above zero
_SHARED_UNIT = 128  # the granularity of a block's shared memory

L2_FRACTION = 0.9
"""The share of L2 that :func:`l2_resident_shared_memory` lets the resident lanes' stacks fill."""


def _driver_int(call, *args) -> int:
    value = ctypes.c_int()
    err = call(ctypes.byref(value), *args)
    if err != 0:
        raise RuntimeError(f"CUDA driver error {err} in an occupancy query")
    return value.value


def resident_blocks(function: int, block_size: int, shared_mem: int = 0) -> int:
    """The blocks of ``function`` an SM holds at once, with ``shared_mem`` bytes each."""
    libcuda = ctypes.CDLL("libcuda.so.1")
    return _driver_int(
        libcuda.cuOccupancyMaxActiveBlocksPerMultiprocessor,
        ctypes.c_void_p(function),
        block_size,
        ctypes.c_size_t(shared_mem),
    )


def local_bytes(function: int) -> int:
    """The local memory one thread of ``function`` keeps, its stack and spills, in bytes."""
    libcuda = ctypes.CDLL("libcuda.so.1")
    return _driver_int(
        libcuda.cuFuncGetAttribute,
        _CU_FUNC_LOCAL_SIZE_BYTES,
        ctypes.c_void_p(function),
    )


def l2_resident_shared_memory(
    function: int,
    block_size: int,
    blocks: int | None = None,
    fraction: float = L2_FRACTION,
) -> int:
    """The dynamic shared memory per block that keeps ``function``'s stacks in L2.

    A lane of an implicit solve keeps kilobytes in local memory, more than L1
    holds, so the stacks of the resident lanes stream through L2. When they
    exceed L2, dirty lines go out to DRAM and come back. If the blocks the
    registers allow would overflow L2, this caps the blocks per SM at the most
    whose stacks fill at most ``fraction`` of it: it sets the smallest shared
    memory carveout and returns the shared memory per block that leaves room
    for exactly that many, at most seven in the 8 KB carveout. It returns 0,
    and leaves ``function`` as it was, when the stacks fit, when fewer than
    three blocks would, or when a grid of ``blocks`` fits on the GPU at once:
    its lanes then run in one wave, and a cap would only queue them. It also
    returns 0 on Pascal, whose shared memory is a pool of its own beside L1:
    there is no carveout to shrink, and a cap through the whole pool made an
    8-variable Rodas5P solve 29 percent slower on a P100.

    On a large stiff system whose lanes keep 7.2 KB each, three blocks of 32
    instead of eight solve ensembles of 32 to 128 parameter sets 6 to 17
    percent faster on 56 SMs and 48 MB of L2. Four or more overflow L2, and
    two hide too little latency. A grid of 404 blocks in one wave runs 1 to
    2 percent slower capped.
    """
    libcuda = ctypes.CDLL("libcuda.so.1")
    device = _driver_int(libcuda.cuCtxGetDevice)

    def attribute(name: int) -> int:
        return _driver_int(libcuda.cuDeviceGetAttribute, name, device)

    if attribute(_CU_DEVICE_COMPUTE_CAPABILITY_MAJOR) < 7:
        return 0
    sms = attribute(_CU_DEVICE_MULTIPROCESSOR_COUNT)
    stacks = sms * block_size * local_bytes(function)
    l2 = attribute(_CU_DEVICE_L2_CACHE_SIZE)
    allowed = resident_blocks(function, block_size)
    if stacks == 0 or allowed * stacks <= l2:
        return 0
    if blocks is not None and blocks <= allowed * sms:
        return 0
    fit = int(fraction * l2) // stacks
    reserved = attribute(_CU_DEVICE_RESERVED_SHARED_MEMORY_PER_BLOCK)
    per_block = (
        (_CARVEOUT_BYTES // max(fit, 1) - reserved) // _SHARED_UNIT * _SHARED_UNIT
    )
    if not 3 <= fit < allowed or per_block <= 0:
        return 0
    shared = attribute(_CU_DEVICE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)
    carveout = _CU_FUNC_PREFERRED_SHARED_MEMORY_CARVEOUT
    libcuda.cuFuncSetAttribute(
        ctypes.c_void_p(function), carveout, -(-100 * _CARVEOUT_BYTES // shared)
    )
    if resident_blocks(function, block_size, per_block) != fit:
        libcuda.cuFuncSetAttribute(ctypes.c_void_p(function), carveout, -1)
        return 0
    return per_block


def make_launch(
    kernel: MLIRDispatcher,
    argtypes: Sequence[Type],
    *,
    grid: int | Sequence[int],
    block: int | Sequence[int],
    shared_mem: int = 0,
) -> CudaLaunch:
    """Compile ``kernel`` for ``argtypes`` and bundle it with its launch geometry.

    ``grid`` and ``block`` take an int or up to three dimensions, padded to
    three with ones. ``shared_mem`` is the dynamic shared memory per block, in
    bytes. Without it, :func:`l2_resident_shared_memory` picks the amount that
    keeps the resident lanes' stacks in L2.

    Raises:
        ValueError: If ``grid`` or ``block`` is empty or has more than three
            dimensions.
    """
    function = compile_kernel(kernel, argtypes)
    grid, block = _as_3d(grid), _as_3d(block)
    if not shared_mem:
        shared_mem = l2_resident_shared_memory(
            function, block[0] * block[1] * block[2], grid[0] * grid[1] * grid[2]
        )
    return CudaLaunch(
        function=function,
        grid=grid,
        block=block,
        shared_mem=int(shared_mem),
    )


def _cpu_call(
    launch: CpuLaunch | HipLaunch,
    inputs: Sequence[ArrayLike],
    output_specs: Sequence[jax.ShapeDtypeStruct],
    input_kinds: Sequence[int],
    scalar_f64_values: Sequence[float],
    scalar_i32_values: Sequence[int],
) -> tuple[jax.Array, ...]:
    """Run a CPU or a HIP launch behind ``jax.pure_callback``, arguments in the kernel's order.

    The same contract as the CUDA custom call: the arrays arrive as given, the
    scalars are interleaved by ``input_kinds``, and the outputs are allocated
    here for the kernel to fill. They are zeroed, since a kernel need not write
    an output it has no use for (the hook rows of an unhooked solve), and an
    output that aliases an input on the device (the counts of a graph's
    nodes) starts from zeros there too.
    """
    from modax._target import run_ensemble

    reals, i32 = list(scalar_f64_values), list(scalar_i32_values)

    def host(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
        # Contiguous copies: XLA hands out read-only views, which numba types
        # differently and would compile a second specialisation for.
        pending = [np.array(a, order="C") for a in arrays]
        scalars_real, scalars_i32 = list(reals), list(i32)
        args: list[object] = []
        for kind in input_kinds:
            if kind == ABI_ARRAY:
                args.append(pending.pop(0))
            elif kind == ABI_SCALAR_F64:
                args.append(float(scalars_real.pop(0)))
            elif kind == ABI_SCALAR_F32:
                args.append(np.float32(scalars_real.pop(0)))
            else:
                args.append(np.int32(scalars_i32.pop(0)))
        outputs = [np.zeros(spec.shape, spec.dtype) for spec in output_specs]
        if isinstance(launch, HipLaunch):
            launch.run(args, outputs)
        else:
            run_ensemble(launch.driver, *args, *outputs)
        return tuple(outputs)

    result = jax.pure_callback(host, tuple(output_specs), *inputs)
    return tuple(result)


def ffi_abi_call(
    launch: CudaLaunch | CpuLaunch | HipLaunch,
    inputs: Sequence[ArrayLike],
    output_specs: Sequence[jax.ShapeDtypeStruct],
    *,
    input_kinds: Sequence[int],
    scalar_f64_values: Sequence[float] = (),
    scalar_i32_values: Sequence[int] = (),
    input_output_aliases: dict[int, int] | None = None,
) -> tuple[jax.Array, ...]:
    """Launch a compiled kernel from JAX through the XLA FFI target.

    ``input_kinds`` gives each kernel argument before the outputs as
    ``ABI_ARRAY``, ``ABI_SCALAR_F64``, ``ABI_SCALAR_F32`` or
    ``ABI_SCALAR_I32``. Array kinds consume ``inputs`` in order, the real
    scalar kinds ``scalar_f64_values`` and the integer kind
    ``scalar_i32_values``. Outputs are always
    arrays, shaped by ``output_specs``.

    ``input_output_aliases`` maps an array input's index to the output that
    shares its buffer, so the kernel finds that output holding the input's
    values when it starts.

    Returns:
        One array per entry of ``output_specs``.
    """

    if isinstance(launch, (CpuLaunch, HipLaunch)):
        return _cpu_call(
            launch,
            inputs,
            output_specs,
            input_kinds,
            scalar_f64_values,
            scalar_i32_values,
        )
    register_target()
    attrs = {
        "function": np.int64(launch.function),
        "grid_x": np.int64(launch.grid[0]),
        "grid_y": np.int64(launch.grid[1]),
        "grid_z": np.int64(launch.grid[2]),
        "block_x": np.int64(launch.block[0]),
        "block_y": np.int64(launch.block[1]),
        "block_z": np.int64(launch.block[2]),
        "shared_mem": np.int64(launch.shared_mem),
        "arg_kinds": np.asarray(
            tuple(input_kinds) + (ABI_ARRAY,) * len(output_specs), dtype=np.int64
        ),
        "scalar_f64_values": np.asarray(tuple(scalar_f64_values), dtype=np.float64),
        "scalar_i32_values": np.asarray(tuple(scalar_i32_values), dtype=np.int32),
    }
    result = jax.ffi.ffi_call(
        _TARGET_NAME,
        tuple(output_specs),
        has_side_effect=False,
        custom_call_api_version=_CUSTOM_CALL_API_VERSION,
        input_output_aliases=input_output_aliases,
    )(*inputs, **attrs)
    if isinstance(result, jax.Array):
        return (result,)
    return tuple(result)
