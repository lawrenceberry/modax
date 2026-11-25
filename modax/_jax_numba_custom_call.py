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
import subprocess
import sysconfig
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, cast

import jax
import numpy as np
from jax.typing import ArrayLike
from numba_cuda_mlir.descriptor import MLIRDispatcher
from numba_cuda_mlir.numba_cuda.types import Type

from modax import _precision

_CAPSULE_NAME = b"xla._CUSTOM_CALL_TARGET"
_TARGET_NAME = "modax_numba_cuda_abi_launch"
_CUSTOM_CALL_API_VERSION = 4

ABI_ARRAY = 0
ABI_HELD = 3  # an input the kernel does not take: held so that its buffer outlives a side launch
ABI_SCALAR_F64 = 1
ABI_SCALAR_F32 = (
    4  # a real scalar of a single precision kernel, from the same list of values
)
ABI_SCALAR_I32 = 2


@dataclass(frozen=True)
class CudaLaunch:
    """A compiled kernel's ``CUfunction`` pointer and launch geometry."""

    function: int
    grid: tuple[int, int, int]
    block: tuple[int, int, int]
    shared_mem: int = 0
    # Launch on a side stream, beside what follows on the caller's: a later kernel may read
    # this one's outputs while it writes them.
    side: bool = False
    zero_ret: int = -1  # an output to zero before the launch, or none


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

// A launch on the side stream: the kernel runs beside what the caller's stream
// does next. A later kernel on the caller's stream may read its outputs while
// it writes them.
using CuStreamSynchronize = int (*)(void*);
using CuStreamCreate = int (*)(void**, unsigned int);
using CuMemsetD32 = int (*)(unsigned long long, unsigned int, size_t);

struct SideApi {
  CuStreamSynchronize synchronize = nullptr;
  CuMemsetD32 memset32 = nullptr;
  void* stream = nullptr;
};

static SideApi& LoadSideApi() {
  static std::once_flag once;
  static SideApi api;
  std::call_once(once, []() {
    void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (lib == nullptr) return;
    api.synchronize = reinterpret_cast<CuStreamSynchronize>(dlsym(lib, "cuStreamSynchronize"));
    api.memset32 = reinterpret_cast<CuMemsetD32>(dlsym(lib, "cuMemsetD32_v2"));
    auto create = reinterpret_cast<CuStreamCreate>(dlsym(lib, "cuStreamCreate"));
    if (create != nullptr && create(&api.stream, 1 /* non-blocking */) != 0) api.stream = nullptr;
  });
  return api;
}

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
    int64_t shared_mem, int64_t side, int64_t zero_ret,
    ffi::Span<const int64_t> arg_kinds,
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
    } else if (kind == 3) {
      // held, not passed: a buffer a kernel on the side stream still reads
      if (arg_idx >= args.size()) {
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, "no buffer to hold");
      }
      ++arg_idx;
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

  if (zero_ret >= 0) {
    // an output the kernel's threads count in through atomics: zero before any of them runs
    SideApi& api = LoadSideApi();
    if (api.memset32 == nullptr || static_cast<size_t>(zero_ret) >= rets.size()) {
      return ffi::Error(ffi::ErrorCode::kInternal, "no output to zero");
    }
    auto buf = rets.get<ffi::AnyBuffer>(static_cast<size_t>(zero_ret));
    if (!buf.has_value()) return buf.error();
    size_t count = 1;
    for (int64_t d : buf.value()->dimensions()) count *= static_cast<size_t>(d);
    if (api.memset32(reinterpret_cast<unsigned long long>(buf.value()->untyped_data()), 0u, count) != 0) {
      return ffi::Error(ffi::ErrorCode::kInternal, "cuMemsetD32 failed");
    }
  }
  if (side != 0) {
    SideApi& api = LoadSideApi();
    if (api.stream == nullptr || api.synchronize == nullptr) {
      return ffi::Error(ffi::ErrorCode::kInternal, "no side stream for the launch");
    }
    // the inputs come from work queued on the caller's stream
    if (api.synchronize(stream) != 0) {
      return ffi::Error(ffi::ErrorCode::kInternal, "cuStreamSynchronize failed");
    }
    stream = api.stream;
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
        .Attr<int64_t>("side")
        .Attr<int64_t>("zero_ret")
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


def make_launch(
    kernel: MLIRDispatcher,
    argtypes: Sequence[Type],
    *,
    grid: int | Sequence[int],
    block: int | Sequence[int],
    shared_mem: int = 0,
    side: bool = False,
    zero_ret: int = -1,
) -> CudaLaunch:
    """Compile ``kernel`` for ``argtypes`` and bundle it with its launch geometry.

    ``grid`` and ``block`` take an int or up to three dimensions, padded to
    three with ones. ``shared_mem`` is the dynamic shared memory per block, in
    bytes.

    Raises:
        ValueError: If ``grid`` or ``block`` is empty or has more than three
            dimensions.
    """
    return CudaLaunch(
        function=compile_kernel(kernel, argtypes),
        grid=_as_3d(grid),
        block=_as_3d(block),
        shared_mem=int(shared_mem),
        side=bool(side),
        zero_ret=int(zero_ret),
    )


def ffi_abi_call(
    launch: CudaLaunch,
    inputs: Sequence[ArrayLike],
    output_specs: Sequence[jax.ShapeDtypeStruct],
    *,
    input_kinds: Sequence[int],
    scalar_f64_values: Sequence[float] = (),
    scalar_i32_values: Sequence[int] = (),
) -> tuple[jax.Array, ...]:
    """Launch a compiled kernel from JAX through the XLA FFI target.

    ``input_kinds`` gives each kernel argument before the outputs as
    ``ABI_ARRAY``, ``ABI_SCALAR_F64`` or ``ABI_SCALAR_I32``. Array kinds
    consume ``inputs`` in order and scalar kinds consume
    ``scalar_f64_values`` or ``scalar_i32_values``. Outputs are always
    arrays, shaped by ``output_specs``.

    Returns:
        One array per entry of ``output_specs``.
    """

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
        "side": np.int64(launch.side),
        "zero_ret": np.int64(launch.zero_ret),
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
    )(*inputs, **attrs)
    if isinstance(result, jax.Array):
        return (result,)
    return tuple(result)
