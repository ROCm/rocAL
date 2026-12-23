# rocAL

AMD ROCm Augmentation Library (rocAL) - version 2.5.0. A data-loading and augmentation library for deep-learning pipelines, with `CPU` and `HIP` backends, a C++ API and a Python API (`rocal_pybind`).

## Project Structure

```
rocAL/
├── rocAL/                         # Core library (librocal.so)
│   ├── include/                   # Public and internal headers
│   ├── source/                    # Loaders, readers, decoders, augmentations, metadata, pipeline
│   ├── rocAL_hip/                 # HIP kernels
│   └── proto/                     # Protobuf definitions
├── rocAL_pybind/                  # Python bindings (rocal_pybind) and the Python package
├── plugins/                       # Optional plugins (e.g. FFmpeg/rocDecode video)
├── tests/                         # Test suites
│   ├── cpp_api/                   # C++ ctest programs
│   │   └── coverage_extended/     # Extended code-coverage test program (sections)
│   ├── python_api/                # Python API tests (incl. coverage_extended.py)
│   ├── pybind/                    # ctest registration for the Python tests
│   └── testScripts/               # Shell-driven test scripts
├── cmake/  utils.cmake            # CMake Find modules and helpers
├── tools/  data/  test/           # Helper scripts (im2rec, tar2idx), sample images/videos, common test code
├── docs/                          # Documentation
├── docker/  DEBIAN/               # Docker and packaging files
├── .github/workflows/             # GitHub Actions workflows
├── .agent/skills/                 # Agent skills (code-coverage)
└── CMakeLists.txt                 # Top-level CMake (project: rocal)
```

## Build System

CMake >= 3.10, C++17.

### Key CMake Options

| Option | Values | Default | Description |
|--------|--------|---------|-------------|
| `BACKEND` | `HIP`, `CPU` | `HIP` | Compute backend (`CPU` also turns `GPU_SUPPORT` off; falls back to `CPU` if HIP is not found) |
| `GPU_TARGETS` | gfx list | built-in list | GPU architectures to build for (`GPU_ARCHS` env var also accepted) |
| `CMAKE_BUILD_TYPE` | `Release`, `Debug` | `Release` | Coverage instrumentation only applies to `Debug` |
| `GPU_SUPPORT` | `ON`/`OFF` | `ON` | Build with GPU support |
| `BUILD_PYPACKAGE` | `ON`/`OFF` | `ON` | Build the Python package (supported Python 3.9 - 3.14; `PYTHON_VERSION_SUGGESTED` picks one) |
| `ROCAL_VIDEO_PLUGIN` | `ON`/`OFF` | `ON` | Build FFmpeg/rocDecode video support as a plugin |
| `ENABLE_CODE_COVERAGE` | `ON`/`OFF` | `OFF` | LLVM source-based coverage instrumentation (ignored unless `CMAKE_BUILD_TYPE=Debug`) |
| `ROCAL_COVERAGE_TESTS` | `ON`/`OFF` | `OFF` | Also register the slow Jenkins-parity ctest entries (needs `ROCAL_DATA_PATH`). The `coverage_extended` tests are registered whenever `ROCAL_DATA_PATH` is set |

### Build Commands

```bash
mkdir build && cd build
cmake .. -DBACKEND=HIP     # or -DBACKEND=CPU
make -j$(nproc)
```

## Testing

Tests are registered with ctest (no gtest). Run them from the build directory:

```bash
ctest -VV
```

Python tests are registered from `tests/pybind` and need `rocal_pybind` installed under `ROCM_PATH`.
The extended coverage tests need the `ROCAL_DATA_PATH` environment variable (a MIVisionX-data checkout; files are read from `$ROCAL_DATA_PATH/rocal_data`).
CI (`.github/workflows/conformance-hip.yml`) builds with `cmake ..` and runs `ctest -VV`.

## Code Coverage

The `code-coverage` skill (`.agent/skills/code-coverage/SKILL.md`) builds with `-DCMAKE_BUILD_TYPE=Debug -DROCAL_COVERAGE_TESTS=ON` and the LLVM flags `-fprofile-instr-generate -fcoverage-mapping` passed through `CMAKE_CXX_FLAGS` (host-side only for HIP), runs the ctest suites and
`tests/cpp_api/coverage_extended` on the CPU and HIP backends, and reports CPU, HIP and union coverage with `llvm-cov`.
New coverage tests go in `tests/cpp_api/coverage_extended` (C++ sections) or `tests/python_api/coverage_extended.py`,
are registered with ctest, and must not change library source.
Skills live under `.agent/skills/`; tools that do not discover that directory should read the `SKILL.md` directly.

## Dependencies

Detected at configure time (see `rocAL/CMakeLists.txt` and `cmake/`): ROCm HIP (HIP backend), MIVisionX, half, protobuf, OpenMP, libjpeg/TurboJpeg, LMDB 0.9.31, RapidJSON, libsndfile, libtar.
**Optional:** rocDecode, rocJPEG, hipFile, FFmpeg (video plugin).
