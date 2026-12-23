# rocAL agent instructions

## Code coverage
To measure, reproduce or raise code coverage, follow `.agent/skills/code-coverage/SKILL.md`
(build with coverage instrumentation, run the ctest suites and the `coverage_extended` tests on the CPU and
HIP backends, report with `llvm-cov`). New coverage tests go under `tests/cpp_api/coverage_extended`
(C++ sections) or `tests/python_api/coverage_extended_py.py`, are registered with ctest, and must not
change library source.

Other skills for this repository live under `.claude/skills/` (for example `rocal-validate`) and `.agent/skills/`.
