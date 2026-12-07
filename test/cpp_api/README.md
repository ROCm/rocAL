# `test/cpp_api` — reserved for Phase 1 (GTest suite)

Empty on purpose. This folder is reserved for Phase 1 of the test-suite revamp (see
`rocal-test-suite-revamp-plan.md` at the repository root and `test/TESTING.md`'s phase summary) — a
C++ GTest suite that replaces the legacy `tests/cpp_api/unit_tests.cpp` switch statement with
per-case `TEST_P`s.

Nothing is implemented here yet. Phase 1 work is tracked separately and will land in this
folder as its own, independent CMake project (not wired into the top-level build until it is
stabilized and validated — see the cut-over plan in `rocal-test-suite-revamp-plan.md`).

Named `cpp_api` (matching the legacy `tests/cpp_api` name, not `cpp_api_v2` or similar) so that
the eventual cut-over — deleting legacy `tests/` and promoting this tree in its place — does not
require touching any path that is not already changing.

## Planned shape (not present yet)

```
cpp_api/
  CMakeLists.txt        own project(); BUILD_TESTING gate; installs its own test binary
  cmake/                 build helper modules (GoogleTest fetch/discovery, grouped-test registration)
  src/
    main.cpp             entry point (backend/fixture/RPP-version banner)
    framework/            the harness: tensor/grid/tolerance helpers, a rocAL-side pipeline
                           runner, an in-process RPP oracle, skip-list plumbing, assertion and
                           reporting glue
    tests/
      augmentations/      per-op suites (one translation unit per op or small op family)
      nonrpp/             contract tests for ops with no direct RPP kernel oracle
      pipeline/            pipeline/fixture sanity tests
  selftest/              a pure-CPU self-test of the framework itself (no rocAL/RPP required)
```

See `test/common/skip_list.py` for the skip-list source of truth this suite will consume, and
`test/README.md` for how this folder relates to Phase 0's `common/` and `test_scripts/`.
