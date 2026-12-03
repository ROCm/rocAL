# `test/fixtures` — reserved for Phase 1 test data generation

Empty on purpose. This folder is reserved for Phase 1's synthetic test-fixture generator (see
`rocal-test-suite-revamp-plan.md`, §2.5 and Appendix B).

The intent (not implemented here yet): generate small, synthetic input images at test time
instead of depending on or storing golden/reference images — removing the dependency on the
external, SSH-only `MIVisionX-data` mirror for anything this suite itself needs to run. No
stored goldens are checked in; correctness is judged by comparing rocAL's own output against an
in-process oracle (see `test/cpp_api/README.md`), not by diffing against a committed image.

## Planned shape (not present yet)

```
fixtures/
  generate_fixtures.py   synthetic JPEG (and later other format) fixture generation, stdlib +
                          Pillow only; invoked by the Phase 1 CMake build, not checked in as
                          generated output
```
