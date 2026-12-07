# `test/python_api` — reserved for Phase 2+ (pytest suite)

Empty on purpose. Reserved home for the Phase 2+ pytest suite (readers, decoders, iterators,
API-contract, pipeline — see `rocal-test-suite-revamp-plan.md` §2.1, §3.3-§3.6). Not part of
Phase 0 or Phase 1 — created now only so the layout is stable and later phases land in their
final place.

This is the revamped counterpart to the legacy `tests/python_api`, which stays frozen (per
`test/TESTING.md`) until it is migrated or retired. Named `python_api` to match that legacy folder
name, for the same reason `test/cpp_api` matches its legacy counterpart's name: so the eventual
cut-over does not require renaming paths that are not otherwise changing.

## Planned contents (not present yet)

```
python_api/
  conftest.py            device param, data root, seeded RNG, pipeline lifecycle
  test_readers/           reader/loader conformance matrix (Phase 5)
  test_decoders/
  test_augmentations/     backend-equivalence (CPU vs GPU) checks
  test_api_contract/      signature/arity/enum round-trip (Phase 3) -- replaces legacy
                          tests/pybind print-loops
  test_iterators/         pytorch / tf / jax / generic
  test_pipeline/
```
