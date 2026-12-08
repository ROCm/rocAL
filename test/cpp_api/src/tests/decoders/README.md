# `decoders/`

Empty on purpose. Decode is only ever exercised as plumbing today, not tested in its own right:

- `../pipeline/basic_pipeline_test.cpp`'s `Pipeline/BasicPipelineRocJpegTest` already covers rocJPEG
  hardware decode as part of a pipeline-lifecycle check.
- Every op test's `DecodeFixture` (see `../../framework/tensor_setup.hpp`) uses decode purely to
  get a deterministic input tensor for an op comparison -- it is not itself under test there.

There is no dedicated decoder-conformance phase analogous to `../readers/`'s Phase 5 (see
`rocal-test-suite-revamp-plan.md` §3.6). The only other planned decoder-specific work is a much
thinner future Phase 3 check (§3.4, line 572) that asserts every `decoders.*` symbol has the
right signature/arity -- not a real decode-correctness matrix. This folder exists now so that
whichever of those lands first has an obvious home, without requiring another directory-structure
change at that point.
