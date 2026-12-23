# ctest registration for the coverage_extended program (included from ../CMakeLists.txt, inside the
# "Extended code coverage" block, so cov_build_test / cov_run / COV_DEVICES / ROCAL_DATA are available).
#   rocal_coverage_extended <section> <device> <data_root>
# One ctest per section and device (device 1 only for the HIP backend). Every section prints
# "rocal_coverage_extended <section>: N checks, 0 failures" when it passes.
cov_build_test(cov_ext coverage_extended)
set(COV_EXT_SECTIONS loaders meta aug pipeline errors voxel)
foreach(dev ${COV_DEVICES})
  foreach(sec ${COV_EXT_SECTIONS})
    cov_run(coverage_extended_${sec}_dev${dev} cov_ext rocal_coverage_extended ${sec} ${dev} ${ROCAL_DATA})
    set_tests_properties(coverage_extended_${sec}_dev${dev} PROPERTIES
        PASS_REGULAR_EXPRESSION "rocal_coverage_extended ${sec}: [0-9]+ checks, 0 failures")
  endforeach()
endforeach()
