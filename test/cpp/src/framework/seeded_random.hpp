/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved. See reporter.hpp for the
full license text (identical across this directory's files).
*/

// Option A for the deferred random-parameter ops (random_ops_option_a plan): independently
// replicate, inside this test binary, the exact deterministic draw rocAL's own ParameterFactory
// makes -- instead of reading the drawn value back out of rocAL's internals (Option B, rejected;
// see TESTING.md for the full writeup of why).
//
// Every piece of this is copied verbatim from rocAL's own source, not guessed:
//   - ParameterFactory::set_seed() (rocAL/source/parameters/parameter_factory.cpp): seeds a
//     std::seed_seq with the single unsigned seed value, then ss.generate(...) fills a
//     MAX_SEEDS(1024)-sized std::vector<int64_t> -- SeededDrawSequence below is that exact
//     recipe.
//   - ParameterFactory::get_seed_from_seedsequence() (same file): hands out that vector's
//     entries in order, wrapping at MAX_SEEDS -- SeededDrawSequence::next() mirrors this.
//   - UniformRand<T>'s constructor and renew_value() (rocAL/include/parameters/parameter_random.h):
//     seeds a std::mt19937 with the sub-seed, then rescales each draw into [start, end] with
//     val/generator.max() * (end-start) + start -- ReplicateUniformDraw below is that formula.
//
// Each op's Node constructor builds one ParameterVX<T> member per random parameter, in a fixed,
// already-read-from-source declared order (see each op's own test file header comment for the
// citation), and ParameterVX<T>'s constructor (rocAL/include/parameters/parameter_vx.h)
// unconditionally calls ParameterFactory::create_uniform_rand_param<T>() -- i.e. every one of
// those members consumes exactly one sub-seed slot, in declared order, regardless of whether the
// op ends up using a Fixed or random value. A test for a plain (non-Fixed) op therefore needs to:
//   1. call rocalSetSeed(kSeed) (the same value used below) before building its pipeline,
//   2. construct one SeededDrawSequence(kSeed),
//   3. call next() once per ParameterVX member the op's constructor declares, in that exact
//      order, to get each member's sub-seed,
//   4. feed each sub-seed through ReplicateUniformDraw/ReplicateUniformIntDraw with that
//      member's own RANGE constants to get the value rocAL will actually use,
//   5. pass that value explicitly (not NULL) to both the real rocal*() call and the rppt_*
//      oracle call.
//
// kSkipDraws below is the one thing not derivable from a static read alone, and was confirmed
// empirically (not assumed) via the Rotate pilot (rotate_test.cpp): UniformRand's own constructor
// already draws once, as a single scalar value (its member-init calls renew(), and renew()'s
// dispatch takes the renew_value() branch here because _param_values is still empty at
// construction time -- create_array() has not been called yet). MasterGraph::update_node_parameters()
// (master_graph.cpp) then draws again, unconditionally, before the very first _graph->process()
// call for the first batch (confirmed by reading output_routine()'s loop body:
// update_node_parameters() precedes _graph->process() on every iteration, including the first) --
// but by then create_node() has already called create_array(batch_size) (every op in this slice's
// scope does -- confirmed per op before writing its test), so this second renew() takes the
// renew_array() branch instead: one fresh draw per sample in the batch, assigned in order
// (rocAL/include/parameters/parameter_random.h's renew_array(): `for (i=0;i<_size;i++) {
// renew_value(); _param_values[i] = _updated_val; }`). So the values actually used for a
// kDefaultSize.n-sized batch are draws #2..#(1+n), one per sample index in order -- skipDraws=1
// discards the first (construction's, never used), then the next `n` draws are the per-sample
// array, in sample order.

#ifndef ROCAL_TEST_SEEDED_RANDOM_H
#define ROCAL_TEST_SEEDED_RANDOM_H

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

namespace rocaltest {

// The seed every op test in Waves 0-3 uses, on both sides (rocalSetSeed(kSeed) and
// SeededDrawSequence(kSeed)). Any fixed value works -- 0 matches rocAL's own out-of-the-box
// default (master_graph.cpp's unconditional set_seed(0)), so using it here too means a
// forgotten rocalSetSeed call on either side still happens to agree, rather than failing in a
// way that looks unrelated to the real bug class this mechanism guards against.
inline constexpr unsigned kSeed = 0;

// How many ParameterFactory-backed values are drawn, unconditionally, before the one actually
// used in a single-batch test's one processed output -- see the file comment above. Confirmed
// empirically via the Rotate pilot, not assumed.
inline constexpr int kSkipDraws = 1;

// Mirrors ParameterFactory::set_seed()/get_seed_from_seedsequence() exactly (parameter_factory.h's
// MAX_SEEDS=1024, parameter_factory.cpp's set_seed/get_seed_from_seedsequence bodies).
class SeededDrawSequence {
   public:
    explicit SeededDrawSequence(unsigned seed) {
        subSeeds_.resize(kMaxSeeds);
        std::seed_seq ss{seed};
        ss.generate(subSeeds_.begin(), subSeeds_.end());
    }

    // One call per ParameterVX member, in that member's declared construction order.
    int64_t next() {
        const int64_t s = subSeeds_[idx_];
        idx_ = (idx_ + 1) % kMaxSeeds;
        return s;
    }

   private:
    static constexpr unsigned kMaxSeeds = 1024;  // parameter_factory.h's MAX_SEEDS
    std::vector<int64_t> subSeeds_;
    unsigned idx_ = 0;
};

// Mirrors UniformRand<T>'s renew_value() (parameter_random.h lines 60-71) exactly: the
// single_value() shortcut (start==end always returns start without consuming the generator) and
// the double-precision rescale formula.
template <typename T>
inline T RescaleDraw(std::mt19937::result_type val, std::mt19937& generator, T start, T end) {
    return static_cast<T>((static_cast<double>(val) / static_cast<double>(generator.max())) *
                               (static_cast<double>(end) - static_cast<double>(start)) +
                           static_cast<double>(start));
}

// One ParameterVX member's full per-sample draw for a `batchSize`-sized batch: discards
// `skipDraws` initial draws (the construction-time one, never used by any processed batch -- see
// the file comment above), then returns the next `batchSize` draws in order, one per sample
// index, exactly matching renew_array()'s `for (i=0;i<_size;i++) { renew_value();
// _param_values[i] = _updated_val; }` loop against the SAME std::mt19937 instance.
template <typename T>
inline std::vector<T> ReplicateUniformDrawArray(T start, T end, int64_t subSeed,
                                                 unsigned batchSize, int skipDraws = kSkipDraws) {
    std::vector<T> out(batchSize);
    if (start == end) {
        std::fill(out.begin(), out.end(), start);
        return out;
    }
    std::mt19937 generator(static_cast<unsigned>(subSeed));
    for (int i = 0; i < skipDraws; ++i) generator();
    for (unsigned i = 0; i < batchSize; ++i) out[i] = RescaleDraw<T>(generator(), generator, start, end);
    return out;
}

// Convenience wrapper for the (common, in this slice's kDefaultSize) batchSize==1 case, or for
// double-checking a single sample's value against ReplicateUniformDrawArray's [0]. Still consumes
// the same skipDraws + 1 draws from a fresh generator -- not a shortcut that skips fewer.
template <typename T>
inline T ReplicateUniformDraw(T start, T end, int64_t subSeed, int skipDraws = kSkipDraws) {
    return ReplicateUniformDrawArray<T>(start, end, subSeed, 1, skipDraws)[0];
}

// Like ReplicateUniformDrawArray, but yields one rescaled draw at a time on demand, for
// algorithms whose total draw count depends on runtime control flow rather than being known up
// front -- RocalRandomCropParam::fill_crop_dims()'s rejection-sampling retry loop (random_crop_
// test.cpp) is the motivating case: how many times area_factor/aspect_ratio get redrawn depends
// on whether each attempt's crop turns out valid, which this test's replica of that loop decides
// at runtime, the same way the real code does. Consumes the same skipDraws initial discards as
// every other replication here, then each next() call draws and rescales exactly one more value
// from the same std::mt19937 instance -- mirroring a real Parameter<T> member's sequence of
// .renew() calls one at a time instead of precomputing a fixed batchSize array up front.
template <typename T>
class SeededUniformStream {
   public:
    SeededUniformStream(T start, T end, int64_t subSeed, int skipDraws = kSkipDraws)
        : start_(start), end_(end), generator_(static_cast<unsigned>(subSeed)) {
        for (int i = 0; i < skipDraws; ++i) generator_();
    }

    // Mirrors UniformRand<T>::renew_value() exactly (parameter_random.h:60-71): the generator is
    // *always* drawn from, even when single_value() (start==end) is true -- renew_value() only
    // discards that draw's value in that case, it does not skip consuming it. Unlike
    // ReplicateUniformDrawArray's start==end shortcut above (safe there only because none of this
    // slice's RANGE constants are ever single-valued), this stream is built for a retry loop
    // whose total draw count is exactly what's under test, so under-consuming here would silently
    // desync every later draw -- not worth the risk for a case that doesn't arise in practice
    // anyway.
    T next() {
        const auto val = generator_();
        if (start_ == end_) return start_;
        return RescaleDraw<T>(val, generator_, start_, end_);
    }

   private:
    T start_, end_;
    std::mt19937 generator_;
};

}  // namespace rocaltest

#endif  // ROCAL_TEST_SEEDED_RANDOM_H
