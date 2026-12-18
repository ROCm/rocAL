# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Checks that Pipeline.rocal_release() is idempotent, thread-safe, and releases
unreleased pipelines cleanly at process exit without double-freeing."""

import os
import subprocess
import sys
import textwrap

print('rocAL PyBind Pipeline Release')

failures = []


def check(condition, description, detail=''):
    print(('PASSED: ' if condition else 'FAILED: ') + description)
    if not condition:
        if detail:
            print(detail)
        failures.append(description)


def run_scenario(name, body):
    script = textwrap.dedent("""\
        import threading
        import time
        import amd.rocal.pipeline as pl
        from amd.rocal.pipeline import Pipeline
        from amd.rocal.plugin.generic import ROCALGenericIterator

        _orig_release = pl.b.rocalRelease
        _release_count = 0

        def _counting_release(handle):
            global _release_count
            _release_count += 1
            print(f"NATIVE_RELEASE {_release_count}", flush=True)
            return _orig_release(handle)

        pl.b.rocalRelease = _counting_release

        def make_pipeline():
            return Pipeline(batch_size=1, num_threads=1, device_id=0, rocal_cpu=True)

        def make_iterator(pipe):
            it = ROCALGenericIterator.__new__(ROCALGenericIterator)
            it.loader = pipe
            return it
    """) + "\n" + textwrap.dedent(body)

    proc = subprocess.run(
        [sys.executable, "-B", "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        env=os.environ.copy(),
    )
    releases = sum(1 for line in proc.stdout.splitlines() if line.startswith("NATIVE_RELEASE "))
    ok = (proc.returncode == 0 and releases == 1 and "Traceback" not in proc.stderr)
    detail = f"  rc={proc.returncode} releases={releases}\n  stdout={proc.stdout!r}\n  stderr={proc.stderr!r}"
    check(ok, f"{name} exits 0 with exactly one native release", detail)


run_scenario(
    "explicit release then iterator __del__",
    """\
    pipe = make_pipeline()
    it = make_iterator(pipe)
    pipe.rocal_release()
    """,
)

run_scenario(
    "del iterator then explicit release",
    """\
    pipe = make_pipeline()
    it = make_iterator(pipe)
    del it
    pipe.rocal_release()
    """,
)

run_scenario(
    "two iterators sharing one pipeline",
    """\
    pipe = make_pipeline()
    it1 = make_iterator(pipe)
    it2 = make_iterator(pipe)
    """,
)

run_scenario(
    "unreleased pipeline at process exit",
    """\
    pipe = make_pipeline()
    """,
)

run_scenario(
    "concurrent release and atexit wait for completion",
    """\
    entered = threading.Event()
    finished = threading.Event()
    handle_seen_during_release = []

    def _slow_release(handle):
        entered.set()
        handle_seen_during_release.append(pipe._handle)
        time.sleep(0.1)
        status = _counting_release(handle)
        finished.set()
        return status

    pl.b.rocalRelease = _slow_release
    pipe = make_pipeline()

    t = threading.Thread(target=pipe.rocal_release, daemon=True)
    t.start()
    assert entered.wait(timeout=5.0), "first release did not start"

    # Concurrent caller / exit hook must block until native release completes.
    pl._release_live_pipelines()
    assert finished.is_set(), "atexit returned before in-progress release finished"
    assert handle_seen_during_release == [None], f"handle not cleared before teardown: {handle_seen_during_release}"
    assert pipe not in pl._live_pipelines, "pipeline still in _live_pipelines after release"
    t.join(timeout=5.0)
    """,
)

if failures:
    print(f'\n{len(failures)} check(s) failed.')
    sys.exit(1)
print('\nAll pipeline release checks passed.')
