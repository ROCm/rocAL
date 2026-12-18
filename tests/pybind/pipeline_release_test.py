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
        import base64
        import gc
        import os
        import shutil
        import tempfile
        import threading
        import time
        import numpy as np
        import amd.rocal.fn as fn
        import amd.rocal.pipeline as pl
        import amd.rocal.types as types
        from amd.rocal.pipeline import Pipeline
        from amd.rocal.plugin.generic import ROCALGenericIterator

        _TINY_JPEG = base64.b64decode(
            "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDABALDA4MChAODQ4SERATGCgaGBYWGDEjJR0oOjM9PDkzODdASFxOQERXRTc4UG1RV19iZ2hnPk1xeXBkeFxlZ2P/2wBDARESEhgVGC8aGi9jQjhCY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2P/wAARCAAQABADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwC1RRRXjnMf/9k="
        )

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

    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
            env=os.environ.copy(),
        )
    except subprocess.TimeoutExpired:
        check(False, f"{name} exits 0 with exactly one native release",
              "  timed out (likely a teardown deadlock)")
        return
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
    "unreleased built pipeline with active reader at process exit",
    """\
    tmpdir = tempfile.mkdtemp(prefix="rocal_release_test_")
    try:
        cls_dir = os.path.join(tmpdir, "c0")
        os.makedirs(cls_dir)
        for i in range(8):
            with open(os.path.join(cls_dir, f"{i:02d}.jpg"), "wb") as f:
                f.write(_TINY_JPEG)

        pipe = Pipeline(batch_size=2, num_threads=2, device_id=0, rocal_cpu=True)
        with pipe:
            jpegs, _ = fn.readers.file(file_root=tmpdir)
            decoded = fn.decoders.image(jpegs, file_root=tmpdir, output_type=types.RGB)
            out = fn.resize(decoded, resize_width=16, resize_height=16)
            pipe.set_outputs(out)
        pipe.build()
        assert pipe.rocal_run() == 0
        tensor = pipe.get_output_tensors()[0]
        buf = np.empty(tensor.dimensions(), dtype=np.float32)
        tensor.copy_data(buf)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    # Intentionally omit pipe.rocal_release(); atexit must stop loader threads and release once.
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
    state = pipe._release_state

    t = threading.Thread(target=pipe.rocal_release, daemon=True)
    t.start()
    assert entered.wait(timeout=5.0), "first release did not start"

    # Concurrent caller / exit hook must block until native release completes.
    pl._release_live_pipelines()
    assert finished.is_set(), "atexit returned before in-progress release finished"
    assert handle_seen_during_release == [None], f"handle not cleared before teardown: {handle_seen_during_release}"
    assert state not in pl._live_releases, "release state still tracked after release"
    t.join(timeout=5.0)
    """,
)

run_scenario(
    "rocalRelease triggering cyclic GC re-enters release without deadlock",
    """\
    # A rocalRelease that triggers cyclic GC can finalize another iterator referencing the same
    # pipeline on this thread, re-entering release() while native teardown is in progress. The lock
    # is not held across the native call, so re-entry just observes _releasing and returns.
    pipe = make_pipeline()
    it = make_iterator(pipe)
    it._self_ref = it  # reference cycle so only gc.collect() collects it
    del it

    def _gc_then_release(handle):
        gc.collect()  # finalizes the cyclic iterator -> loader.rocal_release(wait=False) re-enters
        return _counting_release(handle)

    pl.b.rocalRelease = _gc_then_release
    pipe.rocal_release()  # must return without deadlocking
    assert pipe._release_state.released, "release did not complete"
    """,
)

run_scenario(
    "worker-thread finalizer re-entering during native teardown does not deadlock",
    """\
    # Mimics fn.python_function: native rocalRelease holds no Python lock and blocks until worker
    # threads join. While the main thread's release is mid-native-call, a *different* thread (a
    # stand-in for a rocAL worker whose callback GC-finalizes an iterator for this same pipeline)
    # re-enters release() via an iterator __del__ (wait=False). It must return immediately instead
    # of blocking on the lock, or native teardown -- which is waiting on that worker -- would hang.
    pipe = make_pipeline()
    state = pipe._release_state

    in_native = threading.Event()
    worker_done = threading.Event()
    worker_blocked = [False]

    def _blocking_release(handle):
        in_native.set()
        # Hold inside the native call until the worker has re-entered and returned.
        if not worker_done.wait(timeout=10.0):
            worker_blocked[0] = True  # worker never returned -> it deadlocked on the lock
        return _counting_release(handle)

    pl.b.rocalRelease = _blocking_release

    def _worker():
        assert in_native.wait(timeout=10.0), "native release never started"
        it = make_iterator(pipe)  # its __del__ calls loader.rocal_release(wait=False)
        del it  # finalizer re-enters release() while teardown is in progress; must not block
        worker_done.set()

    t = threading.Thread(target=_worker)
    t.start()
    pipe.rocal_release()  # explicit (wait=True): claims and runs native teardown
    t.join(timeout=10.0)

    assert worker_done.is_set(), "worker finalizer blocked on in-progress release (deadlock)"
    assert not worker_blocked[0], "native teardown saw the worker fail to return in time"
    assert state.released, "release did not complete"
    """,
)

run_scenario(
    "bare pipeline collected mid-program keeps borrowed output tensors valid",
    """\
    # Pipeline has no __del__: a bare pipeline collected by GC must NOT release eagerly, or output
    # tensors borrowed from it (e.g. a helper returning get_output_tensors()[0]) become dangling.
    # The atexit hook releases it exactly once at process end.
    tmpdir = tempfile.mkdtemp(prefix="rocal_release_test_")
    try:
        cls_dir = os.path.join(tmpdir, "c0")
        os.makedirs(cls_dir)
        for i in range(8):
            with open(os.path.join(cls_dir, f"{i:02d}.jpg"), "wb") as f:
                f.write(_TINY_JPEG)

        def borrow_tensor():
            pipe = Pipeline(batch_size=2, num_threads=2, device_id=0, rocal_cpu=True)
            with pipe:
                jpegs, _ = fn.readers.file(file_root=tmpdir)
                decoded = fn.decoders.image(jpegs, file_root=tmpdir, output_type=types.RGB)
                out = fn.resize(decoded, resize_width=16, resize_height=16)
                pipe.set_outputs(out)
            pipe.build()
            assert pipe.rocal_run() == 0
            return pipe.get_output_tensors()[0]  # pipe local goes out of scope on return

        tensor = borrow_tensor()
        gc.collect()  # pipe is now unreferenced; without eager __del__ its tensors stay valid
        assert _release_count == 0, f"pipeline released while a tensor was still borrowed ({_release_count})"
        buf = np.empty(tensor.dimensions(), dtype=np.float32)
        tensor.copy_data(buf)  # would read freed memory if the pipeline had been released
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    # atexit releases the still-tracked pipeline exactly once.
    """,
)

run_scenario(
    "same-thread custom finalizer re-entering with wait=True does not self-deadlock",
    """\
    # A custom finalizer using the default wait=True can be run by GC on the same thread that is
    # mid native teardown. It must return immediately instead of waiting on a completion event
    # that only this (now-blocked) thread can set, or it deadlocks against itself.
    pipe = make_pipeline()
    reentered = []

    class _Finalizer(object):
        def __init__(self, p):
            self.p = p
        def __del__(self):
            reentered.append(True)
            self.p.rocal_release()  # default wait=True, same thread, mid-teardown

    def _gc_then_release(handle):
        gc.collect()  # finalizes _Finalizer on THIS thread -> rocal_release(wait=True) re-enters
        return _counting_release(handle)

    f = _Finalizer(pipe)
    f._self = f  # reference cycle so only gc.collect() collects it
    del f

    pl.b.rocalRelease = _gc_then_release
    pipe.rocal_release()  # must return without self-deadlocking
    assert reentered, "custom finalizer did not re-enter during teardown"
    assert pipe._release_state.released, "release did not complete"
    """,
)

run_scenario(
    "operations after release raise instead of segfaulting on a null context",
    """\
    # After release the handle is None; pybind11 casts None to a null RocalContext (void*), so an
    # operational native call would dereference null and crash. Each op must raise instead.
    pipe = make_pipeline()
    pipe.rocal_release()
    raised = 0
    for op in (pipe.rocal_run, pipe.is_empty, pipe.get_remaining_images,
               pipe.get_output_tensors, pipe.rocal_reset_loaders):
        try:
            op()
        except RuntimeError:
            raised += 1
    assert raised == 5, f"expected all 5 post-release ops to raise, got {raised}"
    """,
)

if failures:
    print(f'\n{len(failures)} check(s) failed.')
    sys.exit(1)
print('\nAll pipeline release checks passed.')
