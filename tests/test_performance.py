from time import perf_counter
import tracemalloc
import numpy as np
from wtexafs.cwt import compute_cwt
from wtexafs.models import WTParams
from wtexafs.synthetic import make_two_shell_exafs


def test_300_by_100_cwt():
    spec, p = make_two_shell_exafs(), WTParams(n_r=100)
    compute_cwt(spec, p)
    samples = []
    for _ in range(15):
        start = perf_counter()
        result = compute_cwt(spec, p)
        samples.append(1000 * (perf_counter() - start))
    tracemalloc.start()
    try:
        compute_cwt(spec, p)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    p50, p95 = np.percentile(samples, [50, 95])
    print(f"300×100 CWT p50={p50:.2f} ms p95={p95:.2f} ms peak={peak / 2**20:.2f} MiB")
    assert result.w_complex.shape == (100, 300)
    assert peak < 80 * 2**20
