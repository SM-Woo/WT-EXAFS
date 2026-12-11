from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from wtexafs.compat_hama import hama_compat_wl


REFERENCE = Path(__file__).resolve().parents[1] / "Reference tool" / "HAMA_WT-EXAFS"


@pytest.fixture(scope="module")
def hama_result():
    k, y = np.loadtxt(REFERENCE / "testSpectrum.TXT").T
    return k, y, hama_compat_wl(k, k**2 * y, 0, 6, 61, 5, 1)


def test_high_precision_reference(hama_result):
    """Values frozen from the independently reverse-engineered Python oracle."""
    k, y, (b, r, w) = hama_result
    assert w.shape == (61, 730)
    np.testing.assert_allclose(
        w[[0, 10, 20, 30, 40, 50, 60], [2, 18, 130, 205, 315, 410, 490]],
        [
            1.4527155434966364e-05,
            7.287365792704653e-06,
            6.531176804405553e-06,
            0.00970988148479198,
            0.06109358987501896,
            0.02078866417984814,
            0.005530613320897104,
        ],
        rtol=2e-13,
    )
    np.testing.assert_allclose(
        b[[0, -1]], [k[0] - np.ptp(k), k[-1] + np.ptp(k)], atol=1e-12
    )
    assert r[0] == 0 and r[-1] == 6


@pytest.mark.skipif(
    sys.platform != "win32", reason="Native HAMA regression runs on Windows"
)
def test_wl_executable_full_matrix(hama_result, tmp_path):
    k, y, (_, _, w) = hama_result
    np.savetxt(tmp_path / "function.txt", np.column_stack((k, k * k * y)))
    (tmp_path / "inpParam.txt").write_text(
        "OutputFile\ntestSpectrum.TXT\n2\n0\n6\n61\n1\n5\n1\n", encoding="ascii"
    )
    subprocess.run(
        [str(REFERENCE / "WL.exe")],
        cwd=tmp_path,
        timeout=60,
        check=True,
        capture_output=True,
    )
    reference = np.loadtxt(tmp_path / "OutputFile")
    error = abs(w.ravel() - reference).max()
    print(f"HAMA WL.exe max error {error:.12g}")
    assert error <= 5.5e-7
