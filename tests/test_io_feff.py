import numpy as np
import pytest

from wtexafs.io.feff import is_feff_dat, load_feff_path

FEFF6 = """ Cu metal fcc a=3.6032                                  Feff 6L.02  potph 4.12
 Abs   Z=29 Rmt= 1.270 Rnm= 1.416 K  shell
 Pot 1 Z=29 Rmt= 1.270 Rnm= 1.416
 Gam_ch=1.729E+00 H-L exch
 Mu=-5.535E+00 kf=1.892E+00 Vint=-1.588E+01 Rs_int= 2.105
 Path    1      icalc       2
 -----------------------------------------------------------------------
   2  12.000   2.5478   3.8023  -5.53450 nleg, deg, reff, rnrmav(bohr), edge
        x         y         z   pot at#
    0.0000    0.0000    0.0000  0  29 Cu       absorbing atom
    0.0000    1.8016    1.8016  1  29 Cu
    k   real[2*phc]   mag[feff]  phase[feff] red factor   lambda     real[p]@#
"""


def _write(path, n=40):
    k = np.linspace(0.0, 20.0, n)
    rows = "\n".join(
        f"{a:7.3f} {2.0 - 0.1 * a:11.4E} {0.5 + 0.01 * a:11.4E} {-0.2 * a:11.4E} "
        f"{0.9:11.4E} {5 + a:11.4E} {a + 0.01:11.4E}" for a in k)
    path.write_text(FEFF6 + rows + "\n")
    return k


def test_feff_path_parsing(tmp_path):
    f = tmp_path / "feff0001.dat"
    k = _write(f)
    assert is_feff_dat(f)
    p = load_feff_path(f)
    np.testing.assert_allclose(p.k, k, atol=5e-4)
    assert p.r_eff == pytest.approx(2.5478) and p.degeneracy == 12.0
    assert p.metadata["nleg"] == 2 and p.feff_version == "6L.02"
    assert p.absorber == "Cu" and p.scatterer == "Cu"
    assert p.real_2phc[0] == pytest.approx(2.0) and p.lam[-1] == pytest.approx(25.0)
    np.testing.assert_allclose(p.effective_amplitude, p.mag_feff * 0.9)
    assert len(p.source_hash) == 64


def test_generic_dat_is_not_feff(tmp_path):
    f = tmp_path / "data.dat"
    f.write_text("# k chi\n1 2\n3 4\n")
    assert not is_feff_dat(f)
    with pytest.raises(ValueError, match="not a feffNNNN"):
        load_feff_path(f)


def test_feff_nonmonotonic_rejected(tmp_path):
    f = tmp_path / "feff0002.dat"
    f.write_text(FEFF6 + "0.0 1 1 1 1 1 1\n1.0 1 1 1 1 1 1\n0.5 1 1 1 1 1 1\n")
    with pytest.raises(ValueError, match="strictly increasing"):
        load_feff_path(f)


def test_feff8_atom_table_uppercase_nleg_and_lowercase_d(tmp_path):
    feff8 = """ Fe2O3 Feff 8.40
  2  6.000  1.9450  3.1000  -5.0 NLEG, deg, reff, rnrmav, edge
     x        y        z   ipot  label   rleg   beta   eta
  0.0000   0.0000   0.0000  0    Fe     0.000  0.000  0.000
  1.9450   0.0000   0.0000  1    O      1.945  0.000  0.000
  k  real[2*phc]  mag[feff]  phase[feff]  red factor  lambda  real[p]
  0.000  1.0d+00  5.0d-01  0.0d+00  9.0d-01  5.0d+00  1.0d-02
  1.000  9.0d-01  6.0d-01 -1.0d-01  9.0d-01  6.0d+00  1.0d+00
"""
    f = tmp_path / "feff0008.dat"
    f.write_text(feff8)
    p = load_feff_path(f)
    assert p.absorber == "Fe" and p.scatterer == "O"
    assert p.r_eff == pytest.approx(1.945) and p.degeneracy == 6.0
    assert p.mag_feff[0] == pytest.approx(0.5)
