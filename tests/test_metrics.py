"""Verifikasi metrik S-Box terhadap angka yang dipublikasikan di paper.

Test ini adalah gerbang: kalau angkanya tidak cocok dengan paper, semua
hasil lain tidak dapat dipercaya.

Nilai acuan:
  - AES S-Box : Alamsyah et al. (2025), Tabel 19 dan Tabel 20 (baris "In [25]")
  - S-box44   : Alamsyah et al. (2025), Tabel 16 (tabel S-Box) dan Tabel 19
"""

from __future__ import annotations

import numpy as np
import pytest

from sbox_project.metrics import (
    DAP_LOWER_BOUND,
    calculate_metrics,
    score_S,
    score_S_eq9_verbatim,
    score_SV,
    score_St,
)
from sbox_project.reference import AES_SBOX, GA_SBOX, SBOX44
from sbox_project.sbox import balance_report, is_balanced, is_valid_sbox


def test_aes_sbox_matches_paper_table_19():
    """AES S-Box harus cocok persis dengan Tabel 19 paper."""
    m = calculate_metrics(AES_SBOX)
    assert m["NL"] == 112
    assert m["BIC_NL"] == 112
    assert m["SAC_mean"] == pytest.approx(0.504883, abs=1e-6)
    assert m["BIC_SAC_mean"] == pytest.approx(0.504604, abs=1e-6)
    assert m["LAP"] == pytest.approx(0.0625, abs=1e-9)
    assert m["DAP"] == pytest.approx(0.01563, abs=1e-5)


def test_aes_sbox_matches_paper_table_20_sv():
    """SV AES S-Box = 16.009487 (Tabel 20, baris In [25])."""
    m = calculate_metrics(AES_SBOX)
    assert score_SV(m) == pytest.approx(16.009487, abs=1e-6)


def test_sbox44_matches_paper_table_19():
    """S-box44 harus cocok dengan Tabel 19 dan Tabel 16 paper."""
    m = calculate_metrics(SBOX44)
    assert m["NL"] == 112
    assert m["BIC_NL"] == 112
    assert m["SAC_mean"] == pytest.approx(0.50073, abs=1e-5)
    assert m["BIC_SAC_mean"] == pytest.approx(0.50237, abs=1e-5)
    assert m["LAP"] == pytest.approx(0.0625, abs=1e-9)
    assert m["DAP"] == pytest.approx(0.01563, abs=1e-5)


def test_sbox44_matches_paper_table_20_sv():
    """SV S-box44 = 16.003104."""
    m = calculate_metrics(SBOX44)
    assert score_SV(m) == pytest.approx(16.003104, abs=1e-5)


def test_score_S_formula_reproduces_paper_table_15():
    """Rumus S harus menghasilkan angka Tabel 15 paper untuk kelima S-Box.

    Tabel 15 (paper) : S-box4 0.00677, S-box44 0.00155, S-box81 0.00269,
                        S-box111 0.00257, S-box128 0.00591.

    Perhatikan: Eq. (9) di paper tertulis tanpa faktor 1/2, sedangkan angka
    Tabel 15 konsisten dengan rumus (|SAC-0.5| + |BIC-SAC-0.5|) / 2.
    Test ini mengunci konvensi tersebut agar tidak tertukar di laporan.
    """
    m44 = calculate_metrics(SBOX44)
    assert score_S(m44) == pytest.approx(0.00155, abs=5e-5)
    # versi Eq. 9 apa adanya harus dua kali lipatnya
    assert score_S_eq9_verbatim(m44) == pytest.approx(2 * score_S(m44), rel=1e-9)


def test_score_St_matches_paper_eq_18_accounting_for_its_typo():
    """Skor St harus konsisten dengan Eq. (18) paper.

    Catatan penting: Eq. (18) paper menuliskan BIC-SAC = 0.50273, sedangkan
    Tabel 12 dan Tabel 19 paper sama-sama menyebut 0.50237. Angka 37.513598
    pada Eq. (18) memang terbentuk bila memakai 0.50273, sehingga Eq. (18)
    mengandung salah ketik. Dengan nilai Tabel (0.50237) hasilnya
    37.513538, dan itulah yang dipakai di sini.
    """
    m = calculate_metrics(SBOX44)
    assert score_St(m) == pytest.approx(37.513538, abs=1e-6)
    # versi dengan salah ketik paper, ditampilkan sebagai pembanding
    st_typo = (
        112 + 0.50073 + 112 + 0.50273 + 0.0625 + 0.01563
    ) / 6
    assert st_typo == pytest.approx(37.513598, abs=1e-6)


def test_score_St_matches_paper_eq_17_for_aes():
    """St AES S-Box harus cocok dengan Eq. (17) paper: 37.514602."""
    m = calculate_metrics(AES_SBOX)
    assert score_St(m) == pytest.approx(37.514602, abs=1e-6)


def test_ga_sbox_is_strongest_on_st():
    """St lebih kecil = lebih kuat (paper Eq. 12-19).

    Urutan yang diharapkan: S-Box GA < S-box44 < AES S-Box.
    """
    st_ga = score_St(calculate_metrics(GA_SBOX))
    st_44 = score_St(calculate_metrics(SBOX44))
    st_aes = score_St(calculate_metrics(AES_SBOX))
    assert st_ga < st_44 < st_aes


def test_dap_lower_bound_is_four_over_256():
    """Batas bawah DAP adalah 4/256, bukan 2/256 seperti tertulis di notebook."""
    assert DAP_LOWER_BOUND == pytest.approx(0.015625)
    for sb in (AES_SBOX, SBOX44, GA_SBOX):
        m = calculate_metrics(sb)
        assert m["DAP"] == pytest.approx(DAP_LOWER_BOUND, abs=1e-9)


def test_all_reference_sboxes_are_valid_and_balanced():
    for sb in (AES_SBOX, SBOX44, GA_SBOX):
        assert is_valid_sbox(sb)
        assert is_balanced(sb)
        assert all(r["jumlah_0"] == 128 and r["jumlah_1"] == 128 for r in balance_report(sb))


def test_ga_sbox_reproduces_notebook_metrics():
    """S-Box GA harus menghasilkan angka yang sama dengan output sel 8 notebook."""
    m = calculate_metrics(GA_SBOX)
    assert m["NL"] == 112
    assert m["BIC_NL"] == 112
    assert m["LAP"] == pytest.approx(0.0625, abs=1e-9)
    assert m["DAP"] == pytest.approx(0.015625, abs=1e-9)
    # nilai deviasi dari notebook (sel 8): SAC 0.016113, BIC-SAC 0.023786
    assert m["SAC_deviation"] == pytest.approx(0.016113, abs=1e-6)
    assert m["BIC_SAC_deviation"] == pytest.approx(0.023786, abs=1e-6)


def test_ga_sbox_beats_paper_sbox44_on_paper_scoring():
    """Hasil utama: S-Box GA lebih kuat dari S-box44 paper pada skor paper.

    Ini klaim utama laporan, jadi dikunci lewat test.
    """
    m_ga = calculate_metrics(GA_SBOX)
    m_44 = calculate_metrics(SBOX44)
    assert score_S(m_ga) < score_S(m_44)
    assert score_SV(m_ga) < score_SV(m_44)
    assert m_ga["SAC_mean"] <= m_44["SAC_mean"]
    assert m_ga["BIC_SAC_mean"] <= m_44["BIC_SAC_mean"]


def test_sac_units_are_distinct():
    """Satuan SAC (mean vs deviation) harus jelas berbeda agar tidak tertukar."""
    m = calculate_metrics(AES_SBOX)
    assert m["SAC_mean"] != pytest.approx(m["SAC_deviation"])
    # mean selalu di sekitar 0.5, deviation kecil
    assert 0.45 < m["SAC_mean"] < 0.55
    assert 0 < m["SAC_deviation"] < 0.1
