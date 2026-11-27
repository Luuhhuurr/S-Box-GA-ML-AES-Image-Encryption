"""Verifikasi AES-128 dengan S-Box yang dapat diganti.

Acuan:
  * FIPS-197 Appendix B: AES-128 dengan kunci 000102...0f pada blok
    00112233445566778899aabbccddeeff menghasilkan
    69c4e0d86a7b0430d8cdb78070b4c55a
  * NPCR per-piksel (paper Eq. 7) dan per-byte harus dihitung terpisah.
"""

from __future__ import annotations

import numpy as np
import pytest

from sbox_project.aes import AES, MODES, pad_data, unpad_data
from sbox_project.imaging import (
    NPCR_IDEAL,
    UACI_IDEAL,
    critical_values,
    entropy,
    histogram_uniformity,
    npcr_uaci_byte,
    npcr_uaci_pixel,
)
from sbox_project.reference import AES_SBOX, GA_SBOX

KEY = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
PLAIN = bytes.fromhex("00112233445566778899aabbccddeeff")
CIPHER = "69c4e0d86a7b0430d8cdb78070b4c55a"


def test_fips197_single_block_vector():
    """Vektor uji FIPS-197 Appendix B harus cocok persis."""
    aes = AES(AES_SBOX)
    rk = aes._round_key_words(KEY)
    words = tuple(int(x) for x in np.frombuffer(PLAIN, dtype=">u4"))
    out = np.array(aes._enc_block_words(*words, rk), dtype=">u4").tobytes()
    assert out.hex() == CIPHER


def test_aes_rejects_non_permutation_sbox():
    bad = np.arange(256, dtype=np.uint8)
    bad[0] = bad[1]
    with pytest.raises(ValueError):
        AES(bad)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("sbox_name", ["aes", "ga"])
def test_roundtrip_all_modes(sbox_name, mode):
    """Enkripsi lalu dekripsi harus mengembalikan data asli persis."""
    sbox = AES_SBOX if sbox_name == "aes" else GA_SBOX
    aes = AES(sbox)
    data = np.random.RandomState(7).randint(0, 256, 5000, dtype=np.uint8).tobytes()
    ct = aes.encrypt(data, KEY, bytes(16), mode)
    assert aes.decrypt(ct, KEY, bytes(16), mode) == data


def test_padding_is_pkcs7():
    for n in (0, 1, 15, 16, 17, 100):
        data = bytes(range(n % 256)) if n else b""
        padded = pad_data(data)
        assert len(padded) % 16 == 0
        assert len(padded) > len(data)
        assert unpad_data(padded) == data


def test_unpad_rejects_corrupt_padding():
    with pytest.raises(ValueError):
        unpad_data(b"\x00" * 15 + b"\x05")


def test_cbc_dual_diffuses_more_than_standard_cbc():
    """Mode dua arah harus mengubah hampir seluruh ciphertext.

    Inilah alasan angka NPCR tinggi pada makalah hanya sah bila mode
    non-standar ini dinyatakan terbuka.
    """
    aes = AES(GA_SBOX)
    data = np.random.RandomState(1).randint(0, 256, 65536, dtype=np.uint8).tobytes()
    modified = bytearray(data)
    modified[12345] ^= 1
    modified = bytes(modified)

    unchanged = {}
    for mode in ("ecb", "cbc_std", "cbc_dual"):
        c1 = aes.encrypt(data, KEY, bytes(16), mode)
        c2 = aes.encrypt(modified, KEY, bytes(16), mode)
        unchanged[mode] = float(
            np.mean(
                np.frombuffer(c1, np.uint8) == np.frombuffer(c2, np.uint8)
            ) * 100
        )

    assert unchanged["ecb"] > 95.0
    assert unchanged["cbc_std"] < unchanged["ecb"]
    assert unchanged["cbc_dual"] < unchanged["cbc_std"]
    assert unchanged["cbc_dual"] < 5.0


def test_entropy_of_ciphertext_is_near_eight():
    aes = AES(GA_SBOX)
    data = np.random.RandomState(2).randint(0, 256, 65536, dtype=np.uint8).tobytes()
    ct = aes.encrypt(data, KEY, bytes(16), "cbc_dual")
    assert entropy(ct) > 7.99


def test_npcr_pixel_and_byte_conventions_differ():
    """Dua konvensi NPCR harus dihitung terpisah dan tidak boleh tertukar."""
    rng = np.random.RandomState(3)
    original = rng.randint(0, 256, 64 * 64 * 3, dtype=np.uint8).tobytes()
    modified = bytearray(original)
    modified[100] ^= 1
    modified = bytes(modified)

    npcr_px, _ = npcr_uaci_pixel(original, modified, 64, 64, 3)
    npcr_b, _ = npcr_uaci_byte(original, modified)

    # satu piksel berubah pada citra 64x64 RGB -> 1 dari 4096 piksel
    assert npcr_px == pytest.approx(100 / 4096, abs=1e-6)
    # satu byte berubah pada 12288 byte
    assert npcr_b == pytest.approx(100 / 12288, abs=1e-6)
    assert npcr_px != pytest.approx(npcr_b, abs=1e-3)


def test_uaci_ideal_constants():
    assert NPCR_IDEAL == pytest.approx(99.609375)
    assert UACI_IDEAL == pytest.approx((255 + 2) / (3 * 255 + 3) * 100, abs=1e-12)


def test_wu_critical_values_ordering():
    """Batas kritis Wu et al. harus mengapit nilai ideal.

    Jendela UACI menyempit seiring bertambahnya jumlah piksel, karena
    penyimpangan rata-rata makin kecil pada sampel besar.
    """
    npcr_min, uaci_lo, uaci_hi = critical_values(262144, alpha=0.05)
    assert uaci_lo < UACI_IDEAL < uaci_hi
    assert npcr_min < NPCR_IDEAL

    _, lo_small, hi_small = critical_values(1024)
    _, lo_large, hi_large = critical_values(1048576)
    assert (hi_small - lo_small) > (hi_large - lo_large)


def test_histogram_uniformity_detects_uniform_data():
    rng = np.random.RandomState(5)
    uniform = rng.randint(0, 256, 128 * 128, dtype=np.uint8).tobytes()
    result = histogram_uniformity(uniform, 128, 128, 1)
    assert result["all_uniform"] is True

    skewed = np.zeros(128 * 128, dtype=np.uint8).tobytes()
    assert histogram_uniformity(skewed, 128, 128, 1)["all_uniform"] is False
