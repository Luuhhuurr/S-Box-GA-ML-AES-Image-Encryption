"""Diagnosa perilaku chaining AES: berapa banyak byte ciphertext berubah
saat satu byte plaintext dibalik, untuk tiap mode."""

import sys

sys.path.insert(0, r"b:/Data/Project Kriptografi")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from sbox_project.aes import AES
from sbox_project.reference import GA_SBOX

KEY = b"GA-SBox-Demo-123"
IV = bytes.fromhex("00112233445566778899aabbccddeeff")

aes = AES(GA_SBOX)
data = np.random.RandomState(1).randint(0, 256, 4096, dtype=np.uint8).tobytes()  # 256 blok

for mode in ("ecb", "cbc_std", "cbc_dual"):
    c1 = aes.encrypt(data, KEY, IV, mode)
    modified = bytearray(data)
    modified[100] ^= 1  # byte ke-100 -> blok ke-6
    c2 = aes.encrypt(bytes(modified), KEY, IV, mode)

    a = np.frombuffer(c1, np.uint8)
    b = np.frombuffer(c2, np.uint8)
    beda = np.where(a != b)[0]
    print(f"{mode:9s} blok=256  byte berubah={len(beda):5d}  posisi={beda[:12]}")

    # Cek apakah chaining bekerja: ubah blok 0, lihat blok 1
    m2 = bytearray(data)
    m2[0] ^= 1
    c3 = aes.encrypt(bytes(m2), KEY, IV, mode)
    d = np.where(np.frombuffer(c1, np.uint8) != np.frombuffer(c3, np.uint8))[0]
    print(f"{'':9s} ubah blok 0 -> byte berubah={len(d):5d}  posisi={d[:12]}")
    print()
