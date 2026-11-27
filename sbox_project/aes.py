"""AES-128 dengan S-Box yang dapat diganti.

Di-refactor dari sel 30 dan sel 31 notebook teammate. Perbedaan penting dari
notebook: mode enkripsi dijadikan parameter sehingga hasil standar (CBC)
dapat dibandingkan dengan mode "CBC dua arah" ciptaan teammate.

Mode yang tersedia:
  "cbc_dual" : CBC maju lalu CBC mundur. Diffusi menyeluruh (perubahan 1 byte
                pada plaintext mengubah SELURUH ciphertext) sehingga NPCR dan
                UACI melonjak. Ini NON-standar dan harus disclosed secara eksplisit.
  "cbc_std"  : CBC standar IEEE 11938-1 (mode yang lazim dipakai).
  "ecb"      : Electronic Codebook, tanpa chaining. Hanya untuk pembanding.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "AES",
    "MODES",
    "pad_data",
    "unpad_data",
]

MODES = ("cbc_dual", "cbc_std", "ecb")

_ISR_IDX = np.array([0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3])


def _xtime(a: int) -> int:
    a = int(a)
    return ((a << 1) ^ (0x11B if a & 0x80 else 0)) & 0xFF


def gf_mul(a: int, b: int) -> int:
    """Perkalian di GF(2^8) dengan polinomial AES x^8+x^4+x^3+x+1."""
    result = 0
    a, b = int(a), int(b)
    while b:
        if b & 1:
            result ^= a
        a = _xtime(a)
        b >>= 1
    return result


def pad_data(data: bytes) -> bytes:
    """Padding PKCS#7."""
    p = 16 - (len(data) % 16)
    return data + bytes([p]) * p


def unpad_data(padded: bytes) -> bytes:
    """Buang padding PKCS#7;VALIDASI."""
    pad = padded[-1]
    if pad < 1 or pad > 16 or padded[-pad:] != bytes([pad]) * pad:
        raise ValueError("Padding tidak valid; periksa kunci atau ciphertext.")
    return padded[:-pad]


class AES:
    """AES-128 dengan S-Box dan mode chaining yang dapat dipilih.

    Inverting S-Box dihitung otomatis dari S-Box utama, jadi kelas ini hanya
    memerlukan satu tabel 256 elemen.
    """

    def __init__(self, sbox: np.ndarray):
        s = np.asarray(sbox, dtype=np.uint8)
        if len(s) != 256 or not np.array_equal(np.sort(s), np.arange(256)):
            raise ValueError("S-Box harus berupa permutasi lengkap 0..255.")
        self.sbox = s
        self.inv_sbox = np.empty(256, dtype=np.uint8)
        self.inv_sbox[s] = np.arange(256, dtype=np.uint8)
        self._tables = self._build_tables()

    # ---------- kunci dan blok dasar ----------

    def _build_tables(self):
        S = [int(v) for v in self.sbox]
        mul2 = [gf_mul(i, 2) for i in range(256)]
        mul3 = [gf_mul(i, 3) for i in range(256)]
        T0, T1, T2, T3 = [], [], [], []
        for x in range(256):
            v = S[x]
            v2, v3 = mul2[v], mul3[v]
            T0.append((v2 << 24) | (v << 16) | (v << 8) | v3)
            T1.append((v3 << 24) | (v2 << 16) | (v << 8) | v)
            T2.append((v << 24) | (v3 << 16) | (v2 << 8) | v)
            T3.append((v << 24) | (v << 16) | (v3 << 8) | v2)
        return T0, T1, T2, T3

    def expand_key(self, key: bytes) -> list[list[int]]:
        """Ekspansi kunci AES-128 menjadi 11 round key."""
        if len(key) != 16:
            raise ValueError("Kunci harus 16 byte (AES-128).")
        words = [list(key[i: i + 4]) for i in range(0, 16, 4)]
        rcon = [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]
        for i in range(4, 44):
            temp = words[i - 1].copy()
            if i % 4 == 0:
                temp = [int(self.sbox[b]) for b in (temp[1:] + temp[:1])]
                temp[0] ^= rcon[i // 4]
            words.append([words[i - 4][j] ^ temp[j] for j in range(4)])
        return [sum(words[4 * r: 4 * r + 4], []) for r in range(11)]

    def _round_key_words(self, key: bytes):
        rks = self.expand_key(key)
        return [
            [
                (rk[4 * c] << 24) | (rk[4 * c + 1] << 16) | (rk[4 * c + 2] << 8) | rk[4 * c + 3]
                for c in range(4)
            ]
            for rk in rks
        ]

    def _enc_block_words(self, w0, w1, w2, w3, rk):
        T0, T1, T2, T3 = self._tables
        S = self.sbox
        k = rk[0]
        w0 ^= k[0]; w1 ^= k[1]; w2 ^= k[2]; w3 ^= k[3]
        for r in range(1, 10):
            k = rk[r]
            n0 = T0[w0 >> 24] ^ T1[(w1 >> 16) & 255] ^ T2[(w2 >> 8) & 255] ^ T3[w3 & 255] ^ k[0]
            n1 = T0[w1 >> 24] ^ T1[(w2 >> 16) & 255] ^ T2[(w3 >> 8) & 255] ^ T3[w0 & 255] ^ k[1]
            n2 = T0[w2 >> 24] ^ T1[(w3 >> 16) & 255] ^ T2[(w0 >> 8) & 255] ^ T3[w1 & 255] ^ k[2]
            n3 = T0[w3 >> 24] ^ T1[(w0 >> 16) & 255] ^ T2[(w1 >> 8) & 255] ^ T3[w2 & 255] ^ k[3]
            w0, w1, w2, w3 = n0, n1, n2, n3
        k = rk[10]
        o0 = ((int(S[w0 >> 24]) << 24) | (int(S[(w1 >> 16) & 255]) << 16)
              | (int(S[(w2 >> 8) & 255]) << 8) | int(S[w3 & 255])) ^ k[0]
        o1 = ((int(S[w1 >> 24]) << 24) | (int(S[(w2 >> 16) & 255]) << 16)
              | (int(S[(w3 >> 8) & 255]) << 8) | int(S[w0 & 255])) ^ k[1]
        o2 = ((int(S[w2 >> 24]) << 24) | (int(S[(w3 >> 16) & 255]) << 16)
              | (int(S[(w0 >> 8) & 255]) << 8) | int(S[w1 & 255])) ^ k[2]
        o3 = ((int(S[w3 >> 24]) << 24) | (int(S[(w0 >> 16) & 255]) << 16)
              | (int(S[(w1 >> 8) & 255]) << 8) | int(S[w2 & 255])) ^ k[3]
        return o0, o1, o2, o3

    def _decrypt_blocks_np(self, blocks: np.ndarray, rks):
        """Dekripsi banyak blok sekaligus dengan NumPy."""
        mul = {m: np.array([gf_mul(i, m) for i in range(256)], dtype=np.uint8)
               for m in (9, 11, 13, 14)}
        rk = [np.array(r, dtype=np.uint8) for r in rks]
        s = blocks ^ rk[10]
        s = s[:, _ISR_IDX]
        s = self.inv_sbox[s]
        for r in range(9, 0, -1):
            s = s ^ rk[r]
            out = np.empty_like(s)
            for c in range(4):
                a0, a1, a2, a3 = (s[:, 4 * c + i] for i in range(4))
                out[:, 4 * c + 0] = mul[14][a0] ^ mul[11][a1] ^ mul[13][a2] ^ mul[9][a3]
                out[:, 4 * c + 1] = mul[9][a0] ^ mul[14][a1] ^ mul[11][a2] ^ mul[13][a3]
                out[:, 4 * c + 2] = mul[13][a0] ^ mul[9][a1] ^ mul[14][a2] ^ mul[11][a3]
                out[:, 4 * c + 3] = mul[11][a0] ^ mul[13][a1] ^ mul[9][a2] ^ mul[14][a3]
            s = out[:, _ISR_IDX]
            s = self.inv_sbox[s]
        return s ^ rk[0]

    # ---------- mode chaining ----------

    def _chain_encrypt(self, blocks_u32, rk, iv_words):
        """CBC berantai pada urutan list blok."""
        p0, p1, p2, p3 = iv_words
        out = []
        for b0, b1, b2, b3 in blocks_u32:
            p0, p1, p2, p3 = self._enc_block_words(
                b0 ^ p0, b1 ^ p1, b2 ^ p2, b3 ^ p3, rk
            )
            out.append((p0, p1, p2, p3))
        return out

    def encrypt(self, data: bytes, key: bytes, iv: bytes | None = None,
                mode: str = "cbc_dual") -> bytes:
        """Enkripsi data dengan mode yang dipilih."""
        if mode not in MODES:
            raise ValueError(f"Mode harus salah satu dari {MODES}.")
        if iv is None:
            iv = bytes(16)
        if len(iv) != 16:
            raise ValueError("IV harus 16 byte.")

        rk = self._round_key_words(key)
        padded = pad_data(data)
        w = np.frombuffer(padded, dtype=">u4").astype(np.int64).reshape(-1, 4)
        blocks = [tuple(int(x) for x in row) for row in w]

        if mode == "ecb":
            out = [
                self._enc_block_words(*b, rk) for b in blocks
            ]
            return np.array(out, dtype=">u4").tobytes()

        iv_words = tuple(int(x) for x in np.frombuffer(iv, dtype=">u4"))

        if mode == "cbc_std":
            c = self._chain_encrypt(blocks, rk, iv_words)
            return np.array(c, dtype=">u4").tobytes()

        # cbc_dual: CBC maju lalu CBC mundur.
        iv2 = self._enc_block_words(*iv_words, rk)
        c = self._chain_encrypt(blocks, rk, iv_words)
        d = self._chain_encrypt(c[::-1], rk, iv2)[::-1]
        return np.array(d, dtype=">u4").tobytes()

    def decrypt(self, ciphertext: bytes, key: bytes, iv: bytes | None = None,
                mode: str = "cbc_dual") -> bytes:
        """Dekripsi data dengan mode yang dipilih."""
        if mode not in MODES:
            raise ValueError(f"Mode harus salah satu dari {MODES}.")
        if iv is None:
            iv = bytes(16)
        if len(iv) != 16 or len(ciphertext) % 16:
            raise ValueError("IV harus 16 byte dan ciphertext kelipatan 16 byte.")

        rk = self._round_key_words(key)
        rk_bytes = self.expand_key(key)
        iv_words = tuple(int(x) for x in np.frombuffer(iv, dtype=">u4"))
        D = np.frombuffer(ciphertext, dtype=np.uint8).reshape(-1, 16)

        if mode == "ecb":
            dec = self._decrypt_blocks_np(D, rk_bytes)
            return unpad_data(dec.tobytes())

        if mode == "cbc_std":
            dec = self._decrypt_blocks_np(D, rk_bytes)
            prev = np.vstack([np.frombuffer(iv, dtype=np.uint8)[None, :], D[:-1]])
            return unpad_data((dec ^ prev).tobytes())

        # cbc_dual: balik pass 2 lalu pass 1
        iv2_bytes = np.array(
            self._enc_block_words(*iv_words, rk), dtype=">u4"
        ).tobytes()
        dec = self._decrypt_blocks_np(D, rk_bytes)
        prev = np.vstack([D[1:], np.frombuffer(iv2_bytes, dtype=np.uint8)[None, :]])
        C = dec ^ prev
        dec = self._decrypt_blocks_np(C, rk_bytes)
        prev = np.vstack([np.frombuffer(iv, dtype=np.uint8)[None, :], C[:-1]])
        return unpad_data((dec ^ prev).tobytes())
