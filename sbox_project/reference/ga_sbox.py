"""S-Box hasil Genetic Algorithm milik teammate (dari notebook V2).

Nilai ini dipakai sebagai hasil utama bila tahap machine learning tidak
menghasilkan S-Box yang lebih baik. Disalin verbatim dari output sel 8
notebook `Kriptografi_S_Box_Enkripsi_dan_dekripsi_gambar_V2.ipynb`.
"""

from __future__ import annotations

import numpy as np

__all__ = ["GA_SBOX_HEX", "GA_SBOX"]

#: Tabel S-Box 16x16 dalam bentuk heksadesimal, baris per baris.
GA_SBOX_HEX = """
0E 82 50 EE 28 DA 1A 68 63 61 29 E1 09 C2 AE B6
AC D8 5D E2 26 3A 69 30 3C A9 D4 40 1C DC 3D 57
38 71 A8 F6 95 24 0A 97 BA 5F 37 17 42 72 00 1F
8F 9E BB 10 F9 EF A6 5E AA D5 F3 12 14 F2 4E 0B
1B 2C B9 4C 49 CD 67 B2 E6 F4 2E BF CF 31 ED 3E
34 98 90 25 DB 80 BE 43 78 01 44 06 D0 39 05 E8
F8 4F 35 33 BC F0 6A 7F DE 59 E7 6E B5 62 6C 23
1D E9 58 8E C9 74 FF 22 FD 9B E0 DD 8D 47 53 8C
9C 70 F7 DF B3 13 93 E3 A1 21 56 B4 A3 3F 89 D3
6B 88 7E 5C F1 B7 C4 91 79 4A 99 B0 9F A0 08 FB
C7 A7 7C 0D C3 4B CA FC 51 32 E4 76 18 3B 19 B1
86 9D C6 AD 6D 92 04 20 B8 BD C8 FA A4 2A CE 96
60 45 D9 54 FE 75 A2 16 4D CB 64 65 D1 2B 6F D7
02 9A 87 8A 41 0F AB C5 81 C0 52 2F 84 7B EA D6
66 07 5B 55 E5 F5 EB 83 5A 94 C1 0C D2 11 CC 03
85 36 2D AF 73 27 8B 7A 46 EC 15 1E A5 77 7D 48
"""

#: Tabel S-Box sebagai array uint8.
GA_SBOX = np.array(
    [int(x, 16) for x in GA_SBOX_HEX.split()],
    dtype=np.uint8,
)
