"""S-Box acuan untuk pengujian dan tabel perbandingan."""

from .reference_sboxes import AES_SBOX, SBOX44, aes_inverse_sbox
from .ga_sbox import GA_SBOX, GA_SBOX_HEX

__all__ = ["AES_SBOX", "SBOX44", "aes_inverse_sbox", "GA_SBOX", "GA_SBOX_HEX"]
