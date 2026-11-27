"""Buat seluruh grafik untuk aplikasi Streamlit dan laporan PDF.

Semua grafik disimpan ke artifacts/figures/ sebagai PNG supaya aplikasi dan
PDF memakai berkas yang sama.

Jalankan:
    python scripts/make_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sbox_project import config  # noqa: E402
from sbox_project.imaging import truncate_ciphertext  # noqa: E402
from sbox_project.metrics import calculate_metrics  # noqa: E402
from sbox_project.reference import AES_SBOX, GA_SBOX, SBOX44  # noqa: E402

# Palet Consistent dengan gaya makalah: warna yang bisa dibedakan cetak hitam-putih
# melalui perbedaan kecerahan.
WARNA = {
    "AES S-Box": "#7f7f7f",
    "S-box44 (paper)": "#c0504d",
    "S-Box GA": "#1f4e79",
}


def sbox_heatmap(sbox, title: str, path: Path) -> None:
    """Peta panas nilai S-Box 16x16."""
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    table = np.asarray(sbox, dtype=np.int64).reshape(16, 16)
    im = ax.imshow(table, cmap="viridis", aspect="equal")
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Masukan x")
    ax.set_ylabel("Keluaran S(x)")
    ax.set_xticks(range(16))
    ax.set_yticks(range(16))
    ax.set_xticklabels([f"{i:X}" for i in range(16)], fontsize=7)
    ax.set_yticklabels([f"{i:X}" for i in range(16)], fontsize=7)
    for i in range(16):
        for j in range(16):
            value = table[i, j]
            ax.text(j, i, f"{value:02X}", ha="center", va="center", fontsize=5.5,
                    color="white" if value < 140 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sac_matrix_heatmap(sbox, title: str, path: Path) -> None:
    """Peta panas matriks SAC 8x8."""
    metrics = calculate_metrics(sbox)
    matrix = np.asarray(metrics["SAC_matrix"], dtype=float)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=0.35, vmax=0.65)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Bit keluaran")
    ax.set_ylabel("Bit masukan")
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    for i in range(8):
        for j in range(8):
            value = matrix[i, j]
            ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=7,
                    color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def comparison_bar(path: Path) -> None:
    """Perbandingan metrik tiga S-Box."""
    labels = ["AES S-Box", "S-box44 (paper)", "S-Box GA"]
    boxes = [AES_SBOX, SBOX44, GA_SBOX]
    metrics = [calculate_metrics(b) for b in boxes]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9))
    for ax, key, title in [
        (axes[0], "SAC_mean", "Nilai mean matriks SAC"),
        (axes[1], "BIC_SAC_mean", "Nilai mean BIC-SAC"),
    ]:
        values = [m[key] for m in metrics]
        bars = ax.bar(labels, values, color=[WARNA[l] for l in labels], width=0.6)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Nilai")
        ax.axhline(0.5, color="black", linestyle="--", linewidth=1, label="Ideal 0.5")
        ax.set_ylim(min(values) - 0.006, max(values) + 0.004)
        ax.legend(fontsize=8)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value,
                    f"{value:.6f}", ha="center", va="bottom", fontsize=8)
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def convergence_plot(path: Path) -> None:
    """Kurva konvergensi GA (SAC deviasi terhadap generasi)."""
    convergence_csv = config.CONVERGENCE_CSV
    if not convergence_csv.exists():
        return
    import pandas as pd

    data = pd.read_csv(convergence_csv)
    if "SAC deviasi" not in data.columns:
        return

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for name, group in data.groupby("Varian"):
        curves = []
        for _, seed_group in group.groupby("Seed"):
            seed_group = seed_group.sort_values("Evaluasi")
            curves.append(seed_group["SAC deviasi"].to_numpy())
        if not curves:
            continue
        length = min(len(c) for c in curves)
        stacked = np.vstack([c[:length] for c in curves])
        x = group.groupby("Seed").apply(
            lambda g: g.sort_values("Evaluasi")["Evaluasi"].to_numpy()[:length],
            include_groups=False,
        ).iloc[0]
        mean = stacked.mean(axis=0)
        ax.plot(x, mean, linewidth=1.8, label=f"{name} (rata-rata)")
        ax.fill_between(x, stacked.min(axis=0), stacked.max(axis=0), alpha=0.15)
    ax.set_xlabel("Jumlah evaluasi fitness")
    ax.set_ylabel("Deviasi SAC dari 0.5")
    ax.set_title("Kurva konvergensi perbandingan varian", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def histogram_figure(path: Path, image_name: str = "lena_color_512") -> None:
    """Histogram citra asli vs ciphertext."""
    from PIL import Image

    from sbox_project.aes import AES

    source = config.DATA_DIR / f"{image_name}.tif"
    if not source.exists():
        return

    with Image.open(source) as img:
        if len(img.getbands()) == 1:
            img = img.convert("L")
        else:
            img = img.convert("RGB")
        original = img.tobytes()

    sbox = np.load(config.SBOX_NPY) if config.SBOX_NPY.exists() else GA_SBOX
    aes = AES(sbox)
    ciphertext = truncate_ciphertext(
        aes.encrypt(original, b"GA-SBox-Demo-123",
                   bytes.fromhex("00112233445566778899aabbccddeeff"), "cbc_dual"),
        len(original),
    )

    with Image.open(source) as _img:
        width, height = _img.size
        channels = 1 if len(_img.getbands()) == 1 else 3
    orig = np.frombuffer(original, np.uint8).reshape(height, width, channels)
    ciph = np.frombuffer(ciphertext, np.uint8).reshape(height, width, channels)

    fig, axes = plt.subplots(2, channels, figsize=(4.6 * channels, 6.0), squeeze=False)
    for c in range(channels):
        ax = axes[0][c]
        ax.hist(orig[:, :, c].ravel(), bins=256, range=(0, 256), color="#1f4e79")
        ax.set_title(f"Asli - kanal {c}" if channels > 1 else "Citra asli", fontsize=10)
        ax.set_ylabel("Frekuensi")

        ax = axes[1][c]
        ax.hist(ciph[:, :, c].ravel(), bins=256, range=(0, 256), color="#c0504d")
        ax.set_title(f"Terenkripsi - kanal {c}" if channels > 1 else "Citra terenkripsi",
                     fontsize=10)
        ax.set_xlabel("Nilai intensitas")
        ax.set_ylabel("Frekuensi")
    fig.suptitle(f"Histogram sebelum dan sesudah enkripsi ({image_name})", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def image_grid_figure(path: Path, image_name: str = "lena_color_512") -> None:
    """Tampilan citra asli vs terenkripsi vs hasil dekripsi."""
    from PIL import Image

    from sbox_project.aes import AES

    source = config.DATA_DIR / f"{image_name}.tif"
    if not source.exists():
        return

    with Image.open(source) as img:
        if len(img.getbands()) == 1:
            img = img.convert("L")
        else:
            img = img.convert("RGB")
        original = img.tobytes()
        mode = img.mode
        width, height = img.size

    sbox = np.load(config.SBOX_NPY) if config.SBOX_NPY.exists() else GA_SBOX
    aes = AES(sbox)
    key = b"GA-SBox-Demo-123"
    iv = bytes.fromhex("00112233445566778899aabbccddeeff")
    ciphertext_full = aes.encrypt(original, key, iv, "cbc_dual")
    # Dekripsi memakai ciphertext lengkap (ber-padding); yang dipotong hanya
    # untuk ditampilkan sebagai citra.
    recovered = aes.decrypt(ciphertext_full, key, iv, "cbc_dual")
    ciphertext = truncate_ciphertext(ciphertext_full, len(original))

    def to_image(buf):
        return Image.frombytes(mode, (width, height), buf)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0))
    for ax, buf, title in [
        (axes[0], original, "Citra asli"),
        (axes[1], ciphertext, "Citra terenkripsi"),
        (axes[2], recovered, "Hasil dekripsi"),
    ]:
        ax.imshow(to_image(buf))
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle(f"Enkripsi dan dekripsi ({image_name})", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    config.ensure_dirs()
    figures = config.FIGURES_DIR

    sbox_heatmap(GA_SBOX, "S-Box hasil Genetic Algorithm", figures / "sbox_ga_heatmap.png")
    sbox_heatmap(AES_SBOX, "S-Box AES bawaan (FIPS-197)", figures / "sbox_aes_heatmap.png")
    sac_matrix_heatmap(GA_SBOX, "Matriks SAC - S-Box GA",
                        figures / "sac_matrix_ga.png")
    sac_matrix_heatmap(AES_SBOX, "Matriks SAC - S-Box AES",
                        figures / "sac_matrix_aes.png")
    comparison_bar(figures / "sbox_comparison_bar.png")
    convergence_plot(figures / "convergence.png")
    histogram_figure(figures / "histogram.png")
    image_grid_figure(figures / "image_grid.png")
    print(f"Grafik tersimpan di {figures}")


if __name__ == "__main__":
    main()
