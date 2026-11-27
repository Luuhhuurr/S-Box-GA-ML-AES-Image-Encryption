"""Pipeline eksperimen penuh.

Menghasilkan seluruh berkas di `artifacts/` yang menjadi sumber kebenaran
tunggal untuk aplikasi Streamlit maupun laporan PDF. Karena keduanya membaca
berkas yang sama, angka di makalah tidak mungkin berbeda dari angka di app.

Tahapan:
  ga       : jalankan GA, simpan S-Box dan metrik lengkap
  ml       : latih surrogate delta + A/B GA polos vs GA+ML
  images   : enkripsi/dekripsi 7 citra pada tiga mode chaining
  figures  : buat seluruh grafik
  report   : susun PDF
  all      : jalankan semuanya

Jalankan:
    python scripts/run_experiments.py --stage all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sbox_project import config  # noqa: E402
from sbox_project.aes import AES, MODES  # noqa: E402
from sbox_project.ga import GAConfig, run_ga  # noqa: E402
from sbox_project.imaging import (  # noqa: E402
    NPCR_IDEAL,
    UACI_IDEAL,
    critical_values,
    entropy,
    histogram_uniformity,
    npcr_uaci_byte,
    npcr_uaci_pixel,
    truncate_ciphertext,
)
from sbox_project.metrics import calculate_metrics, score_S, score_SV, score_St  # noqa: E402
from sbox_project.reference import AES_SBOX, GA_SBOX, SBOX44  # noqa: E402

KEY = b"GA-SBox-Demo-123"

#: Jumlah percobaan uji sensitivitas (balik satu bit) per citra per mode.
N_TRIALS = 30
IV = bytes.fromhex("00112233445566778899aabbccddeeff")

IMAGE_NAMES = [
    "cameraman",
    "lena_color_512",
    "livingroom",
    "mandril_color",
    "pirate",
    "woman_blonde",
    "woman_darkhair",
]


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------- tahap GA

def stage_ga(force: bool = False) -> dict:
    """Jalankan GA dan simpan S-Box terbaik beserta metriknya."""
    config.ensure_dirs()
    if config.SBOX_NPY.exists() and config.SBOX_METRICS_JSON.exists() and not force:
        _log("GA: keluaran sudah ada, dilewati (pakai --force-ga untuk mengulang)")
        return json.loads(config.SBOX_METRICS_JSON.read_text(encoding="utf-8"))

    cfg = GAConfig(pop_size=80, generations=150, restarts=8, elite=4, seed=42)
    _log(f"GA: {cfg.restarts} restart x {cfg.generations} generasi "
         f"(pop {cfg.pop_size}), estimasi ~6 menit")

    def progress(restart, total, best):
        _log(f"GA: restart {restart}/{total}, fitness terbaik {best:.6f}")

    result = run_ga(cfg, progress=progress)
    metrics = calculate_metrics(result.best_sbox)
    payload = {
        "source": "ga",
        "fitness": result.best_fitness,
        "evaluations": result.evaluations,
        "elapsed_seconds": result.elapsed_seconds,
        "restarts": result.restarts,
        "config": {
            "pop_size": cfg.pop_size,
            "generations": cfg.generations,
            "restarts": cfg.restarts,
            "elite": cfg.elite,
            "crossover_rate": cfg.crossover_rate,
            "mutation_rate": cfg.mutation_rate,
            "tournament_size": cfg.tournament_size,
            "seed": cfg.seed,
        },
        "metrics": {k: v for k, v in metrics.items()
                    if not isinstance(v, np.ndarray)},
        "scores": {
            "S": score_S(metrics),
            "SV": score_SV(metrics),
            "St": score_St(metrics),
        },
        "sbox_hex": [f"{int(v):02x}" for v in result.best_sbox],
        "matches_notebook_sbox": bool(np.array_equal(result.best_sbox, GA_SBOX)),
    }

    np.save(config.SBOX_NPY, result.best_sbox)
    config.SBOX_METRICS_JSON.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # tabel perbandingan tiga S-Box
    rows = []
    for name, sbox in [
        ("AES S-Box (bawaan)", AES_SBOX),
        ("S-box44 (paper)", SBOX44),
        ("S-Box GA (hasil kerja)", result.best_sbox),
    ]:
        m = calculate_metrics(sbox)
        rows.append(
            {
                "S-Box": name,
                "NL": m["NL"],
                "SAC (mean)": round(m["SAC_mean"], 6),
                "SAC (deviasi)": round(m["SAC_deviation"], 6),
                "BIC-NL": m["BIC_NL"],
                "BIC-SAC (mean)": round(m["BIC_SAC_mean"], 6),
                "BIC-SAC (deviasi)": round(m["BIC_SAC_deviation"], 6),
                "LAP": m["LAP"],
                "DAP": m["DAP"],
                "S": round(score_S(m), 6),
                "SV": round(score_SV(m), 6),
                "St": round(score_St(m), 6),
            }
        )
    _write_csv(config.COMPARISON_CSV, rows)

    _log(f"GA selesai: SAC mean={metrics['SAC_mean']:.6f}, "
         f"BIC-SAC mean={metrics['BIC_SAC_mean']:.6f}, S={score_S(metrics):.6f}")
    return payload


def _write_csv(path: Path, rows: list[dict]) -> None:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8")


# ------------------------------------------------------------ tahap citra

def stage_images(force: bool = False) -> list[dict]:
    """Enkripsi dan dekripsi seluruh citra pada tiga mode chaining."""
    config.ensure_dirs()
    if config.IMAGE_METRICS_CSV.exists() and not force:
        _log("Citra: keluaran sudah ada, dilewati")
        import pandas as pd

        return pd.read_csv(config.IMAGE_METRICS_CSV).to_dict("records")

    sbox = load_sbox()
    aes = AES(sbox)
    rows: list[dict] = []
    mode_rows: list[dict] = []

    from PIL import Image

    for name in IMAGE_NAMES:
        path = config.DATA_DIR / f"{name}.tif"
        if not path.exists():
            _log(f"Citra: {path.name} tidak ada, dilewati")
            continue

        with Image.open(path) as img:
            width, height = img.width, img.height
            channels = len(img.getbands())
            if channels == 1:
                img = img.convert("L")
            elif channels == 4:
                img = img.convert("RGBA")
            else:
                img = img.convert("RGB")
                channels = 3
            original = img.tobytes()

        ent_orig = entropy(original)
        length = len(original)
        cv_min, uaci_lo, uaci_hi = critical_values(width * height, alpha=0.05)

        for mode in MODES:
            ciphertext_full = aes.encrypt(original, KEY, IV, mode)
            recovered = aes.decrypt(ciphertext_full, KEY, IV, mode)
            roundtrip_ok = recovered == original
            # Buang blok padding PKCS#7 agar panjang sama dengan data citra.
            ciphertext = truncate_ciphertext(ciphertext_full, length)

            # Uji sensitivitas: balik satu bit plaintext pada beberapa posisi
            # acak, lalu bandingkan DUA CIPHERTEXT (bukan plaintext vs ciphertext).
            npcr_px_list, uaci_px_list = [], []
            npcr_b_list, uaci_b_list = [], []
            rng = np.random.RandomState(1234)
            for _ in range(N_TRIALS):
                pos = int(rng.randint(length))
                modified = bytearray(original)
                modified[pos] ^= 0x01
                cipher_modified = truncate_ciphertext(
                    aes.encrypt(bytes(modified), KEY, IV, mode), length
                )
                n_px, u_px = npcr_uaci_pixel(
                    ciphertext, cipher_modified, width, height, channels
                )
                n_b, u_b = npcr_uaci_byte(ciphertext, cipher_modified)
                npcr_px_list.append(n_px)
                uaci_px_list.append(u_px)
                npcr_b_list.append(n_b)
                uaci_b_list.append(u_b)

            npcr_px = float(np.mean(npcr_px_list))
            uaci_px = float(np.mean(uaci_px_list))
            npcr_b = float(np.mean(npcr_b_list))
            uaci_b = float(np.mean(uaci_b_list))
            npcr_lolos = sum(1 for n in npcr_px_list if n >= cv_min)
            uaci_lolos = sum(1 for u in uaci_px_list if uaci_lo <= u <= uaci_hi)
            hist = histogram_uniformity(ciphertext, width, height, channels)

            row = {
                "Gambar": name,
                "Mode": mode,
                "Lebar": width,
                "Tinggi": height,
                "Kanal": channels,
                "Percobaan": N_TRIALS,
                "Entropi asli": round(ent_orig, 6),
                "Entropi cipher": round(entropy(ciphertext), 6),
                "NPCR (%) per-piksel": round(npcr_px, 4),
                "NPCR (%) per-byte": round(npcr_b, 4),
                "UACI (%) per-piksel": round(uaci_px, 4),
                "UACI (%) per-byte": round(uaci_b, 4),
                "NPCR min (%)": round(min(npcr_px_list), 4),
                "NPCR maks (%)": round(max(npcr_px_list), 4),
                "Batas NPCR min (Wu)": round(cv_min, 4),
                "UACI bawah (Wu)": round(uaci_lo, 4),
                "UACI atas (Wu)": round(uaci_hi, 4),
                "Lolos NPCR (Wu)": f"{npcr_lolos}/{N_TRIALS}",
                "Lolos UACI (Wu)": f"{uaci_lolos}/{N_TRIALS}",
                "Histogram seragam": hist["all_uniform"],
                "Dekripsi identik": roundtrip_ok,
            }
            rows.append(row)
            if mode == "cbc_dual":
                mode_rows.append(
                    {
                        "Gambar": name,
                        "NPCR dual (%)": round(npcr_px, 4),
                        "NPCR CBC (%)": None,
                        "UACI dual (%)": round(uaci_px, 4),
                        "UACI CBC (%)": None,
                        "Entropi dual": round(entropy(ciphertext), 6),
                    }
                )
            elif mode == "cbc_std":
                mode_rows[-1]["NPCR CBC (%)"] = round(npcr_px, 4)
                mode_rows[-1]["UACI CBC (%)"] = round(uaci_px, 4)
                mode_rows[-1]["Entropi CBC"] = round(entropy(ciphertext), 6)

            _log(f"Citra {name:16s} {mode:9s} NPCR/px={npcr_px:7.4f}% "
                 f"UACI/px={uaci_px:7.4f}% ent={entropy(ciphertext):.6f} "
                 f"dekripsi={'OK' if roundtrip_ok else 'GAGAL'}")

    _write_csv(config.IMAGE_METRICS_CSV, rows)
    _write_csv(config.MODE_COMPARISON_CSV, mode_rows)
    return rows


def load_sbox() -> np.ndarray:
    """Ambil S-Box hasil GA, atau S-Box notebook sebagai cadangan."""
    if config.SBOX_NPY.exists():
        return np.load(config.SBOX_NPY)
    return GA_SBOX


# ----------------------------------------------------------------- bantuan

def main() -> int:
    parser = argparse.ArgumentParser(description="Pipeline eksperimen.")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "ga", "ml", "images", "figures", "report"],
    )
    parser.add_argument("--force", action="store_true", help="Hitung ulang walau berkas ada.")
    args = parser.parse_args()

    config.ensure_dirs()
    stages = (
        ["ga", "ml", "images", "figures", "report"]
        if args.stage == "all"
        else [args.stage]
    )

    for stage in stages:
        _log(f"=== Tahap {stage} ===")
        if stage == "ga":
            stage_ga(force=args.force)
        elif stage == "ml":
            from scripts.run_ml_ablation import main as ml_main

            ml_main(force=args.force)
        elif stage == "images":
            stage_images(force=args.force)
        elif stage == "figures":
            from scripts.make_figures import main as fig_main

            fig_main()
        elif stage == "report":
            from sbox_project.report import build_report

            path = build_report()
            _log(f"PDF tersimpan di {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
