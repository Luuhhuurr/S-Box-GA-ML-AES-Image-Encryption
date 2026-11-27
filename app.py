"""Aplikasi Streamlit: Generasi S-Box, Pengujian, Enkripsi Citra, dan Laporan.

Jalankan:
    streamlit run app.py

Aplikasi ini membaca hasil eksperimen dari folder artifacts/ yang dihasilkan
scripts/run_experiments.py. Bila hasilnya belum ada, tombol di tab
"Generasi S-Box" bisa menjalankannya secara langsung (di-cache).
"""

from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from sbox_project import config  # noqa: E402
from sbox_project.aes import AES, MODES  # noqa: E402
from sbox_project.ga import GAConfig, run_ga  # noqa: E402
from sbox_project.imaging import (  # noqa: E402
    critical_values,
    entropy,
    histogram_uniformity,
    npcr_uaci_byte,
    npcr_uaci_pixel,
    truncate_ciphertext,
)
from sbox_project.metrics import calculate_metrics, score_S, score_SV, score_St  # noqa: E402
from sbox_project.reference import AES_SBOX, GA_SBOX, SBOX44  # noqa: E402

st.set_page_config(
    page_title="S-Box Genetic Algorithm + Machine Learning",
    page_icon="S",
    layout="wide",
)

KEY = b"GA-SBox-Demo-123"
IV = bytes.fromhex("00112233445566778899aabbccddeeff")

#: Jumlah percobaan uji sensitivitas (balik satu bit) per citra.
N_TRIALS = 30

st.sidebar.title("Navigasi")
st.sidebar.markdown(
    """
    Proyek Kriptografi — Optimasi S-Box dengan
    **Genetic Algorithm + Machine Learning**, lalu penerapannya
    pada AES-128 untuk enkripsi citra.
    """
)


# --------------------------------------------------------------- pemuatan

@st.cache_data(show_spinner=False)
def load_metrics_json() -> dict | None:
    if config.SBOX_METRICS_JSON.exists():
        return json.loads(config.SBOX_METRICS_JSON.read_text(encoding="utf-8"))
    return None


@st.cache_data(show_spinner=False)
def load_table(name) -> pd.DataFrame | None:
    path = config.TABLES_DIR / name
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data(show_spinner=False)
def load_sbox_cached() -> np.ndarray:
    if config.SBOX_NPY.exists():
        return np.load(config.SBOX_NPY)
    return GA_SBOX


@st.cache_data(show_spinner=False)
def encrypt_image(image_bytes: bytes, key: bytes, iv: bytes, mode: str) -> dict:
    """Enkripsi dan dekripsi satu citra, hitung metriknya."""
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as img:
        width, height = img.size
        channels = len(img.getbands())
        img = img.convert("L") if channels == 1 else img.convert("RGB")
        original = img.tobytes()
        mode_pil = img.mode
        channels = 1 if mode_pil == "L" else 3

    sbox = load_sbox_cached()
    aes = AES(sbox)
    ciphertext_full = aes.encrypt(original, key, iv, mode)
    recovered = aes.decrypt(ciphertext_full, key, iv, mode)
    # Buang blok padding PKCS#7 agar panjang sama dengan data citra.
    ciphertext = truncate_ciphertext(ciphertext_full, len(original))

    rng = np.random.RandomState(1234)
    cv_min, uaci_lo, uaci_hi = critical_values(width * height, alpha=0.05)
    npcr_px_list, uaci_px_list = [], []
    npcr_b_list, uaci_b_list = [], []
    for _ in range(N_TRIALS):
        pos = int(rng.randint(len(original)))
        modified = bytearray(original)
        modified[pos] ^= 0x01
        cipher_modified = truncate_ciphertext(
            aes.encrypt(bytes(modified), key, iv, mode), len(original)
        )
        # Bandingkan DUA CIPHERTEXT, bukan plaintext dengan ciphertext.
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

    return {
        "width": width,
        "height": height,
        "channels": channels,
        "mode_pil": mode_pil,
        "original": original,
        "ciphertext": ciphertext,
        "recovered": recovered,
        "roundtrip_ok": recovered == original,
        "entropy_original": entropy(original),
        "entropy_cipher": entropy(ciphertext),
        "npcr_pixel": npcr_px,
        "npcr_byte": npcr_b,
        "uaci_pixel": uaci_px,
        "uaci_byte": uaci_b,
        "npcr_min": cv_min,
        "uaci_lo": uaci_lo,
        "uaci_hi": uaci_hi,
        "npcr_lolos": npcr_lolos,
        "uaci_lolos": uaci_lolos,
        "n_trials": N_TRIALS,
        "histogram": hist,
    }


# ------------------------------------------------------------------- tab 1

tab_home, tab_gen, tab_test, tab_img, tab_report = st.tabs(
    ["Beranda", "Generasi S-Box", "Pengujian S-Box", "Enkripsi Citra", "Laporan"]
)

with tab_home:
    st.header("Ringkasan Proyek")
    st.markdown(
        """
        Proyek ini membangun **S-Box 16x16** melalui **Genetic Algorithm yang
        dibantu model Machine Learning**, menguji kualitasnya dengan enam
        metrik standar, lalu menerapkannya sebagai pengganti S-Box bawaan
        pada **AES-128** untuk enkripsi tujuh citra uji standar.
        """
    )

    metrics_payload = load_metrics_json()
    if metrics_payload:
        m = metrics_payload["metrics"]
        scores = metrics_payload["scores"]
        st.subheader("Hasil utama")
        cols = st.columns(6)
        cols[0].metric("Nonlinearity (NL)", m["NL"], "target 112")
        cols[1].metric("BIC-NL", m["BIC_NL"], "target 112")
        cols[2].metric("SAC (mean)", f"{m['SAC_mean']:.6f}", "ideal 0.5")
        cols[3].metric("BIC-SAC (mean)", f"{m['BIC_SAC_mean']:.6f}", "ideal 0.5")
        cols[4].metric("LAP", f"{m['LAP']:.4f}", "makin kecil makin baik")
        cols[5].metric("DAP", f"{m['DAP']:.6f}", "batas bawah 4/256")
        st.caption(
            f"Skor paper: S = {scores['S']:.6f} · "
            f"SV = {scores['SV']:.6f} · St = {scores['St']:.6f}"
        )
    else:
        st.info(
            "Hasil eksperimen belum tersedia. Jalankan `python scripts/run_experiments.py --stage all` "
            "atau gunakan tab **Generasi S-Box**."
        )

    st.subheader("Tabel S-Box hasil (16 x 16)")
    sbox = load_sbox_cached()
    table = pd.DataFrame(
        np.asarray(sbox).reshape(16, 16),
        columns=[f"{i:02X}" for i in range(16)],
        index=[f"{i:02X}" for i in range(16)],
    )
    st.dataframe(
        table.style.background_gradient(cmap="viridis").format("{0:02X}"),
        width="stretch",
    )

    st.subheader("Perbandingan dengan S-Box lain")
    comparison = load_table("sbox_comparison.csv")
    if comparison is not None:
        st.dataframe(comparison, width="stretch", hide_index=True)
        st.caption(
            "Skor S, SV, St mengikuti konvensi paper Alamsyah dkk. "
            "Nilai lebih kecil berarti lebih baik untuk S dan SV; "
            "untuk St, lebih kecil juga lebih baik."
        )


# ------------------------------------------------------------------- tab 2

with tab_gen:
    st.header("Generasi S-Box")
    st.markdown(
        """
        **Genetic Algorithm** mencari S-Box berbentuk ekuivalen-affine dari
        fungsi invers: `S(x) = A · inv(B·x ⊕ d) ⊕ c`. Bentuk ini menjamin
        bijektivitas dan balance secara teoritis, sehingga NL, BIC-NL, LAP, dan
        DAP sudahoptimal. Degrees of freedom yang tersisa hanya pada
        **SAC** dan **BIC-SAC**, dan itulah yang dioptimasi.

        **Machine Learning** dipakai sebagai *surrogate delta*: model
        memprediksi perubahan kualitas akibat mutasi, sehingga hanya satu
        kandidat mutan yang perlu dievaluasi fitness sungguhan. Budget
        evaluasi tetap sama dengan GA polos.
        """
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Genetic Algorithm")
        pop_size = st.slider("Ukuran populasi", 20, 200, 80, step=10)
        generations = st.slider("Jumlah generasi", 20, 300, 150, step=10)
        restarts = st.slider("Jumlah restart", 1, 12, 8)
        seed = st.number_input("Seed", min_value=1, max_value=99999, value=42)
    with col_b:
        st.subheader("Batas waktu")
        estimate = pop_size * generations * restarts * 0.0035
        st.write(f"Estimasi durasi: **{estimate:.0f} detik**")
        st.caption(
            "GA dengan 8 restart memerlukan sekitar 5-6 menit. "
            "Gunakan tombol di bawah bila perlu menjalankan ulang."
        )

    if st.button("Jalankan GA", type="primary"):
        progress_bar = st.progress(0.0, text="Menyiapkan populasi awal...")
        status = st.empty()

        def on_progress(restart, total, best):
            progress_bar.progress(
                restart / total, text=f"Restart {restart}/{total} · fitness terbaik {best:.6f}"
            )

        start = time.time()
        result = run_ga(
            GAConfig(
                pop_size=pop_size,
                generations=generations,
                restarts=restarts,
                seed=int(seed),
            ),
            progress=on_progress,
        )
        progress_bar.progress(1.0, text="Selesai")
        status.success(f"Selesai dalam {time.time() - start:.1f} detik")

        metrics = calculate_metrics(result.best_sbox)
        st.session_state["ga_result"] = result
        st.session_state["ga_metrics"] = metrics

    if "ga_result" in st.session_state:
        result = st.session_state["ga_result"]
        metrics = st.session_state["ga_metrics"]
        st.subheader("Hasil")
        cols = st.columns(4)
        cols[0].metric("Fitness terbaik", f"{result.best_fitness:.6f}")
        cols[1].metric("SAC deviasi", f"{metrics['SAC_deviation']:.6f}")
        cols[2].metric("BIC-SAC deviasi", f"{metrics['BIC_SAC_deviation']:.6f}")
        cols[3].metric("Evaluasi", f"{result.evaluations:,}")

        st.dataframe(
            pd.DataFrame(result.restarts), width="stretch", hide_index=True
        )

        download_npy = st.download_button(
            "Unduh S-Box (.npy)",
            data=io.BytesIO(result.best_sbox.tobytes()),
            file_name="sbox.npy",
        )
        st.download_button(
            "Unduh metrik (.json)",
            data=json.dumps(
                {
                    "metrics": {k: v for k, v in metrics.items() if not isinstance(v, np.ndarray)},
                    "scores": {
                        "S": score_S(metrics),
                        "SV": score_SV(metrics),
                        "St": score_St(metrics),
                    },
                },
                indent=2,
            ),
            file_name="sbox_metrics.json",
            mime="application/json",
        )


# ------------------------------------------------------------------- tab 3

with tab_test:
    st.header("Pengujian Kualitas S-Box")
    st.markdown(
        """
        Enam metrik standar yang diminta tugas:

        | Metrik | Definisi | Nilai ideal |
        |---|---|---|
        | Nonlinearity (NL) | Jarak maksimum aproksimasi linear | 112 |
        | SAC | Rata-rata perubahan bit keluaran saat satu bit masukan dibalik | 0.5 |
        | BIC-NL | Nonlinearity komponen-wise | 112 |
        | BIC-SAC | SAC untuk pasangan bit keluaran | 0.5 |
        | LAP | Linear Approximation Probability | 0.0625 (semakin kecil makin baik) |
        | DAP | Differential Approximation Probability | 4/256 (batas bawah) |
        """
    )

    sbox = load_sbox_cached()
    metrics = calculate_metrics(sbox)

    cols = st.columns(3)
    cols[0].metric("Nonlinearity (NL)", metrics["NL"])
    cols[1].metric("BIC-NL", metrics["BIC_NL"])
    cols[2].metric("DAP", f"{metrics['DAP']:.6f}", "batas bawah 4/256")
    cols[0].metric("SAC (mean)", f"{metrics['SAC_mean']:.6f}")
    cols[1].metric("SAC (deviasi)", f"{metrics['SAC_deviation']:.6f}")
    cols[2].metric("BIC-SAC (mean)", f"{metrics['BIC_SAC_mean']:.6f}")

    st.caption(
        "SAC (mean) adalah nilai rata-rata matriks SAC — satuan yang dipakai "
        "paper. SAC (deviasi) adalah rata-rata |nilai − 0.5| — satuan yang "
        "dipakai notebook. Keduanya ditampilkan agar tidak tertukar."
    )

    st.subheader("Matriks SAC 8 x 8")
    matrix = np.asarray(metrics["SAC_matrix"])
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=0.35, vmax=0.65)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", fontsize=7)
    ax.set_xlabel("Bit keluaran")
    ax.set_ylabel("Bit masukan")
    ax.set_title("Matriks SAC (ideal: semua 0.5)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    st.pyplot(fig)

    st.subheader("Tabel perbandingan")
    comparison = load_table("sbox_comparison.csv")
    if comparison is not None:
        st.dataframe(comparison, width="stretch", hide_index=True)

    st.subheader("Ablasi GA vs GA+ML")
    ablation = load_table("ablation.csv")
    if ablation is not None:
        st.dataframe(ablation, width="stretch", hide_index=True)
        summary = ablation.groupby("Varian")["SAC deviasi"].agg(["mean", "min"]).reset_index()
        st.dataframe(summary, width="stretch", hide_index=True)
        st.caption(
            "Deviasi SAC yang lebih kecil berarti lebih baik. "
            "Semua varian memakai budget evaluasi yang sama."
        )
    else:
        st.info(
            "Belum ada tabel ablasi. Jalankan `python scripts/run_ml_ablation.py`."
        )


# ------------------------------------------------------------------- tab 4

with tab_img:
    st.header("Enkripsi Citra")
    st.markdown(
        """
        AES-128 memakai **S-Box hasil GA**, bukan S-Box bawaan.
        Tiga mode chaining disediakan agar perbandingan transparan:

        * **`cbc_dual`** — CBC maju lalu CBC mundur. **Non-standar.** Dipakai
          teammate dan menghasilkan NPCR/UACI yang tinggi karena perubahan satu
          byte pada citra asli menyebar ke seluruh ciphertext.
        * **`cbc_std`** — CBC standar (IEEE 11938-1).
        * **`ecb`** — tanpa chaining, hanya sebagai pembanding.
        """
    )

    available = sorted(p.name for p in config.DATA_DIR.glob("*.tif"))
    if not available:
        st.warning(
            "Belum ada citra di folder data/. Jalankan `python scripts/fetch_data.py`."
        )
    else:
        image_name = st.selectbox("Pilih citra", available)
        mode = st.selectbox(
            "Mode chaining",
            MODES,
            format_func=lambda m: {
                "cbc_dual": "CBC dua arah (non-standar, ciptaan kelompok)",
                "cbc_std": "CBC standar (IEEE 11938-1)",
                "ecb": "ECB (tanpa chaining)",
            }[m],
        )

        path = config.DATA_DIR / image_name
        data = path.read_bytes()

        with st.spinner("Mengenkripsi..."):
            result = encrypt_image(data, KEY, IV, mode)

        from PIL import Image

        def as_image(buf):
            return Image.frombytes(result["mode_pil"], (result["width"], result["height"]), buf)

        col1, col2, col3 = st.columns(3)
        col1.image(as_image(result["original"]), caption="Citra asli", width="stretch")
        col2.image(as_image(result["ciphertext"]), caption="Citra terenkripsi", width="stretch")
        col3.image(as_image(result["recovered"]), caption="Hasil dekripsi", width="stretch")

        if result["roundtrip_ok"]:
            st.success("Dekripsi berhasil: citra hasil dekripsi identik bit-per-bit dengan citra asli.")
        else:
            st.error("Dekripsi GAGAL: hasil dekripsi tidak identik dengan citra asli.")

        st.subheader("Metrik kualitas enkripsi")
        cols = st.columns(4)
        cols[0].metric("Entropi asli", f"{result['entropy_original']:.6f}")
        cols[1].metric("Entropi ciphertext", f"{result['entropy_cipher']:.6f}", "ideal 8")
        cols[2].metric("NPCR per-piksel (%)", f"{result['npcr_pixel']:.4f}",
                       f"min Wu {result['npcr_min']:.4f}")
        cols[3].metric("UACI per-piksel (%)", f"{result['uaci_pixel']:.4f}",
                       f"{result['uaci_lo']:.4f}-{result['uaci_hi']:.4f}")

        st.caption(
            f"NPCR per-byte (konvensi notebook): {result['npcr_byte']:.4f}% · "
            f"UACI per-byte: {result['uaci_byte']:.4f}%. "
            "Nilai per-piksel mengikuti Eq. (7) paper Alamsyah dkk. "
            "NPCR dan UACI dihitung dengan membandingkan dua ciphertext "
            "(citra asli terenkripsi versus citra dengan satu bit dibalik), "
            f"selama {result['n_trials']} percobaan."
        )

        cols = st.columns(2)
        cols[0].write(
            f"NPCR vs batas kritis Wu et al.: **{result['npcr_lolos']}/{result['n_trials']}** percobaan lulus"
        )
        cols[1].write(
            f"UACI vs batas kritis Wu et al.: **{result['uaci_lolos']}/{result['n_trials']}** percobaan lulus"
        )

        st.subheader("Histogram")
        channels = result["channels"]
        orig = np.frombuffer(result["original"], np.uint8).reshape(
            result["height"], result["width"], channels
        )
        ciph = np.frombuffer(result["ciphertext"], np.uint8).reshape(
            result["height"], result["width"], channels
        )
        fig, axes = plt.subplots(2, channels, figsize=(4.6 * channels, 6.0), squeeze=False)
        for c in range(channels):
            axes[0][c].hist(orig[:, :, c].ravel(), bins=256, range=(0, 256), color="#1f4e79")
            axes[0][c].set_title("Asli" if channels == 1 else f"Asli kanal {c}")
            axes[1][c].hist(ciph[:, :, c].ravel(), bins=256, range=(0, 256), color="#c0504d")
            axes[1][c].set_title("Terenkripsi" if channels == 1 else f"Terenkripsi kanal {c}")
        fig.tight_layout()
        st.pyplot(fig)

        st.subheader("Uji keseragaman histogram (chi-square)")
        for record in result["histogram"]["channels"]:
            st.write(
                f"Kanal {record['channel']}: chi-square = {record['chi_square']:.2f}, "
                f"p-value = {record['p_value']:.4f} — "
                f"{'seragam' if record['uniform'] else 'tidak seragam'}"
            )

        st.download_button(
            "Unduh ciphertext (.enc)",
            data=result["ciphertext"],
            file_name=f"{Path(image_name).stem}_cipher.bin",
        )


# ------------------------------------------------------------------- tab 5

with tab_report:
    st.header("Laporan")
    st.markdown(
        """
        Laporan berbentuk makalah lengkap (PDF): abstrak, pendahuluan, tinjauan
        pustaka, metode, implementasi, hasil dan pembahasan, kesimpulan, serta
        daftar pustaka. Seluruh angka pada laporan dibaca dari berkas yang sama
        dengan yang dipakai tab-tab lain, sehingga tidak mungkin berbeda.
        """
    )

    if config.REPORT_PDF.exists():
        st.success(f"Laporan tersedia: {config.REPORT_PDF.name}")
        with open(config.REPORT_PDF, "rb") as handle:
            st.download_button(
                "Unduh laporan PDF",
                data=handle.read(),
                file_name=config.REPORT_PDF.name,
                mime="application/pdf",
            )
        st.download_button(
            "Unduh seluruh data eksperimen (.json)",
            data=json.dumps(load_metrics_json() or {}, indent=2),
            file_name="sbox_metrics.json",
            mime="application/json",
        )
    else:
        st.warning("Laporan belum dibuat. Jalankan `python scripts/run_experiments.py --stage report`.")

    if st.button("Susun laporan sekarang"):
        with st.spinner("Menyusun PDF..."):
            from sbox_project.report import build_report

            path = build_report()
        st.success(f"Laporan dibuat: {path}")
        st.rerun()
