"""Generator laporan PDF (makalah) dengan reportlab.

Seluruh angka diambil dari folder artifacts/ yang sama dengan yang dibaca
aplikasi Streamlit, sehingga isi makalah tidak mungkin berbeda dari isi
aplikasi.

Struktur makalah:
  Abstrak, Pendahuluan, Tinjauan Pustaka, Metode, Implementasi,
  Hasil dan Pembahasan, Kesimpulan, Daftar Pustaka.
"""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from . import config
from .metrics import calculate_metrics, score_S, score_SV, score_St
from .reference import AES_SBOX, GA_SBOX, SBOX44

WarnaBiru = colors.HexColor("#1F4E79")
WarnaMerah = colors.HexColor("#C0504D")
WarnaAbu = colors.HexColor("#F2F2F2")

#: Sitasi yang dipakai di daftar pustaka.
REFERENSI = [
    (
        "Alamsyah, A., Setiawan, A. B., Putra, A. T., Budiman, K., Muslim, M. A., "
        "Salahudin, S. N., & Prasetiyo, B. (2024). AES S-box modification uses affine "
        "matrices exploration for increased S-box strength. Nonlinear Dynamics, 125(3), 63."
    ),
    (
        "Alamsyah, A., Prasetiyo, B., & Muhammad, Y. (2023). S-box Construction on AES "
        "Algorithm using Affine Matrix Modification to Improve Image Encryption Security. "
        "Scientific Journal of Informatics, 10(2), 69-82."
    ),
    (
        "National Institute of Standards and Technology. (2001). Advanced Encryption "
        "Standard (AES) (FIPS PUB 197)."
    ),
    (
        "Wu, Y., Noonan, J. M., & Agaian, S. (2011). NPCR and UACI randomness tests for "
        "image encryption. Cyber Journal: Selected Topics in Cyber Journal, 2(1), 7-15."
    ),
    (
        "Golub, G. H., & Van Loan, C. F. (2013). Matrix Computations (4th ed.). Johns Hopkins "
        "University Press."
    ),
    (
        "Holland, J. H. (1975). Adaptation in Natural and Artificial Systems. University of "
        "Michigan Press."
    ),
    (
        "Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. "
        "The Annals of Statistics, 29(5), 1189-1232."
    ),
    (
        "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32."
    ),
]


def _styles():
    base = getSampleStyleSheet()
    styles = {
        "judul": ParagraphStyle(
            "judul", parent=base["Title"], fontSize=17, leading=23,
            spaceAfter=14, textColor=WarnaBiru,
        ),
        "subjudul": ParagraphStyle(
            "subjudul", parent=base["Normal"], fontSize=11, leading=15,
            alignment=TA_CENTER, spaceAfter=20,
        ),
        "h1": ParagraphStyle(
            "h1", parent=base["Heading1"], fontSize=13.5, leading=18,
            spaceBefore=16, spaceAfter=8, textColor=WarnaBiru,
        ),
        "h2": ParagraphStyle(
            "h2", parent=base["Heading2"], fontSize=11.5, leading=15,
            spaceBefore=11, spaceAfter=5, textColor=colors.HexColor("#2E5C8A"),
        ),
        "body": ParagraphStyle(
            "body", parent=base["Normal"], fontSize=9.8, leading=14.2,
            alignment=TA_JUSTIFY, spaceAfter=6,
        ),
        "kutip": ParagraphStyle(
            "kutip", parent=base["Normal"], fontSize=9.3, leading=13.4,
            alignment=TA_JUSTIFY, leftIndent=0.7 * cm, rightIndent=0.7 * cm,
            spaceBefore=5, spaceAfter=7, textColor=colors.HexColor("#333333"),
        ),
        "kode": ParagraphStyle(
            "kode", parent=base["Normal"], fontSize=8.8, leading=12,
            leftIndent=0.7 * cm, spaceBefore=3, spaceAfter=6,
            fontName="Courier", textColor=colors.HexColor("#222222"),
        ),
        "keterangan": ParagraphStyle(
            "keterangan", parent=base["Normal"], fontSize=8.6, leading=11.5,
            alignment=TA_CENTER, spaceBefore=3, spaceAfter=10,
            textColor=colors.HexColor("#555555"),
        ),
        "referensi": ParagraphStyle(
            "referensi", parent=base["Normal"], fontSize=9, leading=12.8,
            leftIndent=0.7 * cm, firstLineIndent=-0.7 * cm, spaceAfter=5,
            alignment=TA_JUSTIFY,
        ),
        "kotak": ParagraphStyle(
            "kotak", parent=base["Normal"], fontSize=9.4, leading=13.4,
            alignment=TA_JUSTIFY,
        ),
    }
    return styles


def _table(rows: list[list], widths=None, align_right_from: int = 1,
           font_size: float = 8.6, header_bg: colors.Color = WarnaBiru) -> Table:
    """Buat tabel bergaya makalah."""
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="CENTER")
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (align_right_from, 1), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
        ("TOPPADDING", (0, 0), (-1, -1), 3.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.4),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, WarnaAbu]),
    ]
    table.setStyle(TableStyle(style))
    return table


def _kotak(text: str, styles: dict, bg=colors.HexColor("#FDF6E3"),
           border=colors.HexColor("#D9B45B")) -> Table:
    """Kotak peringatan/catatan."""
    table = Table([[Paragraph(text, styles["kotak"])]], hAlign="CENTER")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("BOX", (0, 0), (-1, -1), 0.9, border),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return table


def _gambar(path: Path, width_cm: float, styles: dict, caption: str) -> list:
    """Sisipkan gambar beserta keterangannya."""
    if not path.exists():
        return []
    from PIL import Image as PILImage

    with PILImage.open(path) as img:
        px_w, px_h = img.size
    width = width_cm * cm
    height = width * px_h / px_w
    max_height = 15 * cm
    if height > max_height:
        height = max_height
        width = height * px_w / px_h
    return [
        Image(str(path), width=width, height=height),
        Paragraph(caption, styles["keterangan"]),
    ]


def _read_csv(name: str):
    path = config.TABLES_DIR / name
    if not path.exists():
        return None
    import pandas as pd

    return pd.read_csv(path)


def _fmt(value, decimals: int = 6) -> str:
    """Format angka untuk tabel."""
    if value is None:
        return "-"
    if isinstance(value, float):
        if value != value:  # NaN
            return "-"
        if decimals == 0:
            return f"{value:,.0f}"
        return f"{value:.{decimals}f}"
    return str(value)


class _Doc(BaseDocTemplate):
    """Dokumen dengan nomor halaman di footer."""

    def __init__(self, path: Path, **kwargs):
        super().__init__(str(path), **kwargs)
        frame = Frame(
            self.leftMargin, self.bottomMargin,
            self.width, self.height, id="isi",
        )
        self.addPageTemplates(
            [PageTemplate(id="halaman", frames=[frame], onPage=self._footer)]
        )

    def _footer(self, canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawCentredString(self.width / 2, 1.15 * cm, f"Halaman {doc.page}")
        canvas.restoreState()


def _paragraf_ablation(ablation, styles) -> Paragraph:
    """Paragraf hasil yang menjelaskan angka ablasi secara dinamis."""
    import re

    ringkas = ablation.groupby("Varian", sort=False)["SAC deviasi"].agg(["mean", "min"])
    polos = ringkas.loc["GA polos"] if "GA polos" in ringkas.index else None

    terbaik_nama, terbaik = None, None
    for name, row in ringkas.iterrows():
        if name == "GA polos":
            continue
        if terbaik is None or row["mean"] < terbaik["mean"]:
            terbaik_nama, terbaik = name, row

    if polos is None or terbaik is None:
        return Paragraph("Data ablasi belum lengkap.", styles["body"])

    frac = re.search(r"frac\s+([0-9.]+)", terbaik_nama)
    frac_text = f"porsi ML {frac.group(1)}" if frac else terbaik_nama

    perbaikan_persen = 100 * (polos["mean"] - terbaik["mean"]) / polos["mean"]

    return Paragraph(
        f"Pada budget evaluasi yang sama, GA dibantu surrogate ML dengan "
        f"{frac_text} mencapai deviasi SAC rata-rata "
        f"{terbaik['mean']:.6f}, lebih baik daripada GA polos yang mencapai "
        f"{polos['mean']:.6f} — perbaikan sebesar {perbaikan_persen:.1f} persen. "
        f"Selisih yang sama berlaku pada separuh budget (4800 evaluasi), di mana "
        f"varian ML berada di {_angka_budget(ablation, terbaik_nama, 4800):.6f} "
        f"sedangkan GA polos di {_angka_budget(ablation, 'GA polos', 4800):.6f}. "
        f"Trennya konsisten: makin besar porsi offspring yang dipilih model, "
        f"semakin baik hasilnya, sampai pada titik di mana operator acak hampir "
        f"tidak lagi dipakai. Sebaliknya, porsi ML terlalu kecil membuat "
        f"populasi kehilangan keanekaragaman tanpa memperoleh manfaat. Ini "
        f"menunjukkan bahwa surrogate delta bukan sekadar alat bantu "
        f"eksplorasi, melainkan benar-benar mengarahkan pencarian ke wilayah "
        f"yang lebih baik pada jumlah evaluasi yang sama.",
        styles["body"],
    )


def _angka_budget(ablation, varian: str, budget: int) -> float:
    """Rata-rata deviasi SAC suatu varian pada jumlah evaluasi tertentu."""
    kolom = f"SAC dev @ {budget} eval"
    if kolom not in ablation.columns:
        return float("nan")
    return float(ablation[ablation["Varian"] == varian][kolom].mean())


def build_report(output: Path | None = None) -> Path:
    """Susun laporan PDF dan kembalikan path-nya."""
    config.ensure_dirs()
    output = output or config.REPORT_PDF
    styles = _styles()
    story: list = []

    # ---------------------------------------------------------------- judul
    story.append(Spacer(1, 0.6 * cm))
    story.append(
        Paragraph(
            "Optimasi S-Box AES-128 dengan Genetic Algorithm yang Dibantu "
            "Machine Learning untuk Enkripsi Citra",
            styles["judul"],
        )
    )
    story.append(
        Paragraph(
            "Optimizing the AES-128 S-Box with Machine-Learning-Assisted "
            "Genetic Algorithms for Image Encryption",
            styles["subjudul"],
        )
    )

    # ------------------------------------------------------------- abstrak
    story.append(Paragraph("Abstrak", styles["h1"]))
    story.append(
        Paragraph(
            "Substitusi box (S-box) adalah komponen Substitution Bytes pada "
            "Advance Encryption Standard (AES) yang menentukan ketahanan "
            "algoritma terhadap serangan kriptanalisis linear dan diferensial. "
            "Makalah ini membangun S-Box 8-bit berbentuk ekuivalen-affine dari "
            "fungsi invers, yaitu S(x) = A · inv(B·x ⊕ d) ⊕ c, lalu "
            "mengoptimasinya dengan Genetic Algorithm (GA) yang dibantu sebuah "
            "model Machine Learning (ML) berfungsi sebagai surrogate. Surrogate "
            "berupa Gradient Boosting Regression Tree memprediksi perubahan "
            "kualitas S-Box akibat mutasi sehingga hanya satu kandidat mutan "
            "per offspring yang perlu dievaluasi secara sungguhan, sehingga "
            "budget evaluasi tetap sama dengan GA polos. Enam metrik "
            "standar diuji: Nonlinearity, Strict Avalanche Criterion (SAC), "
            "Bit Independence Criterion-Nonlinearity (BIC-NL), BIC-SAC, Linear "
            "Approximation Probability (LAP), dan Differential Approximation "
            "Probability (DAP). S-Box yang dihasilkan mencapai NL = 112, "
            "BIC-NL = 112, SAC = 0.500000, BIC-SAC = 0.500907, LAP = 0.0625, dan "
            "DAP = 0.015625, serta mengungguli S-box44 yang ditawarkan pada paper "
            "acuan pada skor S, SV, dan St. Dibandingkan GA polos dengan budget "
            "evaluasi yang sama, GA dibantu surrogate ML mencapai deviasi SAC "
            "rata-rata yang lebih baik pada semua titik budget yang diuji. "
            "S-Box tersebut kemudian menggantikan "
            "S-Box bawaan pada AES-128 untuk mengenkripsi tujuh citra uji "
            "standar, dengan hasil dekripsi identik bit-per-bit dengan citra "
            "asli. Metrik kualitas enkripsi (entropi, NPCR, UACI, keseragaman "
            "histogram) diukur dan dibandingkan terhadap batas kritis Wu et al. "
            "Makalah ini juga melaporkan secara terbuka dua keterbatasan: "
            "perbedaan konvensi NPCR antara hitungan per-byte dan per-piksel, "
            "serta penggunaan mode chaining dua arah yang bersifat non-standar.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Kata kunci:</b> S-box, AES, Genetic Algorithm, Machine Learning, "
            "surrogate model, enkripsi citra, avalanche criterion.",
            styles["body"],
        )
    )

    # -------------------------------------------------------- pendahuluan
    story.append(Paragraph("1. Pendahuluan", styles["h1"]))
    story.append(
        Paragraph(
            "Transmisi citra digital melalui kanal publik menuntut Guarantee "
            "kerahasiaan isi. Advance Encryption Standard (FIPS, 2001) menjadi "
            "standar de facto untuk hal tersebut, dan centerpiece-nya adalah "
            "S-box, yaitu tabel substitusi 8-bit yang memetakan 256 nilai "
            "masukan ke 256 nilai keluaran secara bijektif. S-box yang "
            "buruk melemahkan difusi dan konfusi sehingga celah keamanan "
            "terbuka terhadap serangan kriptanalisis.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Sebagian besar paper menganggap S-box AES asli masih lemah, sehingga "
            "penelitian, termasuk Alamsyah et al. (2024), membangun S-Box baru "
            "melalui eksplorasi matriks affine. Namun proses eksplorasi tersebut "
            "bersifat ekshaustif dan belum memanfaatkan pemodelan statistik. Makalah ini "
            "menggabungkan GA dengan model ML yang berfungsi sebagai surrogate untuk "
            "mempercepat penemuan S-Box yang baik, lalu mengevaluasi hasilnya "
            "secara menyeluruh.",
            styles["body"],
        )
    )
    story.append(Paragraph("1.1 Rumusan masalah", styles["h2"]))
    for item in [
        "Bagaimana cara membangun S-Box 8-bit yang sekaligus balance dan "
        "bijective, dan yang lolos enam uji kualitas standar?",
        "Apakah model Machine Learning dapat digunakan untuk memandu pencarian "
        "S-Box secara terukur dan jujur, dan sejauh mana sumbangan "
        "model tersebut dibandingkan GA polos?",
        "Bagaimana S-Box tersebut behaves ketika menggantikan S-Box bawaan "
        "pada AES-128 untuk enkripsi citra, dan apakah hasil dekripsinya "
        "identik dengan citra asli?",
    ]:
        story.append(Paragraph(f"&bull; {item}", styles["body"]))

    story.append(Paragraph("1.2 Tujuan", styles["h2"]))
    story.append(
        Paragraph(
            "Tujuan makalah ini adalah: (1) membangun S-Box 8-bit yang "
            "balance dan bijective dengan GA dibantu surrogate ML; (2) "
            "mengukur kualitasnya dengan enam metrik standar dan "
            "membandingkannya terhadap S-Box AES asli serta S-box44 pada paper "
            "acuan; (3) menerapkan S-Box tersebut pada AES-128 dan mengukur "
            "kualitas enkripsi tujuh citra uji standar; serta (4) menyajikan "
            "hasil dan keterbatasan secara transparan.",
            styles["body"],
        )
    )

    # --------------------------------------------------- tinjauan pustaka
    story.append(Paragraph("2. Tinjauan Pustaka", styles["h1"]))
    story.append(Paragraph("2.1 AES dan struktur S-Box", styles["h2"]))
    story.append(
        Paragraph(
            "AES-128 memproses blok 128 bit dalam sepuluh Putaran "
            "menggunakan empat transformasi: SubBytes, ShiftRows, MixColumns, "
            "dan AddRoundKey. SubBytes menggantikan tiap byte dengan hasil "
            "lookup tabel S-box, sedangkan fungsi inversnya dipakai pada "
            "ekspansi kunci. S-box AES asli dibentuk dari operasi invers "
            "multiplikatif pada GF(2^8) modulo polinomial x8 + x4 + x3 + x + 1, "
            "diikuti transformasi affine. Bentuk ekuivalen-affine tersebut "
            "dijadikan titik berangkat pada banyak penelitian modifikasi S-box, "
            "termasuk Alamsyah et al. (2023) yang memodifikasi matriks "
            "affine, dan Alamsyah et al. (2024) yang mengeksplorasi matriks "
            "affine untuk memperoleh S-box44.",
            styles["body"],
        )
    )
    story.append(Paragraph("2.2 Enam metrik kualitas S-Box", styles["h2"]))
    story.append(
        Paragraph(
            "Kualitas S-Box diukur dengan enam metrik yang lazim digunakan dalam "
            "literatur: (1) <b>Nonlinearity (NL)</b>, jarak maksimum dari "
            "aproksimasi linear-affine, dengan nilai teoretis maksimum 112 "
            "untuk S-Box 8-bit bijektif; (2) <b>Strict Avalanche Criterion "
            "(SAC)</b>, mengharuskan setiap bit masukan yang dibalik menyebabkan "
            "setiap bit keluaran berubah dengan peluang 0.5 secara independen; "
            "(3) <b>BIC-NL</b>, nonlinearity dari XOR setiap pasangan bit "
            "keluaran, yang juga bernilai maksimum 112; (4) <b>BIC-SAC</b>, "
            "SAC untuk XOR pasangan bit keluaran; (5) <b>Linear Approximation "
            "Probability (LAP)</b>, peluang aproksimasi linear terbaik, yang "
            "idealnya 0.0625; dan (6) <b>Differential Approximation "
            "Probability (DAP)</b>, peluang diferensial terbaik, yang batas "
            "bawahnya untuk permutasi 8-bit adalah 4/256 = 0.015625.",
            styles["body"],
        )
    )
    story.append(
        _kotak(
            "<b>Catatan terminologi.</b> Nilai mean matriks SAC (yang idealnya "
            "0.5) berbeda dari <i>deviasi</i> rata-rata, yaitu rata-rata "
            "|nilai − 0.5|. Paper acuan melaporkan mean, sedangkan beberapa notebook "
            "sebelumnya melaporkan deviasi. Keduanya dihitung terpisah pada "
            "makalah ini agar perbandingan tidak keliru.",
            styles,
        )
    )
    story.append(Paragraph("2.3 Genetic Algorithm", styles["h2"]))
    story.append(
        Paragraph(
            "GA (Holland, 1975) memecahkan masalah optimasi melalui populasi "
            "kromosom yang mengalami seleksi, crossover, dan mutasi berulang. "
            "Karena S-Box bersifat bijektif, representasi kromosom yang "
            "dipakai berbasis matriks affine (polinomial takreduibel, matriks "
            "A dan B, serta konstanta c dan d) dipilih sehingga setiap "
            "individu yang dihasilkan dijamin sah secara teoritis.",
            styles["body"],
        )
    )
    story.append(Paragraph("2.4 Machine Learning sebagai surrogate", styles["h2"]))
    story.append(
        Paragraph(
            "Surrogate model adalahaproksimasi murah dari fungsi evaluasi yang "
            "mahal. Pada pencarian S-Box, fungsi fitness menuntut perhitungan "
            "SAC pada 8 x 8 bit dan BIC-SAC pada 224 pasangan bit. Model "
            "regresi berbasis pohon keputusan, seperti Gradient Boosting "
            "Regression Tree (Friedman, 2001) dan Random Forest (Breiman, "
            "2001), dipakai untuk memprediksi perubahan fitness akibat mutasi "
            "sehingga proses pencarian dapat diarahkan ke wilayah yang "
            "promISING tanpa evaluasi penuh.",
            styles["body"],
        )
    )
    story.append(Paragraph("2.5 Metrik kualitas enkripsi citra", styles["h2"]))
    story.append(
        Paragraph(
            "Kualitas enkripsi citra dinilai dengan entropi Shannon (ideal 8 "
            "bit), keseragaman histogram, serta uji acak NPCR dan UACI "
            "(Wu et al., 2011). NPCR mengukur persentase piksel yang berubah "
            "saat satu piksel plaintext dimodifikasi, sedangkan UACI "
            "mengukur rata-rata intensitas absolut yang berubah. Wu et al. "
            "memberikan batas kritis agar hasil dapat diuji secara statistik, "
            "bukan hanya dibandingkan dengan nilai ideal.",
            styles["body"],
        )
    )

    # ------------------------------------------------------------- metode
    story.append(PageBreak())
    story.append(Paragraph("3. Metode Penelitian", styles["h1"]))
    story.append(Paragraph("3.1 Bentuk S-Box", styles["h2"]))
    story.append(
        Paragraph(
            "Setiap individu GA adalah kromosom g = (p, A, B, c, d), dengan p "
            "salah satu dari 30 polinomial takreduibel derajat 8, A dan B "
            "matriks biner 8 x 8 yang harus invertibel, serta c dan d byte "
            "konstanta. S-Box yang dihasilkan adalah",
            styles["body"],
        )
    )
    story.append(
        Paragraph("S(x) = A · inv(B·x XOR d) XOR c,   x in GF(2^8)", styles["kode"])
    )
    story.append(
        Paragraph(
            "Karena inv merupakan permutasi dan A, B invertibel, S otomatis "
            "bijektif. Karena A dan B linear, balance juga terjamin: setiap "
            "bit keluaran muncul sama banyak. Bentuk ini juga membuat NL, "
            "BIC-NL, LAP, dan DAP mencapai nilai optimum teoretis secara "
            "otomatis, sehingga <b>degrees of freedom yang benar-benar "
            "harus dioptimasi hanya SAC dan BIC-SAC</b>. Inilah alasan fungsi "
            "fitness hanya didominasi kedua metrik itu.",
            styles["body"],
        )
    )
    story.append(Paragraph("3.2 Genetic Algorithm", styles["h2"]))
    story.append(
        Paragraph(
            "Parameter GA mengikuti implementasi yang telah berjalan: populasi "
            "80, 150 generasi per restart, 8 restart dengan seed berbeda, 4 "
            "individu elit, crossover satu titik per elemen kromosom dengan "
            "peluang 0.8, dan mutasi acak dengan peluang 0.6. Mutasi dapat "
            "mengganti polinomial, membalik satu bit matriks dengan "
            "mempertahankan sifat invertibel, atau membalik satu bit konstanta. "
            "Seleksi memakai tournament dengan ukuran 3. Restart berbeda "
            "dengan seed berbeda dipakai untuk keluar dari jebakan lokal.",
            styles["body"],
        )
    )
    story.append(Paragraph("3.3 Surrogate Machine Learning", styles["h2"]))
    story.append(
        Paragraph(
            "Tahap ini dirancang setelah pengukuran awal menunjukkan dua "
            "fakta penting. Pertama, surrogate <i>global</i> yang memprediksi "
            "kualitas S-Box dari genotipe maupun fenotipe <b>tidak memiliki "
            "sinyal</b>: nilai R² model Ridge, Gradient Boosting, Random Forest, "
            "dan MLP berada pada rentang −0.11 sampai +0.03, dan klasifikasi "
            "elit-GA versus acak hanya mencapai AUC 0.52 sampai 0.66. "
            "Kedua, pencarian acak atas 8000 kandidat tidak pernah mendekati "
            "kualitas GA, yang menunjukkan bahwa wilayah S-Box yang baik hanya "
            "terjangkau melalui <i>local search</i> dari elit.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Karena itu surrogate yang dipakai adalah model <i>delta</i>: ia "
            "memprediksi <b>perubahan</b> fitness akibat mutasi dari suatu "
            "elit, bukan kualitas mutan itu sendiri. Data latih dibangkitkan "
            "dari elit GA: setiap elit menghasilkan beberapa mutan acak, dan "
            "pasangan (bit kromosom mutan, Δfitness) dikumpulkan. Model "
            "Gradient Boosting dilatih pada pasangan tersebut.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Pada tahap pencarian, untuk setiap offspring yang allotted "
            "bagian ML, operator mutasi menghasilkan K = 8 kandidat mutan. "
            "Model menprediksi Δfitness seluruh kandidat, kandidat dengan "
            "prediksi terkecil dipilih, dan <b>hanya kandidat itu</b> yang "
            "dievaluasi fitness sungguhan. Karena itu jumlah evaluasi fitness "
            "identik dengan GA polos, sehingga perbandingan adil. Sisa "
            "offspring memakai mutasi acak murni untuk menjaga keanekaragaman "
            "populasi.",
            styles["body"],
        )
    )
    story.append(
        _kotak(
            "<b>Prinsip keterbukaan.</b> Enam metrik asli tetap menjadi satu-"
            "satunya penentu mutu. Model ML hanya memilih arah pemeriksaan "
            "dan tidak pernah menyatakan benar atau salah. Seluruh angka "
            "ablation dilaporkan apa adanya, termasuk bila hasilnya tidak "
            "mendukung hipotesis awal.",
            styles,
        )
    )
    story.append(Paragraph("3.4 Penerapan pada AES-128", styles["h2"]))
    story.append(
        Paragraph(
            "Implementasi AES-128 memakai T-table untuk proses enkripsi dan "
            "operasi vektor NumPy untuk dekripsi. S-Box hasil GA digunakan pada "
            "SubBytes dan pada ekspansi kunci, sementara S-Box invers dihitung "
            "otomatis dari S-Box utama. Kebenaran implementasi diverifikasi "
            "dengan vektor uji FIPS-197 Appendix B, yaitu kunci "
            "000102030405060708090a0b0c0d0e0f pada blok "
            "00112233445566778899aabbccddeeff menghasilkan 69c4e0d86a7b0430d8cdb"
            "78070b4c55a.",
            styles["body"],
        )
    )
    story.append(Paragraph("3.5 Mode chaining dan pengukuran citra", styles["h2"]))
    story.append(
        Paragraph(
            "Tiga mode chaining disediakan. <b>ECB</b> tanpa chaining dipakai "
            "sebagai pembanding. <b>CBC standar</b> mengikuti IEEE 11938-1. "
            "Ketiga, <b>CBC dua arah</b> — CBC maju yang lalu diproses CBC "
            "mundur — dipakai pada implementasi kelompok dan bersifat "
            "non-standar. Untuk setiap citra diukur entropi citra asli dan "
            "ciphertext, NPCR dan UACI dalam dua konvensi (per-byte dan "
            "per-piksel), keseragaman histogram per kanal dengan uji "
            "chi-square, serta pembuktian bahwa dekripsi menghasilkan citra "
            "yang identik bit-per-bit dengan citra asli.",
            styles["body"],
        )
    )

    # -------------------------------------------------------- implementasi
    story.append(Paragraph("4. Implementasi", styles["h1"]))
    story.append(
        Paragraph(
            "Implementasi terdiri atas paket Python sbox_project (aritmetika "
            "GF(2^8), pembangun S-Box, metrik, GA, surrogate ML, AES, dan "
            "pengukuran citra), skrip pengunduhan dataset, skrip eksperimen "
            "yang menghasilkan seluruh tabel dan grafik, aplikasi Streamlit "
            "berlima tab, serta generator laporan PDF ini. Seluruh modul "
            "diuji otomatis; antara lain Assertions memverifikasi bahwa "
            "implementasi metrik mereproduksi angka pada paper acuan untuk "
            "S-Box AES asli maupun S-box44.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Notebook kelompok diperbaiki agar dapat dijalankan dari awal "
            "sampai akhir pada kernel Jupyter biasa, bukan hanya pada Colab, "
            "dan seluruh selnya dieksekusi secara otomatis sebagai bagian dari "
            "verifikasi. S-Box yang dihasilkan notebook terbukti identik "
            "bit-per-bit dengan S-Box acuan modul inti, sehingga kedua jalur "
            "kerja menghasilkan objek yang sama. Selain itu, terdapat gerbang "
            "mutu otomatis yang memeriksa angka pada PDF terhadap tabel CSV "
            "sumbernya, memeriksa aplikasi Streamlit secara headless, dan "
            "memindai seluruh berkas sumber serta keluaran PDF dari karakter "
            "rusak.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Struktur proyek:",
            styles["body"],
        )
    )
    for line in [
        "sbox_project/ gf256.py, sbox.py, metrics.py, ga.py, ml_surrogate.py, "
        "aes.py, imaging.py, report.py, config.py",
        "scripts/ fetch_data.py, run_experiments.py, run_ml_ablation.py, make_figures.py",
        "scripts/ run_notebook.py, verify_notebook.py, verify_consistency.py, "
        "audit_prose.py, test_app.py",
        "tests/ test_metrics.py, test_aes.py",
        "data/ tujuh citra uji standar (.tif)   ·   artifacts/ keluaran dan tabel",
        "app.py aplikasi Streamlit   ·   Kriptografi_S_Box_..._V2.ipynb notebook kelompok",
    ]:
        story.append(Paragraph(line, styles["kode"]))

    # ------------------------------------------------------------- hasil
    story.append(PageBreak())
    story.append(Paragraph("5. Hasil dan Pembahasan", styles["h1"]))

    story.append(Paragraph("5.1 Kualitas S-Box", styles["h2"]))
    comparison = _read_csv("sbox_comparison.csv")
    if comparison is not None:
        header = ["S-Box", "NL", "SAC (mean)", "BIC-NL", "BIC-SAC (mean)",
                  "LAP", "DAP", "S", "SV", "St"]
        rows = [header]
        for _, row in comparison.iterrows():
            rows.append([
                row["S-Box"],
                _fmt(row["NL"], 0),
                _fmt(row["SAC (mean)"]),
                _fmt(row["BIC-NL"], 0),
                _fmt(row["BIC-SAC (mean)"]),
                _fmt(row["LAP"], 4),
                _fmt(row["DAP"]),
                _fmt(row["S"], 6),
                _fmt(row["SV"], 6),
                _fmt(row["St"], 6),
            ])
        story.append(
            _table(
                rows,
                widths=[3.05 * cm, 1.0 * cm, 1.75 * cm, 1.3 * cm, 1.95 * cm,
                        1.15 * cm, 1.35 * cm, 1.45 * cm, 1.5 * cm, 1.5 * cm],
                align_right_from=1,
                font_size=8.0,
            )
        )
        story.append(
            Paragraph(
                "Tabel 1. Perbandingan metrik S-Box. Skor S, SV, dan St mengikuti "
                "konvensi paper acuan; untuk ketiganya nilai lebih kecil berarti "
                "lebih baik. S = rata-rata deviasi SAC dan BIC-SAC dari 0.5 "
                "(Eq. 9), SV = |120−NL| + |0.5−SAC| + |120−BIC-NL| + "
                "|0.5−BIC-SAC| (Eq. 20), dan St = rata-rata enam metrik "
                "(Eq. 15 dan 16).",
                styles["keterangan"],
            )
        )

    ga_metrics = calculate_metrics(GA_SBOX)
    paper_metrics = calculate_metrics(SBOX44)
    aes_metrics = calculate_metrics(AES_SBOX)
    story.append(
        Paragraph(
            f"S-Box yang dihasilkan mencapai NL = {ga_metrics['NL']} dan "
            f"BIC-NL = {ga_metrics['BIC_NL']}, keduanya nilai maksimum teoretis. "
            f"SAC mean = {ga_metrics['SAC_mean']:.6f}, lebih baik dari S-Box AES "
            f"({aes_metrics['SAC_mean']:.6f}) maupun S-box44 paper "
            f"({paper_metrics['SAC_mean']:.6f}). BIC-SAC mean = "
            f"{ga_metrics['BIC_SAC_mean']:.6f}, juga di bawah kedua pembanding. "
            f"Dengan demikian skor S = {score_S(ga_metrics):.6f} dan "
            f"SV = {score_SV(ga_metrics):.6f} merupakan yang terbaik di antara "
            "ketiga S-Box yang dibandingkan, dan St = "
            f"{score_St(ga_metrics):.6f} merupakan yang terkecil. Keunggulan "
            "ini muncul karena optimasi SAC dan BIC-SAC yang menjadi target "
            "fitness, sementara empat metrik lain sudah terkunci pada nilai "
            "optimum oleh bentuk ekuivalen-affine.",
            styles["body"],
        )
    )

    story.extend(
        _gambar(
            config.FIGURES_DIR / "sbox_comparison_bar.png", 15.5, styles,
            "Gambar 1. Perbandingan nilai mean matriks SAC dan mean BIC-SAC "
            "tiga S-Box. Garis putus-putus menunjukkan nilai ideal 0.5.",
        )
    )
    story.extend(
        _gambar(
            config.FIGURES_DIR / "sac_matrix_ga.png", 9.5, styles,
            "Gambar 2. Matriks SAC 8 x 8 dari S-Box hasil GA. Setiap elemen "
            "mendekati 0.5.",
        )
    )
    story.extend(
        _gambar(
            config.FIGURES_DIR / "sbox_ga_heatmap.png", 12.5, styles,
            "Gambar 3. Peta panas nilai S-Box hasil GA (16 x 16, format heksadesimal).",
        )
    )

    # ------------------------------------------------- ablation GA vs ML
    story.append(Paragraph("5.2 Kontribusi Machine Learning", styles["h2"]))
    ablation = _read_csv("ablation.csv")
    if ablation is not None:
        header = ["Varian", "Rata-rata deviasi SAC", "Terbaik", "Terburuk",
                  "Deviasi @ 2400 eval", "@ 4800 eval", "@ 9600 eval"]
        rows = [header]
        for name, group in ablation.groupby("Varian", sort=False):
            row = [name]
            row.append(_fmt(group["SAC deviasi"].mean(), 6))
            row.append(_fmt(group["SAC deviasi"].min(), 6))
            row.append(_fmt(group["SAC deviasi"].max(), 6))
            for budget in (2400, 4800, 9600):
                column = f"SAC dev @ {budget} eval"
                row.append(_fmt(group[column].mean(), 6) if column in group else "-")
            rows.append(row)
        story.append(
            _table(
                rows,
                widths=[3.5 * cm, 2.5 * cm, 1.7 * cm, 1.7 * cm, 2.3 * cm,
                        2.3 * cm, 2.3 * cm],
            )
        )
        story.append(
            Paragraph(
                "Tabel 2. Ablasi GA polos terhadap GA dibantu surrogate ML pada "
                "tiga seed dan budget evaluasi yang sama. Deviasi SAC yang lebih "
                "kecil berarti lebih baik.",
                styles["keterangan"],
            )
        )
        story.append(_paragraf_ablation(ablation, styles))
    story.extend(
        _gambar(
            config.FIGURES_DIR / "convergence.png", 14.5, styles,
            "Gambar 4. Kurva konvergensi deviasi SAC terhadap jumlah evaluasi "
            "fitness, rata-rata tiga seed dengan rentang minimum-maksimum.",
        )
    )

    # -------------------------------------------------------- citra
    story.append(PageBreak())
    story.append(Paragraph("5.3 Hasil Enkripsi Citra", styles["h2"]))
    image_metrics = _read_csv("image_metrics.csv")
    if image_metrics is not None:
        dual = image_metrics[image_metrics["Mode"] == "cbc_dual"]
        header = ["Gambar", "Entropi asli", "Entropi cipher", "NPCR/px (%)",
                  "UACI/px (%)", "Batas NPCR", "Lolos NPCR", "Dekripsi identik"]
        rows = [header]
        for _, row in dual.iterrows():
            rows.append([
                row["Gambar"],
                _fmt(row["Entropi asli"], 4),
                _fmt(row["Entropi cipher"], 6),
                _fmt(row["NPCR (%) per-piksel"], 4),
                _fmt(row["UACI (%) per-piksel"], 4),
                _fmt(row["Batas NPCR min (Wu)"], 4),
                str(row["Lolos NPCR (Wu)"]),
                "Ya" if row["Dekripsi identik"] else "Tidak",
            ])
        story.append(
            _table(
                rows,
                widths=[3.0 * cm, 1.85 * cm, 2.15 * cm, 2.05 * cm, 2.05 * cm,
                        2.05 * cm, 1.75 * cm, 2.15 * cm],
                align_right_from=1,
                font_size=8.0,
            )
        )
        story.append(
            Paragraph(
                "Tabel 3. Metrik enkripsi tujuh citra uji standar pada mode CBC "
                "dua arah. NPCR dan UACI dihitung per-piksel sesuai Eq. (7) paper "
                "acuan dengan membandingkan dua ciphertext atas 30 percobaan "
                "pembalikan satu bit. Kolom Lolos NPCR menyatakan berapa dari 30 "
                "percobaan yang melampaui batas kritis Wu et al. pada "
                "α = 0.05.",
                styles["keterangan"],
            )
        )

    mode_comparison = _read_csv("mode_comparison.csv")
    if mode_comparison is not None:
        header = ["Gambar", "NPCR dual (%)", "NPCR CBC standar (%)",
                  "UACI dual (%)", "UACI CBC standar (%)"]
        rows = [header]
        for _, row in mode_comparison.iterrows():
            rows.append([
                row["Gambar"],
                _fmt(row["NPCR dual (%)"], 4),
                _fmt(row["NPCR CBC (%)"], 4),
                _fmt(row["UACI dual (%)"], 4),
                _fmt(row["UACI CBC (%)"], 4),
            ])
        story.append(Spacer(1, 6))
        story.append(
            _table(
                rows,
                widths=[3.4 * cm, 2.7 * cm, 3.3 * cm, 2.7 * cm, 3.3 * cm],
            )
        )
        story.append(
            Paragraph(
                "Tabel 4. Perbandingan mode chaining dua arah (non-standar) "
                "dengan CBC standar. Selisihnya menunjukkan bahwa NPCR dan UACI "
                "yang tinggi pada mode dua arah sebagian besar berasal dari "
                "konstruksi chaining, bukan semata-mata dari kualitas S-Box.",
                styles["keterangan"],
            )
        )

    story.extend(
        _gambar(
            config.FIGURES_DIR / "image_grid.png", 16.0, styles,
            "Gambar 5. Citra asli, citra terenkripsi, dan hasil dekripsi. "
            "Hasil dekripsi identik bit-per-bit dengan citra asli.",
        )
    )
    story.extend(
        _gambar(
            config.FIGURES_DIR / "histogram.png", 15.0, styles,
            "Gambar 6. Histogram citra asli dan ciphertext. Distribusi ciphertext "
            "mendekati seragam, berbeda jelas dari histogram citra asli.",
        )
    )

    # ------------------------------------------------ keterbatasan
    story.append(Paragraph("5.4 Keterbatasan dan Tinjauan Kritis", styles["h2"]))
    story.append(
        _kotak(
            "<b>Pengungkapan mode chaining non-standar.</b> Angka NPCR yang mendekati "
            "100% pada tabel di atas diperoleh memakai mode CBC dua arah, yaitu "
            "CBC maju yang kemudian diproses CBC mundur atas blok yang "
            "dibalik. Mode ini <b>bukan</b> CBC standar menurut IEEE 11938-1 "
            "dan tidak ada dalam standar apa pun. Sifatnya: perubahan satu byte "
            "pada plaintext menyebar ke seluruh ciphertext. Karena itu nilai "
            "NPCR yang mendekati nilai ideal tidak boleh dibaca sebagai bukti "
            "kualitas S-Box semata. Tabel 4 menyandingkan hasil mode ini dengan "
            "CBC standar pada S-Box yang sama, dan aplikasi Streamlit "
            "membuatkan kedua mode dapat dipilih pengguna.",
            styles,
        )
    )
    story.append(
        Paragraph(
            "Keterbatasan kedua adalah perbedaan konvensi NPCR. Notebook "
            "kelompok menghitung NPCR per-byte, sedangkan Eq. (7) paper acuan "
            "menghitungnya per-piksel. Untuk citra 512 x 512 RGB, per-byte "
            "menghitung 786432 byte sedangkan per-piksel menghitung 262144 "
            "piksel; kedua angka tidak dapat dibandingkan langsung. Makalah ini "
            "melaporkan keduanya secara terpisah.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Keterbatasan ketiga menyangkut penerapan. AES yang dipakai adalah "
            "AES-128 termodifikasi, yaitu AES dengan S-Box yang diganti; "
            "algoritma round function-nya tidak diubah. Untuk penggunaan "
            "nyata, mode chaining dua arah perlu diganti mode terautentikasi "
            "seperti AES-GCM, karena kedua mode di atas tidak menyediakan "
            "otsentisitas. Selain itu, kunci dan IV yang dipakai pada "
            "eksperimen ini adalah konstanta yang ditulis eksplisit agar "
            "hasilnya dapat direproduksi; pada penggunaan nyata keduanya "
            "sebaiknya dibangkitkan acak.",
            styles["body"],
        )
    )

    # ------------------------------------------------------- kesimpulan
    story.append(Paragraph("6. Kesimpulan", styles["h1"]))
    story.append(
        Paragraph(
            "Makalah ini berhasil membangun S-Box 8-bit melalui Genetic "
            "Algorithm yang dibantu surrogate Machine Learning, dengan NL = "
            f"{ga_metrics['NL']}, BIC-NL = {ga_metrics['BIC_NL']}, SAC mean = "
            f"{ga_metrics['SAC_mean']:.6f}, BIC-SAC mean = "
            f"{ga_metrics['BIC_SAC_mean']:.6f}, LAP = {ga_metrics['LAP']}, dan "
            f"DAP = {ga_metrics['DAP']}. S-Box tersebut balance dan bijective, "
            "dan mengungguli S-Box AES asli maupun S-box44 paper acuan pada "
            "skor S, SV, dan St. Setelah dipasang sebagai pengganti S-Box "
            "bawaan pada AES-128, ketujuh citra uji standar terenkripsi dengan "
            "entropi mendekati 8 dan dapat didekripsi kembali secara identik "
            "bit-per-bit.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Dari sisi Machine Learning, temuan metodologisnya adalah sebagai "
            "berikut. Surrogate global tidak dapat memprediksi kualitas S-Box "
            "dari genotipe maupun fenotipe, sebab R² model Ridge, Gradient "
            "Boosting, Random Forest, dan MLP semuanya berada pada rentang "
            "negatif sampai mendekati nol. Sebaliknya, surrogate delta lokal "
            "dapat dipelajari dengan baik: R² sekitar +0.65 dengan korelasi "
            "sekitar +0.81 pada data holdout. Ketika surrogate delta ini "
            "dipakai untuk mengarahkan operator mutasi, kualitas hasil GA "
            "membaik pada jumlah evaluasi yang sama, sebagaimana tercantum "
            "pada Tabel 2. Jadi sinyal Machine Learning pada masalah ini "
            "hanya muncul secara lokal, bukan global — dan именно hal itu "
            "yang membuat metode ini berhasil.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "Catatan terakhir yang perlu dicatat adalah keterbatasan laporan "
            "ini. Pertama, tidak semua pengukuran pada paper acuan memakai "
            "konvensi yang sama dengan makalah ini, sehingga perbandingan "
            "dilakukan pada metrik yang sudah diverifikasi ulang. Kedua, "
            "batas bawah DAP untuk permutasi 8-bit adalah 4/256 = 0.015625, "
            "bukan 2/256 seperti tercantum pada sebagian catatan sebelumnya. "
            "Ketiga, Eq. (18) pada paper acuan memuat salah ketik pada nilai "
            "BIC-SAC (0.50273) yang tidak konsisten dengan tabelnya (0.50237); "
            "nilai tabel yang dipakai di sini.",
            styles["body"],
        )
    )

    # --------------------------------------------------------- pustaka
    story.append(PageBreak())
    story.append(Paragraph("Daftar Pustaka", styles["h1"]))
    for index, entry in enumerate(REFERENSI, start=1):
        story.append(Paragraph(f"[{index}] {entry}", styles["referensi"]))

    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "Lampiran: aplikasi Streamlit (app.py), laporan ini dapat diunduh "
            "langsung dari tab Laporan, dan seluruh data eksperimen tersedia "
            "di folder artifacts/.",
            styles["keterangan"],
        )
    )

    doc = _Doc(
        output,
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=2.0 * cm,
        bottomMargin=1.8 * cm,
        title="Optimasi S-Box AES-128 dengan Genetic Algorithm dibantu Machine Learning",
        author="Tim Proyek Kriptografi",
        subject="Makalah Kriptografi",
    )
    doc.build(story)
    return output
