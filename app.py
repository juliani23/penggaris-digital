from pathlib import Path
from io import BytesIO
import base64
import hashlib
import math
import re

import cv2
import numpy as np
import streamlit as st
from PIL import Image


# ================================================================
# PENGGARIS DIGITAL — METODE FINAL
# Konfigurasi terpilih dari notebook: "Ablasi 2 - Tanpa Morfologi"
# CLAHE aktif | Adaptive Thresholding | minAreaRect
# Bagian pemrosesan citra di bawah TIDAK diubah dari versi sebelumnya;
# yang berubah hanya tampilan (CSS, tata letak, tab hasil uji).
# ================================================================
COIN_DIAMETER_DEFAULT_MM = 24.1

CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
GAUSSIAN_KERNEL = (9, 9)
ADAPTIVE_BLOCK_SIZE = 101
ADAPTIVE_C = 11

MIN_CONTOUR_AREA = 100


# -------------------------- IMAGE PIPELINE --------------------------
def contour_circularity(contour):
    """Circularity = 4πA/P²; digunakan sebagai salah satu filter kandidat koin."""
    perimeter = cv2.arcLength(contour, True)
    area = cv2.contourArea(contour)
    if perimeter <= 0:
        return 0.0
    return float(4 * np.pi * area / (perimeter ** 2))


def make_binary_mask(gray):
    """Grayscale -> CLAHE -> Gaussian Blur -> Adaptive Thresholding (tanpa morfologi)."""
    clahe = cv2.createCLAHE(
        clipLimit=CLAHE_CLIP_LIMIT,
        tileGridSize=CLAHE_TILE_GRID
    )
    enhanced = clahe.apply(gray)

    blurred = cv2.GaussianBlur(enhanced, GAUSSIAN_KERNEL, 0)

    block_size = min(ADAPTIVE_BLOCK_SIZE, min(gray.shape[:2]))
    if block_size % 2 == 0:
        block_size -= 1
    if block_size < 3:
        raise ValueError("Resolusi foto terlalu kecil untuk Adaptive Thresholding.")

    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        ADAPTIVE_C
    )
    return binary, enhanced


def get_external_contours(binary):
    """Mengambil kontur eksternal dan mengabaikan kontur yang terlalu kecil."""
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return [c for c in contours if cv2.contourArea(c) >= MIN_CONTOUR_AREA]


def detect_and_measure(image_bgr, coin_diameter_mm=COIN_DIAMETER_DEFAULT_MM):
    """
    Implementasi metode final pada satu foto.
    Deteksi koin: radius relatif, circularity, fill ratio, pemeriksaan posisi
    terhadap kontur yang lebih besar. Pengukuran objek: minAreaRect.
    """
    if image_bgr is None:
        return {"success": False, "reason": "Foto tidak dapat dibaca."}

    image = image_bgr.copy()
    image_h, image_w = image.shape[:2]
    min_dim = min(image_h, image_w)

    # Tahap 1 — prapemrosesan dan segmentasi.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    binary, enhanced = make_binary_mask(gray)
    contours = get_external_contours(binary)

    if len(contours) < 2:
        return {
            "success": False,
            "reason": f"Kontur valid kurang dari dua ({len(contours)}).",
            "binary": binary,
            "enhanced": enhanced
        }

    # Tahap 2 — kandidat koin berdasarkan karakteristik geometris.
    candidate_records = []
    min_coin_radius = max(8.0, 0.012 * min_dim)
    max_coin_radius = 0.12 * min_dim

    for idx, contour in enumerate(contours):
        area = float(cv2.contourArea(contour))
        circularity = contour_circularity(contour)
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        circle_area = np.pi * (radius ** 2) if radius > 0 else 0.0
        fill_ratio = area / circle_area if circle_area > 0 else 0.0
        radius_ratio = radius / min_dim

        if (
            min_coin_radius <= radius <= max_coin_radius
            and circularity >= 0.42
            and fill_ratio >= 0.48
        ):
            candidate_records.append({
                "index": idx,
                "contour": contour,
                "center": (float(cx), float(cy)),
                "radius": float(radius),
                "area": area,
                "circularity": float(circularity),
                "fill_ratio": float(fill_ratio),
                "radius_ratio": float(radius_ratio)
            })

    if not candidate_records:
        return {
            "success": False,
            "reason": (
                "Koin tidak ditemukan. Pastikan koin terlihat utuh, "
                "tidak tertutup, dan memiliki kontras yang cukup."
            ),
            "binary": binary,
            "enhanced": enhanced
        }

    # Tahap 3 — singkirkan kandidat yang berada di dalam kontur benda lebih besar.
    external_candidates = []
    for candidate in candidate_records:
        cx, cy = candidate["center"]
        is_inside_larger_contour = False

        for other in contours:
            other_area = cv2.contourArea(other)
            if other_area <= candidate["area"] * 4:
                continue

            point_position = cv2.pointPolygonTest(
                other, (float(cx), float(cy)), False
            )
            if point_position >= 0:
                is_inside_larger_contour = True
                break

        if not is_inside_larger_contour:
            external_candidates.append(candidate)

    pool = external_candidates if external_candidates else candidate_records

    # Tahap 4 — prioritaskan ukuran kandidat, lalu circularity dan fill ratio.
    pool = sorted(
        pool,
        key=lambda c: (
            c["radius"]
            * (0.65 + 0.35 * c["circularity"])
            * (0.75 + 0.25 * c["fill_ratio"])
        ),
        reverse=True
    )

    coin = pool[0]
    coin_contour = coin["contour"]
    coin_center = coin["center"]
    coin_radius = coin["radius"]

    # Tahap 5 — pilih kontur objek selain kontur koin.
    object_candidates = []
    for contour in contours:
        if contour is coin_contour or np.array_equal(contour, coin_contour):
            continue

        area = cv2.contourArea(contour)
        if area < MIN_CONTOUR_AREA:
            continue
        if area < coin["area"] * 0.08:
            continue

        object_candidates.append(contour)

    if not object_candidates:
        return {
            "success": False,
            "reason": "Benda yang diukur tidak ditemukan setelah kontur koin dipisahkan.",
            "binary": binary,
            "enhanced": enhanced
        }

    object_contour = max(object_candidates, key=cv2.contourArea)
    object_area = float(cv2.contourArea(object_contour))

    if object_area <= coin["area"] * 0.12:
        return {
            "success": False,
            "reason": (
                "Kontur benda terlalu kecil dibanding koin. "
                "Periksa kembali foto dan hasil segmentasi."
            ),
            "binary": binary,
            "enhanced": enhanced
        }

    # Tahap 6 — kalibrasi piksel ke milimeter dari diameter koin.
    coin_diameter_px = 2.0 * coin_radius
    if coin_diameter_px <= 0:
        return {
            "success": False,
            "reason": "Diameter koin dalam piksel tidak valid.",
            "binary": binary,
            "enhanced": enhanced
        }

    mm_per_pixel = float(coin_diameter_mm / coin_diameter_px)

    # Tahap 7 — sisi terpanjang dengan minAreaRect.
    rect = cv2.minAreaRect(object_contour)
    width_px, height_px = rect[1]
    length_px = float(max(width_px, height_px))
    box = cv2.boxPoints(rect).astype(np.int32)
    length_est_mm = float(length_px * mm_per_pixel)

    # Tahap 8 — visualisasi hasil deteksi (warna sama dengan notebook).
    annotated = image.copy()
    cv2.drawContours(annotated, [coin_contour], -1, (0, 255, 0), 2)    # hijau: koin
    cv2.drawContours(annotated, [object_contour], -1, (0, 0, 255), 2)  # merah: benda
    cv2.drawContours(annotated, [box], -1, (255, 0, 0), 2)             # biru: kotak ukur
    cv2.circle(
        annotated,
        (int(round(coin_center[0])), int(round(coin_center[1]))),
        int(round(coin_radius)),
        (0, 255, 0),
        2
    )

    text_x = max(5, int(np.min(box[:, 0])))
    text_y = max(25, int(np.min(box[:, 1])) - 8)
    cv2.putText(
        annotated,
        f"{length_est_mm:.1f} mm",
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2,
        cv2.LINE_AA
    )

    return {
        "success": True,
        "length_mm": length_est_mm,
        "length_cm": length_est_mm / 10.0,
        "coin_circularity": float(coin["circularity"]),
        "coin_fill_ratio": float(coin["fill_ratio"]),
        "coin_diameter_px": float(coin_diameter_px),
        "mm_per_pixel": mm_per_pixel,
        "length_px": length_px,
        "annotated": annotated,
        "binary": binary,
        "enhanced": enhanced
    }


# ------------------------------ DATA HASIL UJI ------------------------------
# Disalin dari output notebook final (konfigurasi "Ablasi 2 - Tanpa Morfologi",
# 30 foto). Nilai: (nama file, terdeteksi, panjang sebenarnya mm, estimasi mm).
PHOTO_RESULTS = [
    ("01_calculator.jpg", True, 157, 161.2),
    ("02_compact-powder-sponge.jpg", True, 53, 60.0),
    ("03_ladaku.jpg", True, 90, 94.2),
    ("04_pen-tablet.jpg", True, 226, 230.9),
    ("05_smartphone.jpg", True, 160, 167.1),
    ("06_wet-wipes.jpg", True, 140, 134.3),
    ("07_jam-tangan.jpeg", True, 205, 201.0),
    ("08_gunting-kuku.jpeg", False, 77, None),
    ("09_lipstick.jpeg", True, 110, 114.2),
    ("10_brush.jpeg", True, 150, 149.2),
    ("11_pensil-alis.jpeg", True, 142, 142.9),
    ("12_keyboard-brush.jpeg", True, 122, 129.9),
    ("13_buku.jpg", True, 125, 137.0),
    ("14_cottonbuds.jpg", True, 73, 70.1),
    ("15_freshcare.jpg", True, 135, 132.6),
    ("16_lemstick.jpg", False, 80, None),
    ("17_proclin.jpg", True, 123, 121.8),
    ("18_sisir.jpg", True, 173, 277.0),
    ("19_Eyeshadow.JPG", True, 88, 89.5),
    ("20_Kartu-Anggota.JPG", True, 86, 83.1),
    ("21_Pengikis-Kuku.JPG", True, 94, 98.0),
    ("22_Tropicana-Slim.JPG", True, 75, 73.9),
    ("23_Tutup-besar.JPG", True, 58, 60.2),
    ("24_Tutup-kecil.JPG", True, 37, 37.6),
    ("25_baterai.jpg", False, 45, None),
    ("26_kamera.jpg", True, 85, 98.9),
    ("27_korek_api.jpg", True, 65, 65.0),
    ("28_pembersih_laptop.jpg", True, 120, 139.7),
    ("29_powerbank.jpg", True, 145, 155.6),
    ("30_sikat_baju.jpg", True, 105, 51.8),
]

# Skenario ablasi: (nama, terdeteksi, MAE semua, MAPE semua, MAE 17 foto sama, MAPE 17 foto sama)
ABLATION = [
    ("Metode utama awal", 25, 25.710, 45.913, 8.306, 7.197, False),
    ("Tanpa CLAHE", 21, 28.700, 24.201, 32.955, 27.514, False),
    ("Tanpa morfologi", 27, 10.487, 8.450, 9.410, 6.693, True),
    ("Otsu sebagai pengganti adaptive", 25, 17.953, 24.178, 12.794, 18.263, False),
    ("Bounding rect sebagai pengganti minAreaRect", 25, 25.790, 46.037, 8.362, 7.268, False),
]


# ------------------------------ HELPER TAMPILAN ------------------------------
def fmt(value, digits=1):
    """Format angka gaya Indonesia: koma sebagai pemisah desimal."""
    return f"{value:.{digits}f}".replace(".", ",")


def html(markup):
    """Render HTML. Spasi di awal baris dibuang agar tidak dianggap blok kode oleh Markdown."""
    cleaned = re.sub(r"^[ \t]+", "", markup, flags=re.M)
    cleaned = re.sub(r"\n\s*\n", "\n", cleaned)
    st.markdown(cleaned, unsafe_allow_html=True)


def image_tag(image_rgb, caption="", max_side=1600):
    """Gambar sebagai <img> base64 agar lebar mengikuti kolom di semua versi Streamlit."""
    h, w = image_rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        image_rgb = cv2.resize(
            image_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    )
    data = base64.b64encode(buf.tobytes()).decode("ascii")
    cap = f'<figcaption>{caption}</figcaption>' if caption else ""
    return f'<figure class="photo"><img src="data:image/jpeg;base64,{data}" alt="{caption}">{cap}</figure>'


def gray_tag(gray, caption=""):
    return image_tag(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB), caption, max_side=900)


def ruler_html(length_mm):
    """Penggaris bergaris skala dengan batang hijau sepanjang hasil pengukuran."""
    span_cm = max(5, int(math.ceil(length_mm / 10.0 + 0.3)))
    label_step = 1 if span_cm <= 20 else (2 if span_cm <= 40 else 5)
    show_mm = span_cm <= 20
    pct = min(100.0, length_mm / (span_cm * 10.0) * 100.0)

    labels = "".join(
        f'<span class="lbl" style="left:{i / span_cm * 100:.3f}%">{i}</span>'
        for i in range(0, span_cm + 1, label_step)
    )
    mm_layer = f'<div class="mm" style="--n:{span_cm * 10}"></div>' if show_mm else ""
    return (
        '<div class="ruler-wrap"><div class="ruler">'
        f'<div class="measure" style="width:{pct:.3f}%"></div>'
        f'<div class="scale">{mm_layer}<div class="cm" style="--n:{span_cm}"></div>{labels}</div>'
        '</div><div class="ruler-unit">skala dalam sentimeter</div></div>'
    )


def error_class(truth, est):
    pct = abs(est - truth) / truth * 100.0
    if pct <= 5:
        return "ok"
    if pct <= 15:
        return "mid"
    return "bad"


def results_table_html():
    evaluated = [r for r in PHOTO_RESULTS if r[1]]
    max_err = max(abs(r[3] - r[2]) for r in evaluated)
    rows = []
    for name, ok, truth, est in PHOTO_RESULTS:
        label = re.sub(r"^\d+_", "", Path(name).stem).replace("-", " ").replace("_", " ")
        if not ok:
            rows.append(
                f'<tr class="fail"><td>{label}</td><td class="n">{truth}</td>'
                f'<td colspan="2" class="miss">koin tidak terdeteksi</td></tr>'
            )
            continue
        diff = est - truth
        width = abs(diff) / max_err * 100.0
        sign = "+" if diff > 0 else "−" if diff < 0 else ""
        cls = error_class(truth, est)
        rows.append(
            f'<tr><td>{label}</td><td class="n">{truth}</td><td class="n">{fmt(est)}</td>'
            f'<td class="gap"><span class="bar {cls}" style="width:{max(width, 1.5):.1f}%"></span>'
            f'<em>{sign}{fmt(abs(diff))}</em></td></tr>'
        )
    return (
        '<table class="tbl"><thead><tr><th>Benda</th><th class="n">Sebenarnya (mm)</th>'
        '<th class="n">Estimasi (mm)</th><th>Selisih (mm)</th></tr></thead><tbody>'
        + "".join(rows) + "</tbody></table>"
    )


def ablation_table_html():
    rows = []
    for name, found, mae, mape, mae_p, mape_p, chosen in ABLATION:
        cls = ' class="chosen"' if chosen else ""
        tag = '<span class="pick">dipakai di aplikasi</span>' if chosen else ""
        rows.append(
            f"<tr{cls}><td>{name}{tag}</td><td class=\"n\">{found} dari 30</td>"
            f'<td class="n">{fmt(mae, 2)}</td><td class="n">{fmt(mape, 2)}</td>'
            f'<td class="n">{fmt(mae_p, 2)}</td><td class="n">{fmt(mape_p, 2)}</td></tr>'
        )
    return (
        '<table class="tbl abl"><thead><tr><th rowspan="2">Skenario</th><th rowspan="2" class="n">Terdeteksi</th>'
        '<th colspan="2" class="n grp">Semua foto yang terdeteksi</th>'
        '<th colspan="2" class="n grp">17 foto yang sama di semua skenario</th></tr>'
        '<tr><th class="n">MAE (mm)</th><th class="n">MAPE (%)</th>'
        '<th class="n">MAE (mm)</th><th class="n">MAPE (%)</th></tr></thead><tbody>'
        + "".join(rows) + "</tbody></table>"
    )


# ------------------------------ STREAMLIT UI ------------------------------
st.set_page_config(
    page_title="Penggaris Digital",
    page_icon="📏",
    layout="wide",
    initial_sidebar_state="auto"
)

# Warna: hijau alas potong (cutting mat) sebagai dasar, kuning kuningan seperti
# koin dan penggaris sebagai penanda, putih kehijauan sebagai kertas.
html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wdth,wght@12..96,75..100,300..800&family=Public+Sans:wght@400;500;600&display=swap');

:root {
    --mat: #1E4B38;
    --mat-deep: #123325;
    --grid: rgba(255,255,255,.085);
    --paper: #EEF2EA;
    --panel: #F9FBF6;
    --sage: #DCE6D4;
    --sage-line: #C9D6BF;
    --ink: #15261D;
    --muted: #5A6C60;
    --brass: #C8962B;
    --brass-light: #EBC15A;
    --ruler: #F0E3B6;
    --brick: #A8402B;
    --leaf: #4F8A5B;
}

html, body, [class*="css"], .stApp {font-family: 'Public Sans', system-ui, sans-serif; color: var(--ink);}
.stApp {background: var(--paper);}
header[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1280px; padding-top: 1.4rem; padding-bottom: 3rem;}
h1, h2, h3, h4 {font-family: 'Bricolage Grotesque', 'Public Sans', sans-serif; color: var(--ink); letter-spacing: -.01em;}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {background: var(--sage); border-right: 1px solid var(--sage-line);}
[data-testid="stSidebar"] .side-title {font-family:'Bricolage Grotesque',sans-serif; font-size:1.35rem; font-weight:700; margin:0 0 .15rem;}
[data-testid="stSidebar"] .side-note {font-size:.86rem; color:var(--muted); line-height:1.55; margin:.2rem 0 .6rem;}
[data-testid="stSidebar"] hr {border-color: var(--sage-line);}

/* ---------- alas hijau (hero) ---------- */
.mat {
    position: relative; overflow: hidden;
    display: flex; align-items: center; justify-content: space-between; gap: 2rem;
    padding: 2.1rem 2.4rem 3.1rem;
    background-color: var(--mat);
    background-image:
        linear-gradient(var(--grid) 1px, transparent 1px),
        linear-gradient(90deg, var(--grid) 1px, transparent 1px);
    background-size: 28px 28px;
    border-radius: 6px; color: #EAF1E4; margin-bottom: 1.5rem;
}
.mat:after {
    content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 18px;
    background-image:
        linear-gradient(90deg, rgba(255,255,255,.5) 1px, transparent 1px),
        linear-gradient(90deg, var(--brass-light) 2px, transparent 2px);
    background-size: 8px 9px, 80px 18px;
    background-repeat: repeat-x; background-position: left bottom;
}
.mat-title {
    font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700;
    font-size: clamp(2.3rem, 5.2vw, 3.9rem); line-height: .98; margin: 0 0 .8rem;
    color: #F5F9EF; font-stretch: 82%; font-variation-settings: "wdth" 82;
    padding: 0;
}
.mat p {margin: 0; max-width: 31rem; font-size: 1.04rem; line-height: 1.6; color: #D3E2CB;}
.demo {display: flex; align-items: flex-end; gap: 1.4rem; flex-shrink: 0;}
.demo-item {display: flex; flex-direction: column; align-items: stretch; gap: .35rem;}
.demo-item .thing {align-self: center;}
.coin {display:block; width: 62px; height: 62px; border-radius: 50%; background: #E3C163; box-shadow: inset 0 0 0 6px #C99C30;}
.slab {display:block; width: 150px; height: 30px; border-radius: 3px; background: #EEF2EA; transform: rotate(-2deg);}
.bracket {height: 9px; border: 2px solid var(--brass-light); border-top: none;}
.bracket.unknown {border-style: dashed; border-top: none;}
.dimval {text-align: center; font-weight: 600; font-size: .95rem; color: var(--brass-light); font-variant-numeric: tabular-nums;}

/* ---------- tab ---------- */
.stTabs [data-baseweb="tab-list"] {gap: 1.6rem; border-bottom: 1px solid var(--sage-line);}
.stTabs [data-baseweb="tab"] {font-family:'Bricolage Grotesque',sans-serif; font-weight: 600; font-size: 1.05rem; padding: .55rem 0; color: var(--muted); background: transparent;}
.stTabs [aria-selected="true"] {color: var(--mat);}
.stTabs [data-baseweb="tab-highlight"] {background-color: var(--brass); height: 3px;}

/* ---------- komponen ---------- */
.h {font-family:'Bricolage Grotesque',sans-serif; font-size: 1.3rem; font-weight: 700; margin: .1rem 0 .15rem;}
.sub {color: var(--muted); font-size: .93rem; margin-bottom: .9rem; line-height: 1.55;}
.sheet {background: var(--panel); border: 1px solid var(--sage-line); border-radius: 4px; padding: 1.1rem 1.3rem;}
.empty {border: 1.5px dashed #AFC3A3; border-radius: 4px; padding: 1.2rem 1.4rem; background: rgba(249,251,246,.6);}
.empty b {font-family:'Bricolage Grotesque',sans-serif; font-size: 1.1rem;}
.tips {list-style: none; padding: 0; margin: .7rem 0 0;}
.tips li {position: relative; padding-left: 1.3rem; margin: .5rem 0; font-size: .94rem; line-height: 1.5;}
.tips li:before {content: ""; position: absolute; left: 0; top: .5em; width: .55rem; height: .55rem; background: var(--leaf); border-radius: 1px;}

figure.photo {margin: 0 0 .5rem;}
figure.photo img {width: 100%; display: block; border: 1px solid var(--sage-line); border-radius: 3px; background: #fff;}
figure.photo figcaption {font-size: .82rem; color: var(--muted); margin-top: .4rem;}

.result {background: var(--panel); border: 1px solid var(--sage-line); border-left: 6px solid var(--mat); border-radius: 3px; padding: 1.1rem 1.4rem 1.2rem;}
.result .lead {color: var(--muted); font-size: .92rem; margin-bottom: .1rem;}
.result .big {font-family:'Bricolage Grotesque',sans-serif; font-weight: 700; font-stretch: 78%; font-variation-settings: "wdth" 78; font-size: clamp(3.4rem, 7vw, 5.2rem); line-height: 1; color: var(--mat); font-variant-numeric: tabular-nums;}
.result .big small {font-size: .38em; font-weight: 600; margin-left: .25rem; color: var(--muted);}
.result .alt {color: var(--muted); font-size: .98rem; margin-top: .25rem;}
.result .alt b {color: var(--ink);}

.ruler-wrap {padding: 0 .9rem; margin-top: 1.25rem;}
.ruler {position: relative;}
.measure {position: relative; height: 12px; background: var(--mat); border-radius: 2px 0 0 2px; margin-bottom: 7px;}
.measure:after {content: ""; position: absolute; right: -2px; top: -6px; bottom: -6px; width: 4px; background: var(--brass);}
.scale {position: relative; height: 56px; background: var(--ruler); border-radius: 2px; box-shadow: inset 0 0 0 1px #D6C48A;}
.scale .mm, .scale .cm {position: absolute; left: 0; right: 0; top: 0; background-image: linear-gradient(90deg, #3A3826 1px, transparent 1px); background-repeat: repeat-x; background-size: calc(100% / var(--n)) 100%;}
.scale .mm {height: 9px;}
.scale .cm {height: 18px;}
.scale:after {content: ""; position: absolute; right: 0; top: 0; width: 1px; height: 18px; background: #3A3826;}
.scale .lbl {position: absolute; top: 24px; transform: translateX(-50%); font-size: .78rem; color: #3A3826; font-variant-numeric: tabular-nums;}
.ruler-unit {text-align: right; font-size: .76rem; color: var(--muted); margin-top: .3rem;}

.legend {display: flex; flex-wrap: wrap; gap: 1rem; font-size: .84rem; color: var(--muted); margin: .2rem 0 .8rem;}
.legend i {display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: .35rem; vertical-align: -1px;}

.facts {display: grid; grid-template-columns: 1fr 1fr; gap: .8rem 1.4rem; margin: .9rem 0 .4rem;}
.facts div {border-top: 2px solid var(--sage-line); padding-top: .4rem;}
.facts span {display: block; font-size: .82rem; color: var(--muted);}
.facts b {font-family:'Bricolage Grotesque',sans-serif; font-size: 1.35rem; font-variant-numeric: tabular-nums;}

.fail-box {border: 1px solid #DDB5A9; border-left: 6px solid var(--brick); background: #FBF3F0; border-radius: 3px; padding: 1rem 1.3rem;}
.fail-box b {font-family:'Bricolage Grotesque',sans-serif; font-size: 1.1rem; color: var(--brick);}
.fail-box p {margin: .35rem 0 0; font-size: .94rem; line-height: 1.55;}

/* ---------- tombol & input ---------- */
div.stButton, div.stDownloadButton, [data-testid="stButton"], [data-testid="stDownloadButton"], [data-testid="stElementContainer"]:has(.stButton), [data-testid="stElementContainer"]:has(.stDownloadButton) {width: 100% !important;}
div.stButton > button, div.stDownloadButton > button, [data-testid="stButton"] > button, [data-testid="stDownloadButton"] > button {width: 100%; border-radius: 3px; min-height: 3rem; font-weight: 600; font-family: 'Public Sans', sans-serif;}
div.stButton > button[kind="primary"], div.stButton > button[data-testid="stBaseButton-primary"] {background: var(--mat); border: 0; border-bottom: 3px solid var(--brass); color: #F3F8EE;}
div.stButton > button[kind="primary"]:hover, div.stButton > button[data-testid="stBaseButton-primary"]:hover {background: var(--mat-deep); color: #fff;}
div.stDownloadButton > button {background: transparent; border: 1.5px solid var(--mat); color: var(--mat);}
div.stDownloadButton > button:hover {background: var(--sage); border-color: var(--mat-deep); color: var(--mat-deep);}
div[data-testid="stFileUploader"] section {border: 1.5px dashed #AFC3A3; border-radius: 4px; background: var(--panel);}
div[data-testid="stNumberInput"] input {font-variant-numeric: tabular-nums;}
details {border-color: var(--sage-line) !important; border-radius: 3px !important; background: var(--panel);}

/* ---------- tabel ---------- */
.tbl {width: 100%; border-collapse: collapse; font-size: .9rem; background: var(--panel); border: 1px solid var(--sage-line);}
.tbl th {text-align: left; font-weight: 600; font-size: .82rem; color: var(--muted); padding: .55rem .7rem; border-bottom: 2px solid var(--sage-line); background: #F1F5EC;}
.tbl td {padding: .45rem .7rem; border-bottom: 1px solid #E4EBDD; vertical-align: middle;}
.tbl .n {text-align: right; font-variant-numeric: tabular-nums;}
.tbl th.grp {text-align: center; border-left: 1px solid var(--sage-line);}
.tbl.abl td:nth-child(4), .tbl.abl td:nth-child(5) {border-left: 1px solid #E4EBDD;}
.tbl tr.chosen td {background: #E5EEDC; font-weight: 600;}
.pick {display: inline-block; margin-left: .55rem; padding: .08rem .5rem; font-size: .74rem; font-weight: 600; color: #fff; background: var(--mat); border-radius: 2px;}
.tbl td.gap {width: 42%; position: relative;}
.tbl td.gap .bar {display: inline-block; height: 9px; border-radius: 1px; vertical-align: middle; margin-right: .5rem;}
.tbl td.gap em {font-style: normal; font-variant-numeric: tabular-nums; font-size: .86rem;}
.bar.ok {background: var(--leaf);} .bar.mid {background: var(--brass);} .bar.bad {background: var(--brick);}
.tbl tr.fail td {color: var(--muted);}
.tbl td.miss {font-style: italic; color: var(--brick);}
.scroll {max-height: 560px; overflow: auto; border-radius: 3px;}

.stats {display: grid; grid-template-columns: repeat(4, 1fr); gap: 1.2rem; margin: .4rem 0 1.5rem;}
.stats div {border-top: 4px solid var(--mat); padding-top: .55rem;}
.stats b {display: block; font-family:'Bricolage Grotesque',sans-serif; font-weight: 700; font-stretch: 80%; font-variation-settings: "wdth" 80; font-size: 2.6rem; line-height: 1.05; color: var(--mat); font-variant-numeric: tabular-nums;}
.stats span {font-size: .88rem; color: var(--muted);}

ol.steps {list-style: none; counter-reset: s; padding: 0; margin: .6rem 0 1rem;}
ol.steps li {counter-increment: s; position: relative; padding: .15rem 0 .85rem 3rem; font-size: .96rem; line-height: 1.6; border-left: 2px solid var(--sage-line); margin-left: 1rem;}
ol.steps li:before {content: counter(s); position: absolute; left: -1.05rem; top: 0; width: 2rem; height: 2rem; border-radius: 50%; background: var(--mat); color: #F3F8EE; font-family:'Bricolage Grotesque',sans-serif; font-weight: 700; text-align: center; line-height: 2rem;}
ol.steps li:last-child {border-left-color: transparent;}
ol.steps b {font-family:'Bricolage Grotesque',sans-serif; font-size: 1.04rem;}
.note {border-left: 4px solid var(--brass); background: #F8F2DD; padding: .8rem 1.1rem; border-radius: 0 3px 3px 0; font-size: .93rem; line-height: 1.6; margin: .8rem 0;}
.foot {color: var(--muted); font-size: .82rem; margin-top: 2rem; border-top: 1px solid var(--sage-line); padding-top: .8rem;}

@media (max-width: 860px) {
    .mat {flex-direction: column; align-items: flex-start; padding: 1.6rem 1.4rem 2.8rem;}
    .demo {transform: scale(.85); transform-origin: left bottom;}
    .stats {grid-template-columns: 1fr 1fr;}
    .block-container {padding-left: 1rem; padding-right: 1rem;}
}
@media (max-width: 520px) {
    .tbl td.gap {width: auto;}
}
</style>
""")

# ------------------------------ SIDEBAR ------------------------------
with st.sidebar:
    html('<div class="side-title">Kalibrasi</div>')
    coin_diameter_mm = st.number_input(
        "Diameter koin (mm)",
        min_value=1.0,
        max_value=100.0,
        value=float(COIN_DIAMETER_DEFAULT_MM),
        step=0.1,
        help="Gunakan diameter koin yang benar-benar dipakai pada foto."
    )
    html("""
    <div class="side-note">Nilai awal 24,1 mm mengikuti notebook. Ukur koin Anda dengan jangka sorong
    bila ada; selisih 0,5 mm pada diameter koin menggeser hasil sekitar 2%.</div>
    """)
    st.divider()
    html("""
    <div class="side-title" style="font-size:1.1rem">Metode yang berjalan</div>
    <div class="side-note">
    CLAHE, Gaussian blur 9×9, adaptive thresholding (blok 101, C = 11), lalu pengukuran
    <code>minAreaRect</code>. Operasi morfologi dimatikan karena pada ablasi terbukti
    mendeteksi lebih banyak foto.
    </div>
    """)

# ------------------------------ HERO ------------------------------
html("""
<div class="mat">
  <div>
    <div class="mat-title">Penggaris Digital</div>
    <p>Ukur panjang benda dari satu foto. Taruh koin Rp1.000 di sampingnya sebagai patokan skala,
    lalu biarkan program membandingkan keduanya.</p>
  </div>
  <div class="demo" aria-hidden="true">
    <div class="demo-item">
      <span class="thing coin"></span>
      <div class="bracket" style="width:62px"></div>
      <div class="dimval">24,1 mm</div>
    </div>
    <div class="demo-item">
      <span class="thing slab"></span>
      <div class="bracket unknown" style="width:150px"></div>
      <div class="dimval">? mm</div>
    </div>
  </div>
</div>
""")

tab_ukur, tab_cara, tab_uji = st.tabs(["Ukur", "Cara kerja", "Hasil uji"])

# ------------------------------ TAB UKUR ------------------------------
with tab_ukur:
    image_bgr = None
    image_hash = None
    uploaded = None

    left, right = st.columns([0.95, 1.05], gap="large")

    with left:
        html('<div class="h">Foto</div><div class="sub">Satu benda dan satu koin Rp1.000 dalam satu foto.</div>')
        uploaded = st.file_uploader(
            "Pilih foto",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            label_visibility="collapsed",
            help="Format yang didukung: JPG, JPEG, PNG, BMP, dan WEBP."
        )

        if uploaded is None:
            html("""
            <div class="empty">
              <b>Belum ada foto</b>
              <ul class="tips">
                <li>Letakkan benda dan koin berdampingan, jangan saling menutupi.</li>
                <li>Pakai alas polos yang warnanya berbeda dari benda, tanpa bayangan tajam.</li>
                <li>Ambil foto dari atas, tegak lurus. Foto miring membuat skala tidak akurat.</li>
                <li>Koin dan benda harus berada di bidang yang sama, misalnya di atas meja.</li>
              </ul>
            </div>
            """)
        else:
            file_data = uploaded.getvalue()
            image_hash = hashlib.md5(file_data).hexdigest()
            image_array = np.frombuffer(file_data, np.uint8)
            image_bgr = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

            if image_bgr is None:
                st.error("File gambar tidak bisa dibaca. Coba simpan ulang sebagai JPG atau PNG.")
            else:
                height, width = image_bgr.shape[:2]
                html(image_tag(
                    cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
                    f"{uploaded.name}: {width} × {height} piksel, {len(file_data) / 1024:.0f} KB"
                ))

    with right:
        html('<div class="h">Hasil</div><div class="sub">Panjang sisi terpanjang benda, dalam milimeter dan sentimeter.</div>')

        if uploaded is None or image_bgr is None:
            html("""
            <div class="empty" style="min-height:230px; display:flex; flex-direction:column; justify-content:center;">
              <b>Hasil muncul di sini</b>
              <div class="sub" style="margin:.4rem 0 0">Unggah foto di sebelah kiri, lalu tekan tombol ukur.</div>
            </div>
            """)
        else:
            if st.button("Ukur benda ini", type="primary"):
                with st.spinner("Menganalisis foto dan menghitung skala..."):
                    try:
                        result = detect_and_measure(image_bgr, float(coin_diameter_mm))
                    except Exception as exc:
                        result = {"success": False, "reason": f"Terjadi kesalahan saat memproses foto: {exc}"}
                    st.session_state["pd_result"] = result
                    st.session_state["pd_image_hash"] = image_hash
                    st.session_state["pd_coin_diameter"] = float(coin_diameter_mm)

            result = st.session_state.get("pd_result")
            same_image = st.session_state.get("pd_image_hash") == image_hash
            same_calibration = st.session_state.get("pd_coin_diameter") == float(coin_diameter_mm)

            if result is not None and same_image and same_calibration:
                if result["success"]:
                    html(f"""
                    <div class="result">
                      <div class="lead">Panjang benda</div>
                      <div class="big">{fmt(result['length_mm'], 1)}<small>mm</small></div>
                      <div class="alt">sama dengan <b>{fmt(result['length_cm'], 2)} cm</b></div>
                      {ruler_html(result['length_mm'])}
                    </div>
                    """)
                    st.write("")
                    html(image_tag(
                        cv2.cvtColor(result["annotated"], cv2.COLOR_BGR2RGB),
                        "Hasil deteksi. Periksa apakah garis hijau benar-benar melingkari koin dan garis merah benda yang dimaksud."
                    ))
                    html("""
                    <div class="legend">
                      <span><i style="background:#00C800"></i>koin acuan</span>
                      <span><i style="background:#E02020"></i>kontur benda</span>
                      <span><i style="background:#2020E0"></i>kotak ukur</span>
                    </div>
                    """)
                    html(f"""
                    <div class="facts">
                      <div><span>Diameter koin di foto</span><b>{fmt(result['coin_diameter_px'], 1)} px</b></div>
                      <div><span>Skala</span><b>{fmt(result['mm_per_pixel'], 4)} mm/px</b></div>
                    </div>
                    """)

                    with st.expander("Detail teknis"):
                        st.write(f"Sisi terpanjang benda: **{fmt(result['length_px'], 2)} piksel**")
                        st.write(f"Circularity kandidat koin: **{fmt(result['coin_circularity'], 3)}**")
                        st.write(f"Fill ratio kandidat koin: **{fmt(result['coin_fill_ratio'], 3)}**")
                        st.caption("Angka ini estimasi dari kontur hasil segmentasi dan diameter koin yang Anda isi.")

                    output_buffer = BytesIO()
                    Image.fromarray(
                        cv2.cvtColor(result["annotated"], cv2.COLOR_BGR2RGB)
                    ).save(output_buffer, format="PNG")
                    st.download_button(
                        "Unduh gambar beranotasi",
                        data=output_buffer.getvalue(),
                        file_name=f"hasil_penggaris_{Path(uploaded.name).stem}.png",
                        mime="image/png"
                    )
                else:
                    html(f"""
                    <div class="fail-box">
                      <b>Pengukuran gagal</b>
                      <p>{result['reason']}</p>
                      <p>Angka panjang sengaja tidak ditampilkan agar Anda tidak memakai hasil yang salah.
                      Coba foto ulang dari atas dengan alas polos, dan pastikan koin terlihat utuh.</p>
                    </div>
                    """)
            elif result is not None:
                html('<div class="note">Foto atau diameter koin berubah. Tekan <b>Ukur benda ini</b> lagi untuk memperbarui hasil.</div>')

    # Tahapan pemrosesan.
    if uploaded is not None and image_bgr is not None:
        st.write("")
        with st.expander("Lihat tahapan pemrosesan citra"):
            current_result = st.session_state.get("pd_result")
            valid_current = (
                current_result is not None
                and st.session_state.get("pd_image_hash") == image_hash
                and st.session_state.get("pd_coin_diameter") == float(coin_diameter_mm)
            )
            if valid_current and "enhanced" in current_result and "binary" in current_result:
                s1, s2 = st.columns(2)
                with s1:
                    html(gray_tag(current_result["enhanced"], "Setelah CLAHE"))
                with s2:
                    html(gray_tag(current_result["binary"], "Setelah adaptive thresholding (tanpa morfologi)"))
            else:
                st.caption("Jalankan pengukuran dulu untuk melihat tahapan ini.")

# ------------------------------ TAB CARA KERJA ------------------------------
with tab_cara:
    c1, c2 = st.columns([1.15, 0.85], gap="large")
    with c1:
        html('<div class="h">Dari foto ke milimeter</div>'
             '<div class="sub">Urutan proses yang sama persis dengan notebook eksperimen.</div>')
        html("""
        <ol class="steps">
          <li><b>Perjelas kontras.</b> Foto diubah ke abu-abu, lalu CLAHE (clip limit 2,0; petak 8×8)
          menyeimbangkan terang-gelap di tiap area agar benda dan koin lebih terpisah dari alas.</li>
          <li><b>Haluskan noise.</b> Gaussian blur 9×9 meredam bintik kecil yang bisa dikira tepi benda.</li>
          <li><b>Pisahkan benda dari alas.</b> Adaptive thresholding Gaussian (blok 101, C = 11) menentukan
          ambang per area, jadi tetap bekerja walau pencahayaan tidak rata.</li>
          <li><b>Cari kontur luar.</b> Kontur dengan luas di bawah 100 piksel dibuang sebagai noise.</li>
          <li><b>Kenali koin.</b> Kandidat harus berjari-jari 1,2% sampai 12% sisi terpendek foto, cukup bulat
          (circularity ≥ 0,42) dan cukup penuh (fill ratio ≥ 0,48). Lingkaran yang berada di dalam benda
          lebih besar, misalnya logo atau lubang, disingkirkan.</li>
          <li><b>Tentukan benda.</b> Kontur terbesar selain koin dianggap benda. Panjangnya diambil dari sisi
          terpanjang kotak <code>minAreaRect</code>, yang ikut miring mengikuti benda.</li>
          <li><b>Hitung skala.</b> Diameter koin yang sudah diketahui dibagi diameter koin di foto
          menghasilkan milimeter per piksel, lalu dikalikan panjang benda dalam piksel.</li>
        </ol>
        """)
        st.latex(r"\text{panjang (mm)} = \text{panjang (px)} \times \frac{\text{diameter koin (mm)}}{\text{diameter koin (px)}}")
    with c2:
        html('<div class="h">Mengapa tanpa morfologi</div>')
        html("""
        <div class="sub">Notebook menguji lima skenario dengan mengubah satu komponen per percobaan.
        Skenario tanpa Opening–Closing mendeteksi 27 dari 30 foto, sedangkan metode awal hanya 25.
        Pada 17 foto yang berhasil di semua skenario, selisih keduanya kecil: MAE metode awal sedikit
        lebih rendah (8,31 mm berbanding 9,41 mm), sementara MAPE konfigurasi terpilih lebih rendah
        (6,69% berbanding 7,20%).</div>
        <div class="note"><b>Mematikan CLAHE</b> adalah perubahan paling merusak: deteksi turun ke 21 foto
        dan MAE pada 17 foto yang sama naik menjadi sekitar 33 mm. Otsu sebagai pengganti adaptive juga lebih buruk
        (MAE 12,79 mm pada 17 foto yang sama).</div>
        """)
        html('<div class="h" style="margin-top:1.2rem">Batasan yang perlu diingat</div>')
        html("""
        <ul class="tips">
          <li>Sistem mengasumsikan <b>satu benda</b> dan <b>satu koin</b>. Benda terbesar selain koin dianggap sasaran.</li>
          <li>Foto miring atau koin dan benda berbeda ketinggian membuat skala meleset.</li>
          <li>Benda yang warnanya menyatu dengan alas bisa gagal dipisahkan.</li>
          <li>Selalu periksa gambar beranotasi sebelum memakai angkanya.</li>
        </ul>
        """)

# ------------------------------ TAB HASIL UJI ------------------------------
with tab_uji:
    html('<div class="h">Seberapa akurat?</div>'
         '<div class="sub">Pengujian pada 30 foto benda dengan panjang sebenarnya yang diukur manual, memakai konfigurasi yang sama dengan aplikasi ini.</div>')
    html("""
    <div class="stats">
      <div><b>27 / 30</b><span>foto berhasil dideteksi (90%)</span></div>
      <div><b>10,49 mm</b><span>MAE, rata-rata selisih mutlak</span></div>
      <div><b>8,45%</b><span>MAPE, rata-rata selisih relatif</span></div>
      <div><b>3</b><span>foto gagal: gunting kuku, lemstick, baterai</span></div>
    </div>
    """)

    html('<div class="h" style="font-size:1.15rem">Perbandingan skenario ablasi</div>'
         '<div class="sub">Setiap skenario mengubah satu komponen dari metode awal. Dua lajur kanan menghitung ulang metrik pada '
         '17 foto yang berhasil di semua skenario, supaya perbandingannya adil.</div>')
    html(ablation_table_html())
    html("""
    <div class="note" style="margin-top:1.1rem"><b>Kesalahan terbesar.</b> Sisir terukur 277,0 mm padahal
    sebenarnya 173 mm (lebih 104 mm), dan sikat baju terukur 51,8 mm padahal 105 mm (kurang 53 mm).
    Dua foto ini menyumbang bagian besar dari MAE 10,49 mm; pada foto lainnya selisih umumnya
    di bawah 15 mm. Penyebabnya perlu dicek lewat gambar beranotasi, kemungkinan kontur koin atau benda
    yang terpilih tidak tepat.</div>
    <div class="note"><b>Catatan metodologi.</b> Parameter dan skenario dipilih setelah melihat
    30 foto yang sama dengan yang dihitung metriknya, jadi angka di atas belum merupakan uji pada data baru.
    Pada foto baru, kinerja bisa sedikit berbeda.</div>
    """)

    html('<div class="h" style="font-size:1.15rem; margin-top:1.6rem">Hasil tiap foto</div>'
         '<div class="sub">Batang hijau: selisih sampai 5% dari panjang sebenarnya. Kuning: 5–15%. Merah: lebih dari 15%. '
         'Tanda + berarti estimasi terlalu panjang, tanda − terlalu pendek.</div>')
    html(f'<div class="scroll">{results_table_html()}</div>')

html("""
<div class="foot">Proyek Pengolahan Citra Digital. Dibangun dengan OpenCV dan Streamlit; penghitungan metrik
(MAE dan MAPE) dilakukan di notebook eksperimen, bukan di aplikasi ini.</div>
""")
