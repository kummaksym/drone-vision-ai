"""Drone Vision AI – Vergleich zweier Bildklassifikatoren.

Version A: eigenes Teachable-Machine-Modell (MobileNetV2, 5 eigene Klassen).
Version B: vortrainiertes EuroSAT-ResNet-50 (10 Landnutzungsklassen, Hugging Face).

Beide Modelle laufen in derselben App, damit sie unter identischen Bedingungen
verglichen werden koennen (gleiches Bild, gleiche Sekunde, gleiche Oberflaeche).
"""

import base64
import csv
import io
import time
import uuid
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st
import timm
import torch
from PIL import Image
from timm.data import create_transform, resolve_model_data_config

st.set_page_config(page_title="Drone Vision AI – Version A/B", page_icon="🛰️", layout="wide")

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
FEEDBACK_DIR = BASE_DIR / "feedback"
FEEDBACK_IMAGES = FEEDBACK_DIR / "images"
for folder in (FEEDBACK_IMAGES,):
    folder.mkdir(parents=True, exist_ok=True)

VERSION_A = "Version A – eigenes Modell (Teachable Machine)"
VERSION_B = "Version B – vortrainiert (EuroSAT ResNet-50)"
BOTH = "Vergleich A + B"

# ---------------------------------------------------------------------------
# Modelldefinitionen
# ---------------------------------------------------------------------------

MODEL_A_PATH = MODELS_DIR / "version_a_mobilenetv2.onnx"
MODEL_A_LABELS = MODELS_DIR / "labels_version_a.txt"
MODEL_B_ID = "hf-hub:cm93/resnet50-eurosat"

# Reihenfolge laut id2label des EuroSAT-Modells auf Hugging Face
LABELS_B = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]
# Deutsche Anzeige-Namen (nur Beschriftung, die Modellausgabe bleibt unveraendert)
LABELS_B_DE = {
    "AnnualCrop": "Ackerland (einjährig)",
    "Forest": "Wald",
    "HerbaceousVegetation": "Gras- / Krautvegetation",
    "Highway": "Autobahn",
    "Industrial": "Industriegebiet",
    "Pasture": "Weide",
    "PermanentCrop": "Dauerkultur",
    "Residential": "Wohngebiet",
    "River": "Fluss",
    "SeaLake": "See / Meer",
}

INPUT_SIZE_A = (224, 224)

# Zuordnung Version A -> EuroSAT-Klasse (Version B). Nur diese Klassen sind im
# Vergleich direkt auswertbar; Version B kennt zehn Klassen, Version A fünf.
ENTSPRECHUNG = {
    "Wald": ("Forest",),
    "Wohngebiet": ("Residential",),
    "Ackerland": ("AnnualCrop",),
    "Industrie": ("Industrial",),
    # EuroSAT trennt Fluesse und Seen; beides gilt fuer "Wasser" als richtig.
    "Wasser": ("River", "SeaLake"),
    # Altbestand des ersten Modells, damit aeltere Bilder weiter bewertbar bleiben:
    "Stadt": ("Residential",),
    "Ölraffinerie": ("Industrial",),
    "Flughafen": ("Highway",),
}


@st.cache_resource(show_spinner="Version A (eigenes Modell) wird geladen …")
def load_model_a():
    """Laedt das selbst trainierte Modell aus der ONNX-Datei.

    ONNX statt TensorFlow/Keras, weil onnxruntime (~20 MB) deutlich kleiner ist
    als TensorFlow (~600 MB) und die Gewichte identisch sind (nachgeprueft:
    maximale Abweichung zur Keras-Ausgabe 8,7e-10).
    """
    if not MODEL_A_PATH.is_file():
        return None, []
    session = ort.InferenceSession(str(MODEL_A_PATH), providers=["CPUExecutionProvider"])
    labels = []
    if MODEL_A_LABELS.is_file():
        for line in MODEL_A_LABELS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                labels.append(line.split(" ", 1)[1].strip() if " " in line else line.strip())
    return session, labels


@st.cache_resource(show_spinner="Version B (EuroSAT ResNet-50) wird von Hugging Face geladen …")
def load_model_b():
    """Laedt das vortrainierte ResNet-50 ueber timm vom Hugging-Face-Hub."""
    model = timm.create_model(MODEL_B_ID, pretrained=True)
    model.eval()
    transform = create_transform(**resolve_model_data_config(model), is_training=False)
    return model, transform


def predict_a(image, session):
    """Vorhersage Version A. Teachable Machine erwartet Pixelwerte von -1 bis 1."""
    resized = image.convert("RGB").resize(INPUT_SIZE_A, Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 127.5 - 1.0
    batch = array[None, ...]
    name = session.get_inputs()[0].name
    logits = session.run(None, {name: batch})[0][0]
    return _softmax(logits)


def predict_b(image, model, transform):
    """Vorhersage Version B. timm-Transform: Resize, Center-Crop, ImageNet-Normierung."""
    tensor = transform(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        return torch.softmax(model(tensor), dim=1)[0].cpu().numpy().astype(np.float32)


def _softmax(values):
    shifted = values - np.max(values)
    exponentiated = np.exp(shifted)
    return (exponentiated / exponentiated.sum()).astype(np.float32)


def top_k(probabilities, labels, k=3):
    order = np.argsort(probabilities)[::-1][:k]
    return [(labels[int(i)], float(probabilities[int(i)])) for i in order]


# ---------------------------------------------------------------------------
# Feedback-Archiv
# ---------------------------------------------------------------------------

FEEDBACK_CSV = FEEDBACK_DIR / "feedback.csv"
FEEDBACK_FIELDS = [
    "id", "timestamp", "model", "image_file",
    "predicted", "correct", "confidence", "hash",
]


def image_hash(image, size=8):
    """dHash: robuster Fingerabdruck, um dasselbe Bild wiederzuerkennen."""
    small = image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(small, dtype=np.int16)
    return np.packbits((pixels[:, 1:] > pixels[:, :-1]).flatten()).tobytes().hex()


def load_feedback():
    if not FEEDBACK_CSV.is_file():
        return []
    with open(FEEDBACK_CSV, encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle)
                if (FEEDBACK_IMAGES / row.get("image_file", "")).is_file()]


def save_feedback(image, model_version, predicted, correct, confidence, source):
    entry_id = uuid.uuid4().hex[:12]
    filename = f"fb_{entry_id}.jpg"
    image.convert("RGB").save(FEEDBACK_IMAGES / filename, quality=92)
    is_new = not FEEDBACK_CSV.is_file()
    with open(FEEDBACK_CSV, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FEEDBACK_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow({
            "id": entry_id,
            "timestamp": str(int(time.time())),
            "model": model_version,
            "image_file": filename,
            "predicted": predicted,
            "correct": correct,
            "confidence": f"{confidence:.3f}",
            "hash": image_hash(image),
        })


def build_zip(rows):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=FEEDBACK_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in FEEDBACK_FIELDS})
        archive.writestr("feedback.csv", text.getvalue())
        for row in rows:
            path = FEEDBACK_IMAGES / row["image_file"]
            if path.is_file():
                archive.write(path, f"images/{row['image_file']}")
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Design (uebernommen aus der Vorversion)
# ---------------------------------------------------------------------------

CAMO_PATH = ASSETS_DIR / "flecktarn.jpg"
BANNER_PATH = ASSETS_DIR / "drone_banner.png"

if CAMO_PATH.is_file():
    encoded = base64.b64encode(CAMO_PATH.read_bytes()).decode("utf-8")
    background = (
        "background-image:linear-gradient(rgba(12,17,11,.78),rgba(12,17,11,.78)),"
        f'url("data:image/jpeg;base64,{encoded}");'
        "background-size:cover;background-position:center;background-attachment:fixed;"
    )
else:
    background = "background-color:#252c22;"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');
:root{{--olive:#89965d;--olive-bright:#bdc98b;--panel:rgba(25,31,23,.96);--text:#eef0e7;--muted:#a8ad9e;--line:#46503b;}}
.stApp{{{background}color:var(--text);font-family:'Inter',sans-serif;}}
.block-container{{max-width:1180px;padding-top:1.5rem;padding-bottom:3rem;}}
h1,h2,h3{{font-family:'Barlow Condensed',sans-serif!important;letter-spacing:.7px;}}
.panel{{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:21px;margin-bottom:16px;box-shadow:0 8px 25px rgba(0,0,0,.25);}}
.panel-title{{font-size:21px;font-weight:700;margin-bottom:12px;color:#f0f2e8;}}
.metric-label{{font-size:11px;color:var(--muted);letter-spacing:1.6px;font-weight:700;}}
.prediction{{font-family:'Barlow Condensed',sans-serif;font-size:32px;color:var(--olive-bright);margin-top:4px;}}
.badge-confirm,.badge-learned,.badge-same,.badge-diff{{display:inline-block;border-radius:999px;padding:3px 10px;font-size:10px;font-weight:700;letter-spacing:1.3px;margin-bottom:8px;}}
.badge-confirm,.badge-same{{background:#2b3a24;border:1px solid #6f8a4a;color:#cfe0a8;}}
.badge-learned{{background:#3c4a2a;border:1px solid #89965d;color:#dbe6b8;}}
.badge-diff{{background:#4a2a2a;border:1px solid #8a4a4a;color:#e0a8a8;}}
.small-note{{font-size:12px;color:var(--muted);}}
div[data-testid="stFileUploader"]{{background:#252c22;border:1px dashed #89965d;border-radius:13px;padding:14px;}}
.stButton>button{{background:#89965d;color:#11150f;border:0;border-radius:9px;font-weight:700;}}
.stButton>button:hover{{background:#b1bd82;color:#10140e;}}
.stProgress>div>div>div>div{{background-color:#a3ad73;}}
div[data-testid="stImage"] img{{border-radius:10px;}}
hr{{border-color:#41483a;}} footer{{visibility:hidden;}}
/* Sidebar: eigenes dunkles Panel, sonst bleibt sie hell und der Text verschwindet */
section[data-testid="stSidebar"]{{background:rgba(16,21,14,.97);border-right:1px solid var(--line);}}
section[data-testid="stSidebar"] p,section[data-testid="stSidebar"] span,section[data-testid="stSidebar"] label{{color:var(--text);}}
section[data-testid="stSidebar"] .small-note{{color:var(--muted);}}
/* Widget-Beschriftungen waren dunkel auf dunkel */
[data-testid="stWidgetLabel"] p{{color:var(--muted)!important;font-size:12px;letter-spacing:1.2px;}}
.stRadio label p{{color:var(--text)!important;}}
/* Fortschrittsbalken: Streamlit rendert blau auf weiß */
[data-testid="stProgressBarTrack"]{{background-color:#2f3a29!important;border-radius:999px!important;}}
[data-testid="stProgressBarTrack"] > div{{background-color:#a3ad73!important;border-radius:999px!important;}}
/* Auswahlliste (Portal außerhalb der Seite) */
div[data-baseweb="menu"]{{background:#1d2419!important;}}
div[data-baseweb="menu"] li{{color:#eef0e7!important;}}
.banner{{width:100%;max-height:250px;object-fit:cover;object-position:center;border-radius:16px;display:block;box-shadow:0 8px 25px rgba(0,0,0,.35);}}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Kopfbereich
# ---------------------------------------------------------------------------

if BANNER_PATH.is_file():
    # als <img class="banner"> statt st.image: so lässt sich die Höhe begrenzen,
    # sonst füllt das 2400 px breite Banner den halben Bildschirm.
    banner_b64 = base64.b64encode(BANNER_PATH.read_bytes()).decode("utf-8")
    st.markdown(f'<img class="banner" src="data:image/png;base64,{banner_b64}" alt="Drone Vision AI">',
                unsafe_allow_html=True)

st.markdown(
    '<div class="panel">'
    '<div class="metric-label">KLAUSURERSATZLEISTUNG INFORMATIK · ZWEI MODELLE IM VERGLEICH</div>'
    '<h1 style="margin:6px 0 4px 0;">Drone Vision AI</h1>'
    '<div class="small-note">Lade Satelliten- oder Drohnenaufnahmen und vergleiche zwei Ansätze: '
    '<b>Version A</b> ist ein selbst trainiertes Teachable-Machine-Modell mit fünf eigenen Klassen, '
    '<b>Version B</b> ein vortrainiertes ResNet-50 für zehn Landnutzungsklassen. '
    'Jede Bewertung landet im Feedback-Archiv und lässt sich als ZIP exportieren.</div>'
    '</div>',
    unsafe_allow_html=True,
)

session_a, labels_a = load_model_a()
model_b, transform_b = load_model_b()

if session_a and labels_a:
    ausgabe_klassen = session_a.get_outputs()[0].shape[-1]
    if isinstance(ausgabe_klassen, int) and ausgabe_klassen != len(labels_a):
        st.error(
            f"Version A liefert {ausgabe_klassen} Klassen, in "
            f"models/labels_version_a.txt stehen aber {len(labels_a)}. "
            "Beide müssen nach einem neuen Training zusammenpassen."
        )

with st.sidebar:
    st.markdown('<div class="panel-title">Modell wählen</div>', unsafe_allow_html=True)
    mode = st.radio(
        "Modell",
        [VERSION_A, VERSION_B, BOTH] if session_a else [VERSION_B],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown('<div class="metric-label">STATUS</div>', unsafe_allow_html=True)
    if session_a:
        st.markdown(
            f'<div class="small-note">Version A: {len(labels_a)} Klassen<br>'
            f'{", ".join(labels_a)}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="small-note">Version A nicht verfügbar – '
            '<code>models/version_a_mobilenetv2.onnx</code> fehlt.</div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        f'<div class="small-note" style="margin-top:8px;">Version B: {len(LABELS_B)} EuroSAT-Klassen<br>'
        'ResNet-50, fine-tuned auf EuroSAT RGB (MIT-Lizenz)</div>',
        unsafe_allow_html=True,
    )
    st.divider()
    st.markdown(
        '<div class="small-note">Hinweis für faire Tests: beide Modelle bekommen dasselbe '
        'Bild in derselben Sitzung. Version A skaliert auf 224×224, Version B nutzt '
        'Resize + Center-Crop – das ist der jeweilige Standard-Workflow der Modelle.</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Eingabe
# ---------------------------------------------------------------------------

left, right = st.columns([2, 1], gap="large")

with left:
    st.markdown('<div class="panel-title">Aufnahmen</div>', unsafe_allow_html=True)
    uploads = st.file_uploader(
        "Bilder auswählen (JPG, PNG, WEBP, TIF)",
        type=["jpg", "jpeg", "png", "webp", "tif", "tiff"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if not uploads:
        st.markdown('<div class="small-note">Noch keine Datei geladen.</div>', unsafe_allow_html=True)

comparison_rows = []

for uploaded in uploads or []:
    try:
        image = Image.open(uploaded)
        image.load()
    except Exception as error:
        st.warning(f"{uploaded.name}: Bild konnte nicht gelesen werden ({error}).")
        continue

    digest = image_hash(image)
    st.divider()

    image_col, data_col = st.columns([1, 1.4], gap="medium")
    with image_col:
        st.image(image, use_container_width=True)
        st.markdown(f'<div class="small-note">{uploaded.name}</div>', unsafe_allow_html=True)

    scores = {}
    durations = {}
    if mode in (VERSION_A, BOTH) and session_a:
        started = time.perf_counter()
        scores["A"] = predict_a(image, session_a)
        durations["A"] = time.perf_counter() - started
    if mode in (VERSION_B, BOTH):
        started = time.perf_counter()
        scores["B"] = predict_b(image, model_b, transform_b)
        durations["B"] = time.perf_counter() - started

    with data_col:
        for key, labels in (("A", labels_a), ("B", LABELS_B)):
            if key not in scores:
                continue
            probabilities = scores[key]
            best_index = int(np.argmax(probabilities))
            best_label = labels[best_index]
            display = LABELS_B_DE.get(best_label, best_label) if key == "B" else best_label
            title = "VERSION A · EIGENES MODELL" if key == "A" else "VERSION B · VORTRANIERT"
            st.markdown(f'<div class="metric-label">{title}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="prediction">{display}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="metric-label">KONFIDENZ {probabilities[best_index] * 100:.1f} % · '
                f'{durations[key] * 1000:.0f} ms</div>',
                unsafe_allow_html=True,
            )
            for label, probability in top_k(probabilities, labels):
                shown = LABELS_B_DE.get(label, label) if key == "B" else label
                st.markdown(
                    f'<div class="small-note">{shown} · {probability * 100:.1f} %</div>',
                    unsafe_allow_html=True,
                )
                st.progress(probability)

            choice = st.selectbox(
                f"Label für Feedback ({key})", labels, index=best_index,
                key=f"choice_{digest}_{key}",
            )
            confirm_col, fix_col = st.columns(2)
            if confirm_col.button("Bestätigen", key=f"confirm_{digest}_{key}"):
                save_feedback(image, key, best_label, best_label, float(probabilities[best_index]), uploaded.name)
                st.rerun()
            if fix_col.button("Korrektur speichern", key=f"fix_{digest}_{key}"):
                save_feedback(image, key, best_label, choice, float(probabilities[best_index]), uploaded.name)
                st.rerun()
            st.write("")

        if "A" in scores and "B" in scores:
            a_best = labels_a[int(np.argmax(scores["A"]))]
            b_best = LABELS_B[int(np.argmax(scores["B"]))]
            agree = a_best.lower() in b_best.lower() or b_best.lower() in a_best.lower()
            badge = "badge-same" if agree else "badge-diff"
            text = "BEIDE MODELLE STIMMEN ÜBEREIN" if agree else "MODELLE UNEINIG"
            st.markdown(f'<span class="{badge}">{text}</span>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="small-note">A: {a_best} ({scores["A"].max() * 100:.1f} %) · '
                f'B: {b_best} ({scores["B"].max() * 100:.1f} %)</div>',
                unsafe_allow_html=True,
            )

            # Echte Klasse für das Testprotokoll: ohne sie gibt es nur Übereinstimmung,
            # keine Trefferquote.
            wahrheit = st.selectbox(
                "Echte Klasse (für das Testprotokoll)",
                ["— nicht angegeben —"] + list(ENTSPRECHUNG) + ["andere"],
                key=f"truth_{digest}",
            )
            a_korrekt = b_korrekt = None
            if wahrheit in ENTSPRECHUNG:
                erwartet_b = ENTSPRECHUNG[wahrheit]
                a_korrekt = a_best == wahrheit
                b_korrekt = b_best in erwartet_b
                st.markdown(
                    f'<div class="small-note">Erwartet: A = {wahrheit}, '
                    f'B = {" oder ".join(erwartet_b)} → '
                    f'A {"richtig" if a_korrekt else "falsch"}, '
                    f'B {"richtig" if b_korrekt else "falsch"}</div>',
                    unsafe_allow_html=True,
                )

            comparison_rows.append({
                "Datei": uploaded.name,
                "Echt": wahrheit if wahrheit in ENTSPRECHUNG else "",
                "A: Klasse": a_best,
                "A: Konfidenz %": round(float(scores["A"].max()) * 100, 1),
                "A: korrekt": "" if a_korrekt is None else ("ja" if a_korrekt else "nein"),
                "B: Klasse": b_best,
                "B: Konfidenz %": round(float(scores["B"].max()) * 100, 1),
                "B: korrekt": "" if b_korrekt is None else ("ja" if b_korrekt else "nein"),
                "Einig": "ja" if agree else "nein",
            })

# ---------------------------------------------------------------------------
# Vergleichstabelle
# ---------------------------------------------------------------------------

if len(comparison_rows) >= 1:
    st.divider()
    st.markdown('<div class="panel-title">Vergleich dieser Sitzung</div>', unsafe_allow_html=True)
    frame = pd.DataFrame(comparison_rows)
    st.dataframe(frame, use_container_width=True, hide_index=True)
    agreed = sum(1 for row in comparison_rows if row["Einig"] == "ja")
    st.markdown(
        f'<div class="small-note">{len(comparison_rows)} Bilder · Übereinstimmung {agreed}/{len(comparison_rows)} '
        f'({agreed / len(comparison_rows) * 100:.0f} %) · '
        f'Ø Konfidenz A {frame["A: Konfidenz %"].mean():.1f} % · '
        f'Ø Konfidenz B {frame["B: Konfidenz %"].mean():.1f} %</div>',
        unsafe_allow_html=True,
    )

    known_a = [row for row in comparison_rows if row["A: korrekt"]]
    known_b = [row for row in comparison_rows if row["B: korrekt"]]
    if known_a and known_b:
        hits_a = sum(1 for row in known_a if row["A: korrekt"] == "ja")
        hits_b = sum(1 for row in known_b if row["B: korrekt"] == "ja")
        st.markdown(
            f'<div class="small-note" style="margin-top:8px;">'
            f'Trefferquote bei {len(known_a)} Bildern mit echter Klasse: '
            f'<b>Version A {hits_a}/{len(known_a)}</b> ({hits_a / len(known_a) * 100:.0f} %) · '
            f'<b>Version B {hits_b}/{len(known_b)}</b> ({hits_b / len(known_b) * 100:.0f} %)</div>',
            unsafe_allow_html=True,
        )
        st.download_button(
            "Testprotokoll als CSV",
            data=frame.to_csv(index=False).encode("utf-8"),
            file_name=f"testprotokoll_{int(time.time())}.csv",
            mime="text/csv",
        )

    st.caption(
        "Ohne angegebene echte Klasse lässt sich nur die Übereinstimmung der Modelle messen, "
        "nicht die Genauigkeit. Für die Auswertung im Projekt: echte Klasse vorab notieren, "
        "dann die Trefferquote aus dieser Tabelle übernehmen."
    )

# ---------------------------------------------------------------------------
# Feedback-Archiv
# ---------------------------------------------------------------------------

feedback_rows = load_feedback()

with right:
    total = len(feedback_rows)
    confirmed = sum(1 for row in feedback_rows if row["correct"] == row["predicted"])
    st.markdown('<div class="panel-title">Feedback-Archiv</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="metric-label">EINTRÄGE</div><div class="prediction">{total}</div>',
                unsafe_allow_html=True)
    st.markdown(
        f'<div class="small-note">Bestätigt: {confirmed} · Korrigiert: {total - confirmed}</div>',
        unsafe_allow_html=True,
    )
    for key, name in (("A", "Version A"), ("B", "Version B")):
        subset = [row for row in feedback_rows if row.get("model") == key]
        if subset:
            hit = sum(1 for row in subset if row["correct"] == row["predicted"])
            quota = hit / len(subset) * 100
            st.markdown(
                f'<div class="small-note" style="margin-top:10px;"><b>{name}</b>: {len(subset)} Einträge · '
                f'Quote {quota:.0f} %</div>',
                unsafe_allow_html=True,
            )
            st.progress(quota / 100)

    if total:
        st.download_button(
            "Archiv als ZIP",
            data=build_zip(feedback_rows),
            file_name=f"feedback_{int(time.time())}.zip",
            mime="application/zip",
            use_container_width=True,
        )
        st.markdown('<div class="metric-label" style="margin-top:16px;">LETZTE EINTRÄGE</div>',
                    unsafe_allow_html=True)
        for row in sorted(feedback_rows, key=lambda r: int(r["timestamp"]), reverse=True)[:5]:
            thumb_col, text_col = st.columns([1, 2])
            with thumb_col:
                st.image(str(FEEDBACK_IMAGES / row["image_file"]), use_container_width=True)
            with text_col:
                stamp = time.strftime("%d.%m. %H:%M", time.localtime(int(row["timestamp"])))
                st.markdown(
                    f'<div class="small-note">{stamp} · Version {row.get("model", "?")}<br>'
                    f'{row["predicted"]} → <strong>{row["correct"]}</strong></div>',
                    unsafe_allow_html=True,
                )
    else:
        st.markdown('<div class="small-note">Noch kein Feedback gespeichert.</div>',
                    unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="metric-label">DATENQUELLEN</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="small-note">Version A: eigene Aufnahmen, trainiert über '
        'Teachable Machine (Google).<br>'
        'Version B: <code>cm93/resnet50-eurosat</code> (MIT-Lizenz), fine-tuned auf '
        'EuroSAT RGB, Sentinel-2, 27.000 Bilder, 10 Klassen.</div>',
        unsafe_allow_html=True,
    )
