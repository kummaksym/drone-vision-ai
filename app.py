"""Drone Vision AI – zwei Bildklassifikatoren im Vergleich.

Version A: eigenes Modell, trainiert nach dem Teachable-Machine-Verfahren.
Version B: vortrainiertes EuroSAT-ResNet-50 von Hugging Face.

Beide Modelle laufen in derselben App unter identischen Bedingungen, damit der
Vergleich nachvollziehbar ist statt behauptet.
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

st.set_page_config(page_title="Drone Vision AI", page_icon="🛰️", layout="wide",
                   initial_sidebar_state="expanded")

BASE_DIR = Path(__file__).parent
MODELLE = BASE_DIR / "models"
ASSETS = BASE_DIR / "assets"
FEEDBACK = BASE_DIR / "feedback"
FEEDBACK_BILDER = FEEDBACK / "images"
FEEDBACK_BILDER.mkdir(parents=True, exist_ok=True)

VERSION_A = "Version A · eigenes Modell"
VERSION_B = "Version B · vortrainiert"
BEIDE = "Vergleich A + B"

MODELL_A = MODELLE / "version_a_mobilenetv2.onnx"
LABELS_A_DATEI = MODELLE / "labels_version_a.txt"
MODELL_B_ID = "hf-hub:cm93/resnet50-eurosat"

LABELS_B = ["Forest", "River", "Highway", "AnnualCrop", "SeaLake",
            "HerbaceousVegetation", "Industrial", "Residential", "PermanentCrop", "Pasture"]
LABELS_B_DE = {
    "AnnualCrop": "Ackerland", "Forest": "Wald", "HerbaceousVegetation": "Krautvegetation",
    "Highway": "Straße", "Industrial": "Industrie", "Pasture": "Weide",
    "PermanentCrop": "Dauerkultur", "Residential": "Wohngebiet", "River": "Fluss",
    "SeaLake": "See / Meer",
}
# Achtung: Die Reihenfolge stammt aus `label_names` in der config.json des Modells,
# NICHT aus alphabetischer Sortierung. Mit der falschen Reihenfolge werden alle
# Vorhersagen von Version B falsch beschriftet.
# Welche EuroSAT-Antwort zu welcher Klasse von Version A gehört.
ENTSPRECHUNG = {
    "Wald": ("Forest",), "Wohngebiet": ("Residential",), "Ackerland": ("AnnualCrop",),
    "Industrie": ("Industrial",), "Wasser": ("River", "SeaLake"),
    # Klassen des ersten Modells, damit ältere Bilder bewertbar bleiben:
    "Stadt": ("Residential",), "Ölraffinerie": ("Industrial",), "Flughafen": ("Highway",),
    "Fluss": ("River", "SeaLake"),
}
KANTE_A = 224


# ---------------------------------------------------------------------------
# Modelle
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Version A wird geladen …")
def lade_modell_a():
    """ONNX statt TensorFlow: 20 MB statt 600 MB, gleiche Gewichte."""
    if not MODELL_A.is_file():
        return None, []
    sitzung = ort.InferenceSession(str(MODELL_A), providers=["CPUExecutionProvider"])
    labels = []
    if LABELS_A_DATEI.is_file():
        for zeile in LABELS_A_DATEI.read_text(encoding="utf-8").splitlines():
            if zeile.strip():
                labels.append(zeile.split(" ", 1)[1].strip() if " " in zeile else zeile.strip())
    return sitzung, labels


@st.cache_resource(show_spinner="Version B wird von Hugging Face geladen …")
def lade_modell_b():
    modell = timm.create_model(MODELL_B_ID, pretrained=True)
    modell.eval()
    return modell, create_transform(**resolve_model_data_config(modell), is_training=False)


def vorhersage_a(bild, sitzung):
    """Teachable Machine erwartet Pixelwerte von -1 bis 1."""
    klein = bild.convert("RGB").resize((KANTE_A, KANTE_A), Image.Resampling.BILINEAR)
    stapel = (np.asarray(klein, dtype=np.float32) / 127.5 - 1.0)[None, ...]
    roh = sitzung.run(None, {sitzung.get_inputs()[0].name: stapel})[0][0]
    return _softmax(roh)


def vorhersage_b(bild, modell, transform):
    tensor = transform(bild.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        return torch.softmax(modell(tensor), dim=1)[0].cpu().numpy().astype(np.float32)


def _softmax(werte):
    verschoben = werte - np.max(werte)
    e = np.exp(verschoben)
    return (e / e.sum()).astype(np.float32)


def top_k(wahrscheinlichkeiten, labels, k=3):
    reihenfolge = np.argsort(wahrscheinlichkeiten)[::-1][:k]
    return [(labels[int(i)], float(wahrscheinlichkeiten[int(i)])) for i in reihenfolge]


# ---------------------------------------------------------------------------
# Feedback-Archiv
# ---------------------------------------------------------------------------

CSV_PFAD = FEEDBACK / "feedback.csv"
FELDER = ["id", "timestamp", "model", "image_file", "predicted", "correct", "confidence", "hash"]


def bild_hash(bild, groesse=8):
    klein = bild.convert("L").resize((groesse + 1, groesse), Image.Resampling.LANCZOS)
    pixel = np.asarray(klein, dtype=np.int16)
    return np.packbits((pixel[:, 1:] > pixel[:, :-1]).flatten()).tobytes().hex()


def lade_feedback():
    if not CSV_PFAD.is_file():
        return []
    with open(CSV_PFAD, encoding="utf-8", newline="") as handle:
        return [z for z in csv.DictReader(handle)
                if (FEEDBACK_BILDER / z.get("image_file", "")).is_file()]


def speichere_feedback(bild, modell, vorhergesagt, korrekt, konfidenz, quelle):
    kennung = uuid.uuid4().hex[:12]
    dateiname = f"fb_{kennung}.jpg"
    bild.convert("RGB").save(FEEDBACK_BILDER / dateiname, quality=92)
    neu = not CSV_PFAD.is_file()
    with open(CSV_PFAD, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FELDER)
        if neu:
            writer.writeheader()
        writer.writerow({"id": kennung, "timestamp": str(int(time.time())), "model": modell,
                         "image_file": dateiname, "predicted": vorhergesagt, "correct": korrekt,
                         "confidence": f"{konfidenz:.3f}", "hash": bild_hash(bild)})


def zip_archiv(zeilen):
    puffer = io.BytesIO()
    with zipfile.ZipFile(puffer, "w", zipfile.ZIP_DEFLATED) as archiv:
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=FELDER)
        writer.writeheader()
        for zeile in zeilen:
            writer.writerow({feld: zeile.get(feld, "") for feld in FELDER})
        archiv.writestr("feedback.csv", text.getvalue())
        for zeile in zeilen:
            pfad = FEEDBACK_BILDER / zeile["image_file"]
            if pfad.is_file():
                archiv.write(pfad, f"images/{zeile['image_file']}")
    return puffer.getvalue()


# ---------------------------------------------------------------------------
# Design – Grundlage: Flecktarn-Hintergrund und Oliv-Palette der Vorversion
# ---------------------------------------------------------------------------

CAMO = ASSETS / "flecktarn.jpg"
BANNER = ASSETS / "drone_banner.png"

if CAMO.is_file():
    camo_b64 = base64.b64encode(CAMO.read_bytes()).decode("utf-8")
    hintergrund = (
        "background-image:linear-gradient(rgba(11,15,10,.84),rgba(11,15,10,.84)),"
        f'url("data:image/jpeg;base64,{camo_b64}");'
        "background-size:cover;background-position:center;background-attachment:fixed;"
    )
else:
    hintergrund = "background-color:#151a12;"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');
:root{{
  --olive:#89965d; --olive-bright:#c3d196; --olive-dark:#5d6a3f;
  --panel:rgba(22,27,19,.94); --panel-2:rgba(30,37,25,.92);
  --text:#eef0e7; --muted:#9aa389; --line:#3b4632; --line-soft:#2c3526;
}}
.stApp{{{hintergrund}color:var(--text);font-family:'Inter',sans-serif;}}
.block-container{{max-width:1240px;padding-top:1.1rem;padding-bottom:3rem;}}
h1,h2,h3,h4{{font-family:'Barlow Condensed',sans-serif!important;letter-spacing:.6px;margin:0;}}
h1{{font-size:2.6rem;line-height:1.05;}}
a{{color:var(--olive-bright);}}

/* Kopf */
.banner{{width:100%;max-height:210px;object-fit:cover;object-position:center 40%;
  border-radius:16px;display:block;border:1px solid var(--line);}}
.hero{{background:var(--panel);border:1px solid var(--line);border-radius:16px;
  padding:22px 24px;margin:14px 0 18px;box-shadow:0 10px 30px rgba(0,0,0,.35);}}
.eyebrow{{font-size:11px;letter-spacing:2.2px;font-weight:700;color:var(--olive);text-transform:uppercase;}}
.lead{{color:var(--muted);font-size:14px;line-height:1.6;max-width:78ch;margin-top:8px;}}
.chips{{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px;}}
.chip{{border:1px solid var(--line);background:var(--panel-2);border-radius:999px;
  padding:5px 12px;font-size:11px;letter-spacing:1.1px;font-weight:600;color:#cdd6bb;}}
.chip b{{color:var(--olive-bright);}}

/* Abschnitte */
.section{{display:flex;align-items:baseline;gap:12px;margin:22px 0 10px;}}
.section .nr{{font-family:'Barlow Condensed',sans-serif;font-size:13px;font-weight:700;
  letter-spacing:2px;color:var(--olive);}}
.section .titel{{font-family:'Barlow Condensed',sans-serif;font-size:23px;font-weight:700;
  color:#f2f4ea;}}
.section .linie{{flex:1;height:1px;background:linear-gradient(90deg,var(--line),transparent);}}

/* Karten */
.karte{{background:var(--panel);border:1px solid var(--line);border-radius:16px;
  padding:18px 20px;margin-bottom:12px;box-shadow:0 8px 24px rgba(0,0,0,.28);}}
.karte.kopf{{border-top:3px solid var(--olive);}}
.karte.leer{{border-style:dashed;border-color:var(--line);background:rgba(20,25,17,.6);
  text-align:center;padding:34px 20px;color:var(--muted);}}
.karte.leer .symbol{{font-size:26px;display:block;margin-bottom:8px;opacity:.75;}}
.modell-kopf{{display:flex;justify-content:space-between;align-items:center;
  border-bottom:1px solid var(--line-soft);padding-bottom:9px;margin-bottom:12px;}}
.modell-name{{font-size:10.5px;letter-spacing:1.4px;font-weight:700;color:var(--muted);
  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}
.modell-tag{{font-size:9.5px;letter-spacing:.8px;font-weight:700;border-radius:999px;
  padding:3px 9px;border:1px solid var(--line);color:#b9c69b;background:rgba(60,74,42,.55);
  white-space:nowrap;flex-shrink:0;}}
.ergebnis{{font-family:'Barlow Condensed',sans-serif;font-size:34px;line-height:1.1;
  color:var(--olive-bright);margin:2px 0 6px;}}
.meta{{font-size:12px;color:var(--muted);letter-spacing:.4px;}}
.zeile{{display:grid;grid-template-columns:1fr auto;gap:10px;font-size:12.5px;
  color:#c8d0b6;margin-top:7px;}}
.balken{{height:5px;border-radius:99px;background:#232b1d;margin-top:4px;overflow:hidden;}}
.balken > i{{display:block;height:100%;border-radius:99px;
  background:linear-gradient(90deg,var(--olive-dark),var(--olive-bright));}}
.badge{{display:inline-block;border-radius:999px;padding:3px 10px;font-size:10px;
  font-weight:700;letter-spacing:1.2px;margin-bottom:8px;}}
.badge.ok{{background:#2b3a24;border:1px solid #6f8a4a;color:#cfe0a8;}}
.badge.fix{{background:#3c4a2a;border:1px solid #89965d;color:#dbe6b8;}}
.badge.warn{{background:#4a2a2a;border:1px solid #8a4a4a;color:#e8b0b0;}}
.hinweis{{font-size:12px;color:var(--muted);line-height:1.55;}}
.marke{{display:inline-block;border-radius:6px;padding:1px 6px;background:rgba(60,74,42,.5);
  border:1px solid var(--line-soft);font-size:11.5px;}}

/* Kennzahlen */
.kpi-reihe{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:12px;}}
.kpi{{background:var(--panel-2);border:1px solid var(--line-soft);border-radius:12px;
  padding:12px 14px;}}
.kpi .wert{{font-family:'Barlow Condensed',sans-serif;font-size:26px;color:#e9eedb;line-height:1;}}
.kpi .lab{{font-size:10px;letter-spacing:1.4px;color:var(--muted);font-weight:700;margin-top:5px;}}

/* Streamlit-Elemente */
section[data-testid="stSidebar"]{{background:rgba(14,18,12,.97);border-right:1px solid var(--line);}}
section[data-testid="stSidebar"] p,section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label{{color:var(--text);}}
section[data-testid="stSidebar"] .small-note{{color:var(--muted);}}
.small-note{{font-size:12px;color:var(--muted);line-height:1.5;}}
[data-testid="stWidgetLabel"] p{{color:var(--muted)!important;font-size:11.5px;
  letter-spacing:1.2px;font-weight:600;}}
.stRadio label p{{color:var(--text)!important;font-size:13.5px;}}
div[data-testid="stFileUploader"]{{background:rgba(30,37,25,.75);border:1px dashed var(--olive);
  border-radius:14px;padding:12px;}}
.stButton>button{{background:var(--olive);color:#11150f;border:0;border-radius:9px;
  font-weight:700;font-size:13px;letter-spacing:.3px;}}
.stButton>button:hover{{background:var(--olive-bright);color:#10140e;}}
.stDownloadButton>button{{background:transparent;color:#cfd8bb;border:1px solid var(--line);
  border-radius:9px;font-weight:600;font-size:12.5px;}}
.stDownloadButton>button:hover{{border-color:var(--olive);color:#eef0e7;}}
[data-testid="stProgressBarTrack"]{{background-color:#232b1d!important;border-radius:99px!important;}}
[data-testid="stProgressBarTrack"]>div{{background-color:var(--olive)!important;border-radius:99px!important;}}
div[data-baseweb="select"]>div{{background:var(--panel-2)!important;border-color:var(--line)!important;
  color:var(--text)!important;}}
div[data-baseweb="menu"]{{background:#1d2419!important;}}
div[data-baseweb="menu"] li{{color:#eef0e7!important;}}
div[data-testid="stImage"] img{{border-radius:12px;border:1px solid var(--line-soft);}}
hr{{border-color:var(--line-soft);}}
footer{{visibility:hidden;}}
#MainMenu{{visibility:hidden;}}
</style>
""", unsafe_allow_html=True)


def abschnitt(nummer: str, titel: str) -> None:
    kennung = f'<span class="nr">{nummer}</span>' if nummer else ""
    st.markdown(f'<div class="section">{kennung}<span class="titel">{titel}</span>'
                f'<span class="linie"></span></div>', unsafe_allow_html=True)


def balken_html(label: str, wert: float) -> str:
    return (f'<div class="zeile"><span>{label}</span><span>{wert * 100:.1f} %</span></div>'
            f'<div class="balken"><i style="width:{max(1.5, wert * 100):.1f}%"></i></div>')


# ---------------------------------------------------------------------------
# Kopfbereich
# ---------------------------------------------------------------------------

if BANNER.is_file():
    st.markdown(
        f'<img class="banner" src="data:image/png;base64,'
        f'{base64.b64encode(BANNER.read_bytes()).decode("utf-8")}" alt="Drone Vision AI">',
        unsafe_allow_html=True,
    )

sitzung_a, labels_a = lade_modell_a()
modell_b, transform_b = lade_modell_b()

if sitzung_a and labels_a:
    ausgabe = sitzung_a.get_outputs()[0].shape[-1]
    if isinstance(ausgabe, int) and ausgabe != len(labels_a):
        st.error(f"Version A liefert {ausgabe} Klassen, in models/labels_version_a.txt "
                 f"stehen {len(labels_a)}. Beide müssen nach einem Training zusammenpassen.")

st.markdown(
    '<div class="hero">'
    '<div class="eyebrow">Klausurersatzleistung Informatik · Q1b</div>'
    '<h1>Drone Vision AI</h1>'
    '<div class="lead">Satelliten- und Drohnenaufnahmen klassifizieren – mit zwei Modellen, '
    'die unterschiedlich entstanden sind. <b>Version A</b> ist selbst trainiert: '
    'MobileNetV2 mit eingefrorenem Basisnetz, fünf eigene Klassen. <b>Version B</b> ist '
    'vortrainiert: ein ResNet-50, das auf 27.000 EuroSAT-Bildern feinabgestimmt wurde. '
    'Beide laufen hier unter identischen Bedingungen, damit der Unterschied messbar wird '
    'statt behauptet.</div>'
    '<div class="chips">'
    f'<span class="chip">Version A · <b>{len(labels_a) or 0} Klassen</b></span>'
    '<span class="chip">Version B · <b>10 Klassen</b></span>'
    '<span class="chip">Eingabe · <b>224 × 224</b></span>'
    '<span class="chip">Auflösung · <b>10 m/Pixel</b></span>'
    '</div></div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Seitenleiste
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<div class="eyebrow">Modell</div>', unsafe_allow_html=True)
    modus = st.radio("Modell", [VERSION_A, VERSION_B, BEIDE] if sitzung_a else [VERSION_B],
                     label_visibility="collapsed")
    st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Status</div>', unsafe_allow_html=True)
    if sitzung_a:
        st.markdown(f'<div class="small-note">Version A: {len(labels_a)} Klassen<br>'
                    f'<span class="marke">{", ".join(labels_a)}</span></div>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<div class="small-note">Version A nicht verfügbar – '
                    '<code>models/version_a_mobilenetv2.onnx</code> fehlt.</div>',
                    unsafe_allow_html=True)
    st.markdown('<div class="small-note" style="margin-top:10px;">Version B: 10 EuroSAT-Klassen, '
                'ResNet-50, MIT-Lizenz, fine-tuned auf Sentinel-2</div>', unsafe_allow_html=True)
    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Faire Bedingungen</div>', unsafe_allow_html=True)
    st.markdown('<div class="small-note">Beide Modelle bekommen dasselbe Bild in derselben '
                'Sitzung. Version A skaliert auf 224 × 224 und normiert auf −1 … 1, '
                'Version B nutzt Resize, Center-Crop und ImageNet-Normierung – jeweils der '
                'Standard-Workflow des Modells.</div>', unsafe_allow_html=True)
    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">Quellen</div>', unsafe_allow_html=True)
    st.markdown('<div class="small-note">Bilder: Copernicus Sentinel-2 L2A · Positionen: '
                'OpenStreetMap (ODbL) · Version B: <code>cm93/resnet50-eurosat</code> (MIT) · '
                'Verfahren Version A: Teachable Machine</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Aufnahme
# ---------------------------------------------------------------------------

links, rechts = st.columns([2.15, 1], gap="large")

with links:
    abschnitt("01", "Aufnahme")
    hochgeladen = st.file_uploader(
        "Bilder auswählen", type=["jpg", "jpeg", "png", "webp", "tif", "tiff"],
        accept_multiple_files=True, label_visibility="collapsed",
    )
    if not hochgeladen:
        st.markdown(
            '<div class="karte leer"><span class="symbol">⬆</span>'
            '<b>Noch keine Aufnahme</b><br>'
            '<span class="small-note">JPG, PNG, WEBP oder TIF · mehrere Bilder gleichzeitig möglich'
            '</span></div>', unsafe_allow_html=True)

vergleichszeilen = []

for laufnummer, datei in enumerate(hochgeladen or [], start=2):
    try:
        bild = Image.open(datei)
        bild.load()
    except Exception as fehler:
        st.warning(f"{datei.name}: Bild konnte nicht gelesen werden ({fehler}).")
        continue

    fingerprint = bild_hash(bild)
    abschnitt(f"{laufnummer:02d}", f"Ergebnis · {datei.name}")

    bild_spalte, daten_spalte = st.columns([1, 1.9], gap="medium")
    with bild_spalte:
        st.image(bild, use_container_width=True)
        st.markdown(f'<div class="small-note">{datei.name} · {bild.width} × {bild.height} px</div>',
                    unsafe_allow_html=True)

    ergebnisse = {}
    zeiten = {}
    if modus in (VERSION_A, BEIDE) and sitzung_a:
        start = time.perf_counter()
        ergebnisse["A"] = vorhersage_a(bild, sitzung_a)
        zeiten["A"] = time.perf_counter() - start
    if modus in (VERSION_B, BEIDE):
        start = time.perf_counter()
        ergebnisse["B"] = vorhersage_b(bild, modell_b, transform_b)
        zeiten["B"] = time.perf_counter() - start

    with daten_spalte:
        karten = st.columns(len(ergebnisse), gap="medium") if len(ergebnisse) > 1 \
            else [st.container()]
        for spalte, (kennung, wahrscheinlichkeiten) in zip(karten, ergebnisse.items()):
            labels = labels_a if kennung == "A" else LABELS_B
            index = int(np.argmax(wahrscheinlichkeiten))
            beste = labels[index]
            anzeige = LABELS_B_DE.get(beste, beste) if kennung == "B" else beste
            name = "Version A · eigenes Modell" if kennung == "A" else "Version B · vortrainiert"
            tag = "selbst trainiert" if kennung == "A" else "vortrainiert"
            with spalte:
                zeilen = "".join(
                    balken_html(LABELS_B_DE.get(l, l) if kennung == "B" else l, p)
                    for l, p in top_k(wahrscheinlichkeiten, labels)
                )
                st.markdown(
                    f'<div class="karte kopf">'
                    f'<div class="modell-kopf"><span class="modell-name">{name}</span>'
                    f'<span class="modell-tag">{tag}</span></div>'
                    f'<div class="ergebnis">{anzeige}</div>'
                    f'<div class="meta">Konfidenz {wahrscheinlichkeiten[index] * 100:.1f} % · '
                    f'{zeiten[kennung] * 1000:.0f} ms</div>'
                    f'<div style="height:10px"></div>{zeilen}</div>',
                    unsafe_allow_html=True,
                )

                auswahl = st.selectbox(f"Label für Feedback ({kennung})", labels, index=index,
                                       key=f"wahl_{fingerprint}_{kennung}")
                knopf_a, knopf_b = st.columns(2)
                if knopf_a.button("Bestätigen", key=f"ok_{fingerprint}_{kennung}"):
                    speichere_feedback(bild, kennung, beste, beste,
                                       float(wahrscheinlichkeiten[index]), datei.name)
                    st.rerun()
                if knopf_b.button("Korrektur", key=f"fix_{fingerprint}_{kennung}"):
                    speichere_feedback(bild, kennung, beste, auswahl,
                                       float(wahrscheinlichkeiten[index]), datei.name)
                    st.rerun()

        if "A" in ergebnisse and "B" in ergebnisse:
            a_beste = labels_a[int(np.argmax(ergebnisse["A"]))]
            b_beste = LABELS_B[int(np.argmax(ergebnisse["B"]))]
            einig = b_beste in ENTSPRECHUNG.get(a_beste, ())
            st.markdown(
                f'<span class="badge {"ok" if einig else "warn"}">'
                f'{"BEIDE MODELLE STIMMEN ÜBEREIN" if einig else "MODELLE UNEINIG"}</span>',
                unsafe_allow_html=True,
            )
            wahrheit = st.selectbox(
                "Echte Klasse (für das Testprotokoll)",
                ["— nicht angegeben —"] + list(ENTSPRECHUNG) + ["andere"],
                key=f"wahrheit_{fingerprint}",
            )
            a_richtig = b_richtig = None
            if wahrheit in ENTSPRECHUNG:
                erwartet_b = ENTSPRECHUNG[wahrheit]
                a_richtig = a_beste == wahrheit
                b_richtig = b_beste in erwartet_b
                st.markdown(
                    f'<div class="small-note">Erwartet: A = {wahrheit}, '
                    f'B = {" oder ".join(erwartet_b)} → A '
                    f'{"richtig" if a_richtig else "falsch"}, B '
                    f'{"richtig" if b_richtig else "falsch"}</div>', unsafe_allow_html=True)
            vergleichszeilen.append({
                "Datei": datei.name, "Echt": wahrheit if wahrheit in ENTSPRECHUNG else "",
                "A: Klasse": a_beste,
                "A: Konfidenz %": round(float(ergebnisse["A"].max()) * 100, 1),
                "A: korrekt": "" if a_richtig is None else ("ja" if a_richtig else "nein"),
                "B: Klasse": LABELS_B_DE.get(b_beste, b_beste),
                "B: Konfidenz %": round(float(ergebnisse["B"].max()) * 100, 1),
                "B: korrekt": "" if b_richtig is None else ("ja" if b_richtig else "nein"),
                "Einig": "ja" if einig else "nein",
            })

# ---------------------------------------------------------------------------
# Vergleichstabelle
# ---------------------------------------------------------------------------

if vergleichszeilen:
    abschnitt(f"{2 + len(hochgeladen or []):02d}", "Vergleich dieser Sitzung")
    rahmen = pd.DataFrame(vergleichszeilen)
    st.dataframe(rahmen, use_container_width=True, hide_index=True)
    einig = sum(1 for z in vergleichszeilen if z["Einig"] == "ja")
    bekannt_a = [z for z in vergleichszeilen if z["A: korrekt"]]
    bekannt_b = [z for z in vergleichszeilen if z["B: korrekt"]]
    treffer_a = sum(1 for z in bekannt_a if z["A: korrekt"] == "ja")
    treffer_b = sum(1 for z in bekannt_b if z["B: korrekt"] == "ja")
    st.markdown(
        f'<div class="kpi-reihe">'
        f'<div class="kpi"><div class="wert">{len(vergleichszeilen)}</div>'
        f'<div class="lab">BILDER</div></div>'
        f'<div class="kpi"><div class="wert">{einig / len(vergleichszeilen) * 100:.0f} %</div>'
        f'<div class="lab">ÜBEREINSTIMMUNG</div></div>'
        f'<div class="kpi"><div class="wert">'
        f'{f"{treffer_a / len(bekannt_a) * 100:.0f} / {treffer_b / len(bekannt_b) * 100:.0f}" if bekannt_a and bekannt_b else "—"}'
        f'</div><div class="lab">TREFFERQUOTE A / B IN %</div></div></div>',
        unsafe_allow_html=True,
    )
    st.download_button("Testprotokoll als CSV", data=rahmen.to_csv(index=False).encode("utf-8"),
                       file_name=f"testprotokoll_{int(time.time())}.csv", mime="text/csv")
    st.caption("Ohne echte Klasse lässt sich nur die Übereinstimmung messen, nicht die "
               "Genauigkeit. Für das Protokoll: echte Klasse vorab notieren.")

# ---------------------------------------------------------------------------
# Archiv
# ---------------------------------------------------------------------------

zeilen = lade_feedback()

with rechts:
    abschnitt("", "Archiv")
    gesamt = len(zeilen)
    bestaetigt = sum(1 for z in zeilen if z["correct"] == z["predicted"])
    st.markdown(
        f'<div class="karte"><div class="kpi-reihe" style="margin-bottom:0;">'
        f'<div class="kpi"><div class="wert">{gesamt}</div><div class="lab">EINTRÄGE</div></div>'
        f'<div class="kpi"><div class="wert">{bestaetigt}</div><div class="lab">BESTÄTIGT</div></div>'
        f'<div class="kpi"><div class="wert">{gesamt - bestaetigt}</div>'
        f'<div class="lab">KORRIGIERT</div></div></div></div>', unsafe_allow_html=True)

    for kennung, name in (("A", "Version A"), ("B", "Version B")):
        teil = [z for z in zeilen if z.get("model") == kennung]
        if teil:
            quote = sum(1 for z in teil if z["correct"] == z["predicted"]) / len(teil)
            st.markdown(balken_html(f"{name} · {len(teil)} Einträge", quote),
                        unsafe_allow_html=True)

    if gesamt:
        st.download_button("Archiv als ZIP", data=zip_archiv(zeilen),
                           file_name=f"feedback_{int(time.time())}.zip",
                           mime="application/zip", use_container_width=True)
        st.markdown('<div class="eyebrow" style="margin-top:16px;">Letzte Einträge</div>',
                    unsafe_allow_html=True)
        for zeile in sorted(zeilen, key=lambda z: int(z["timestamp"]), reverse=True)[:4]:
            mini_bild, mini_text = st.columns([1, 2.2])
            with mini_bild:
                st.image(str(FEEDBACK_BILDER / zeile["image_file"]), use_container_width=True)
            with mini_text:
                stempel = time.strftime("%d.%m. %H:%M", time.localtime(int(zeile["timestamp"])))
                st.markdown(f'<div class="small-note">{stempel} · Version {zeile.get("model", "?")}'
                            f'<br>{zeile["predicted"]} → <b>{zeile["correct"]}</b></div>',
                            unsafe_allow_html=True)
    else:
        st.markdown('<div class="karte leer"><span class="symbol">◍</span>'
                    '<b>Noch keine Bewertung</b><br><span class="small-note">Bestätige oder '
                    'korrigiere ein Ergebnis, dann erscheint es hier.</span></div>',
                    unsafe_allow_html=True)

st.markdown(
    '<div style="margin-top:26px;padding-top:14px;border-top:1px solid var(--line-soft);'
    'display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;">'
    '<span class="small-note">Drone Vision AI · Version A selbst trainiert · Version B '
    'vortrainiert (EuroSAT, MIT-Lizenz)</span>'
    '<span class="small-note">Bilder: ESA/Copernicus Sentinel-2 · Karte: OpenStreetMap ODbL</span>'
    '</div>', unsafe_allow_html=True)
