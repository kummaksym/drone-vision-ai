"""Drone Vision AI – Landnutzung mit zwei Bildklassifikatoren untersuchen."""

import base64
import csv
import io
import logging
import time
import uuid
import zipfile
from html import escape
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st
import timm
import torch
from PIL import Image, ImageOps
from timm.data import create_transform, resolve_model_data_config

BASE_DIR = Path(__file__).parent
MODELLE = BASE_DIR / "models"
ASSETS = BASE_DIR / "assets"
LOGO = ASSETS / "drone-vision-mark.svg"
st.set_page_config(page_title="Drone Vision AI · Bildanalyse", page_icon=LOGO, layout="wide")
FEEDBACK = BASE_DIR / "feedback"
FEEDBACK_BILDER = FEEDBACK / "images"
FEEDBACK_BILDER.mkdir(parents=True, exist_ok=True)
CSV_PFAD = FEEDBACK / "feedback.csv"
FELDER = ["id", "timestamp", "model", "image_file", "predicted", "correct", "confidence", "hash"]
MODELL_A = MODELLE / "version_a_mobilenetv2.onnx"
LABELS_A_DATEI = MODELLE / "labels_version_a.txt"
MODELL_B_ID = "hf-hub:cm93/resnet50-eurosat"
# Reihenfolge laut label_names der Modellkonfiguration.
LABELS_B = ["Forest", "River", "Highway", "AnnualCrop", "SeaLake", "HerbaceousVegetation",
            "Industrial", "Residential", "PermanentCrop", "Pasture"]
LABELS_B_DE = {"AnnualCrop": "Ackerland", "Forest": "Wald", "HerbaceousVegetation": "Krautvegetation",
               "Highway": "Straße", "Industrial": "Industrie", "Pasture": "Weide", "PermanentCrop": "Dauerkultur",
               "Residential": "Wohngebiet", "River": "Fluss", "SeaLake": "See / Meer"}
ENTSPRECHUNG = {"Wald": ("Forest",), "Wohngebiet": ("Residential",), "Ackerland": ("AnnualCrop",),
                "Industrie": ("Industrial",), "Wasser": ("River", "SeaLake"), "Stadt": ("Residential",),
                "Ölraffinerie": ("Industrial",), "Fluss": ("River", "SeaLake")}
BILD_ENDUNGEN = ["jpg", "jpeg", "png", "webp", "tif", "tiff"]
BEISPIEL = "berlin"
LOGGER = logging.getLogger(__name__)


@st.cache_resource(show_spinner="Version A wird geladen …")
def lade_modell_a():
    return ort.InferenceSession(str(MODELL_A), providers=["CPUExecutionProvider"])


@st.cache_resource(show_spinner="EuroSAT-Modell wird geladen …")
def lade_modell_b():
    modell = timm.create_model(MODELL_B_ID, pretrained=True).eval()
    return modell, create_transform(**resolve_model_data_config(modell), is_training=False)


@st.cache_data(max_entries=128, show_spinner=False, scope="session")
def klassifizieren(daten, kennung):
    # Dieselben Bildbytes werden bei Feedback und Navigation mehrfach angezeigt.
    with Image.open(io.BytesIO(daten)) as quelle:
        bild = ImageOps.exif_transpose(quelle).convert("RGB")
    if kennung == "A":
        sitzung = lade_modell_a()
        start = time.perf_counter()
        klein = bild.resize((224, 224), Image.Resampling.BILINEAR)
        stapel = (np.asarray(klein, dtype=np.float32) / 127.5 - 1.0)[None, ...]
        # Der ONNX-Kopf liefert bereits Softmax-Wahrscheinlichkeiten.
        werte = sitzung.run(None, {sitzung.get_inputs()[0].name: stapel})[0][0]
    else:
        modell, transform = lade_modell_b()
        start = time.perf_counter()
        tensor = transform(bild).unsqueeze(0)
        with torch.inference_mode():
            werte = torch.softmax(modell(tensor), dim=1)[0].cpu().numpy()
    return werte, round((time.perf_counter() - start) * 1000)


def lade_feedback():
    if not CSV_PFAD.is_file():
        return []
    with CSV_PFAD.open(encoding="utf-8", newline="") as handle:
        return [z for z in csv.DictReader(handle) if (FEEDBACK_BILDER / z.get("image_file", "")).is_file()]


def speichere_feedback(bild, modell, vorhergesagt, korrekt, konfidenz):
    kennung = uuid.uuid4().hex[:12]
    dateiname = f"fb_{kennung}.jpg"
    bild.save(FEEDBACK_BILDER / dateiname, quality=92)
    klein = np.asarray(bild.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    fingerprint = np.packbits((klein[:, 1:] > klein[:, :-1]).flatten()).tobytes().hex()
    with CSV_PFAD.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FELDER)
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerow({"id": kennung, "timestamp": int(time.time()), "model": modell,
                         "image_file": dateiname, "predicted": vorhergesagt, "correct": korrekt,
                         "confidence": f"{konfidenz:.3f}", "hash": fingerprint})


def zip_archiv(zeilen):
    puffer = io.BytesIO()
    with zipfile.ZipFile(puffer, "w", zipfile.ZIP_DEFLATED) as archiv:
        text = io.StringIO()
        writer = csv.DictWriter(text, fieldnames=FELDER)
        writer.writeheader()
        for zeile in zeilen:
            writer.writerow({feld: zeile.get(feld, "") for feld in FELDER})
            archiv.write(FEEDBACK_BILDER / zeile["image_file"], f"images/{zeile['image_file']}")
        archiv.writestr("feedback.csv", text.getvalue())
    return puffer.getvalue()


def prozent(wert):
    return f"{wert * 100:.1f} %".replace(".", ",")


def modellkarte(bild, schluessel, kennung, labels: list[str], werte, dauer):
    def anzeigename(label: str) -> str:
        return LABELS_B_DE.get(label, label) if kennung == "B" else label

    rang = np.argsort(-werte, kind="stable")[:3]
    index = int(rang[0])
    beste = labels[index]
    netz = "MobileNetV2" if kennung == "A" else "ResNet-50"

    def balken(wert):
        return f'<div class="track" aria-hidden="true"><span style="width:{wert * 100:.2f}%"></span></div>'

    alternativen = "".join(
        f'<li><div class="score-row"><span>{escape(anzeigename(labels[i]))}</span>'
        f'<span>{prozent(werte[i])}</span></div>{balken(werte[i])}</li>' for i in rang if i != index
    )
    with st.container(key=f"karte_{schluessel}_{kennung}"):
        st.html(
            f'<section aria-label="Vorhersage von Version {kennung}">'
            f'<div class="model-meta"><span>Version {kennung} · {netz}</span><span>{dauer} ms</span></div>'
            f'<div class="prediction"><h3>{escape(anzeigename(beste))}</h3>'
            f'<span class="konfidenz"><strong>{prozent(werte[index])}</strong><small>Konfidenz</small></span></div>{balken(werte[index])}'
            f'<ul class="alternativen" aria-label="Weitere Klassen">{alternativen}</ul></section>'
        )
        with st.expander(f"Version {kennung} bewerten"):
            auswahl = st.selectbox("Richtige Klasse", labels, index=index, format_func=anzeigename,
                                   key=f"wahl_{schluessel}_{kennung}")
            aktion = "Bestätigen" if auswahl == beste else "Korrektur speichern"
            if st.button(aktion, key=f"fb_{schluessel}_{kennung}", icon=":material/check:"):
                speichere_feedback(bild, kennung, beste, auswahl, float(werte[index]))
                st.success("Im Feedback-Archiv gespeichert.")


def upload_geaendert():
    ids = [datei.file_id for datei in st.session_state.aufnahmen]
    vorherige = st.session_state.get("upload_ids", [])
    neu = next((kennung for kennung in ids if kennung not in vorherige), None)
    aktiv = st.session_state.get("bildauswahl", BEISPIEL)
    if neu:
        st.session_state.bildauswahl = neu
    elif aktiv != BEISPIEL and aktiv not in ids:
        st.session_state.bildauswahl = ids[0] if ids else BEISPIEL
    st.session_state.upload_ids = ids
    referenzen = st.session_state.setdefault("referenzen", {})
    for kennung in vorherige:
        if kennung not in ids:
            referenzen.pop(kennung, None)


def vorhersage(daten, kennung, labels):
    werte, dauer = klassifizieren(daten, kennung)
    if len(werte) != len(labels):
        raise ValueError(f"Version {kennung}: Klassenliste und Modellausgabe haben unterschiedliche Längen.")
    return werte, dauer


def vergleichszeile(name, ergebnisse, klassen, referenz):
    beste = {k: klassen[k][int(werte.argmax())] for k, (werte, _) in ergebnisse.items()}
    konfidenz = {k: round(float(werte.max()) * 100, 1) for k, (werte, _) in ergebnisse.items()}
    einig = beste["B"] in ENTSPRECHUNG.get(beste["A"], ())
    richtig_a = beste["A"] == referenz
    richtig_b = beste["B"] in ENTSPRECHUNG.get(referenz, ())
    return {"Datei": name, "Echt": referenz or "", "A: Klasse": beste["A"], "A: Konfidenz %": konfidenz["A"],
            "B: Klasse": LABELS_B_DE[beste["B"]], "B: Konfidenz %": konfidenz["B"], "Einig": "ja" if einig else "nein",
            "A: korrekt": ("ja" if richtig_a else "nein") if referenz else "",
            "B: korrekt": ("ja" if richtig_b else "nein") if referenz else ""}


def sitzungsprotokoll(vergleich):
    st.subheader("Sitzungsprotokoll")
    rahmen = pd.DataFrame(vergleich)
    bewertete = rahmen[rahmen["Echt"] != ""]
    spalten = st.columns(3)
    spalten[0].metric("Übereinstimmung", prozent((rahmen["Einig"] == "ja").mean()))
    for spalte, kennung in zip(spalten[1:], ("A", "B")):
        quote = prozent((bewertete[f"{kennung}: korrekt"] == "ja").mean()) if len(bewertete) else "—"
        spalte.metric(f"Trefferquote {kennung}", quote,
                      help="Anteil richtiger Vorhersagen unter den Bildern mit Referenzklasse.")
    st.dataframe(rahmen, hide_index=True, width="stretch")
    st.download_button("Testprotokoll als CSV", rahmen.to_csv(index=False).encode("utf-8"),
                       f"testprotokoll_{int(time.time())}.csv", "text/csv", icon=":material/download:", on_click="ignore")


def analyse(labels_a):
    st.title("Bildanalyse")
    referenzen = st.session_state.setdefault("referenzen", {})
    klassen = {"A": labels_a, "B": LABELS_B}
    with st.container(key="arbeitsflaeche"):
        links, rechts = st.columns([2.15, 1], gap="medium")
        with links:
            vorschau = st.container(key="bildvorschau", gap=None)
            with st.container(key="bildquelle", gap="small"):
                uploads = st.file_uploader("Eigene Aufnahmen", type=BILD_ENDUNGEN, accept_multiple_files=True,
                                           key="aufnahmen", on_change=upload_geaendert)
                dateien = {datei.file_id: (datei.name, datei.getvalue()) for datei in uploads}
                beispielpfad = ASSETS / "berlin.webp"
                if beispielpfad.is_file():
                    dateien[BEISPIEL] = ("Berlin", beispielpfad.read_bytes())
                if not dateien:
                    vorschau.info("Lade ein Bild hoch, um es zu analysieren.")
                    return
                if st.session_state.get("bildauswahl") not in dateien:
                    st.session_state.bildauswahl = next(iter(dateien))
                schluessel = st.selectbox("Aktives Bild", list(dateien), key="bildauswahl",
                                          format_func=lambda k: "Berlin (Beispiel)" if k == BEISPIEL else dateien[k][0])

            name, daten = dateien[schluessel]
            try:
                with Image.open(io.BytesIO(daten)) as quelle:
                    bild = ImageOps.exif_transpose(quelle).convert("RGB")
            except (OSError, ValueError, Image.DecompressionBombError):
                vorschau.warning("Diese Aufnahme konnte nicht gelesen werden.")
                bild = None
            if bild:
                with vorschau:
                    st.image(bild, width="stretch", alt="Sentinel-2-Aufnahme von Berlin" if schluessel == BEISPIEL else name)
                    quelle = "Copernicus Sentinel‑2" if schluessel == BEISPIEL else f"{bild.width} × {bild.height} px"
                    st.html(f'<div class="bilddaten"><strong>{escape(name)}</strong><span>{quelle}</span></div>')

        with rechts.container(key="vorhersagen", gap="small"):
            st.subheader("Vorhersage")
            optionen = ["Version A", "Version B", "Vergleich"] if labels_a else ["Version B"]
            modus = st.segmented_control("Modellwahl", optionen, default=optionen[0], required=True,
                                         label_visibility="collapsed", key="modellwahl", width="stretch")
            kennungen = ("A", "B") if modus == "Vergleich" else (modus[-1],)
            ergebnisse = {}
            if bild:
                for kennung in kennungen:
                    try:
                        ergebnisse[kennung] = vorhersage(daten, kennung, klassen[kennung])
                    except Exception:
                        LOGGER.exception("Vorhersage von Version %s fehlgeschlagen", kennung)
                        st.error(f"Version {kennung} konnte die Aufnahme nicht auswerten.")
                        continue
                    modellkarte(bild, schluessel, kennung, klassen[kennung], *ergebnisse[kennung])
            if len(ergebnisse) == 2:
                referenz_key = f"referenz_{schluessel}"
                referenz = referenzen.get(schluessel)
                zeile = vergleichszeile(name, ergebnisse, klassen, referenz)
                st.caption("Modelle stimmen überein" if zeile["Einig"] == "ja" else "Modelle sagen unterschiedliche Klassen vorher")
                st.selectbox("Referenzklasse", labels_a, index=labels_a.index(referenz) if referenz in labels_a else None,
                             placeholder="Optional", key=referenz_key, on_change=lambda: referenzen.update(
                                 {schluessel: st.session_state[referenz_key]}))

    if modus != "Vergleich":
        return
    vergleich = []
    ausgelassen = []
    for kennung, (dateiname, bilddaten) in dateien.items():
        # Berlin gehört zum Protokoll, wenn das Beispiel selbst ausgewertet wird.
        if kennung == BEISPIEL and kennung != schluessel:
            continue
        try:
            werte = ergebnisse if kennung == schluessel else {k: vorhersage(bilddaten, k, klassen[k]) for k in kennungen}
        except Exception:
            LOGGER.exception("Aufnahme konnte nicht ins Sitzungsprotokoll aufgenommen werden")
            werte = {}
        if len(werte) == 2:
            vergleich.append(vergleichszeile(dateiname, werte, klassen, referenzen.get(kennung)))
        else:
            ausgelassen.append(dateiname)
    if vergleich:
        with st.container(key="protokoll"):
            sitzungsprotokoll(vergleich)
    if ausgelassen:
        st.warning("Für diese Aufnahmen fehlt ein vollständiger Vergleich.")
        st.text("\n".join(ausgelassen))


def archiv():
    zeilen = lade_feedback()
    st.header("Feedback-Archiv")
    if not zeilen:
        with st.container(key="archiv_leer"):
            st.subheader("Noch keine Bewertungen")
            st.write("Du kannst eine Vorhersage in der Bildanalyse bestätigen oder korrigieren.")
        return
    bestaetigt = sum(z["correct"] == z["predicted"] for z in zeilen)
    gesamt, korrekt, korrektur = st.columns(3)
    gesamt.metric("Bewertungen", len(zeilen))
    korrekt.metric("Bestätigt", bestaetigt)
    korrektur.metric("Korrigiert", len(zeilen) - bestaetigt)
    for kennung in ("A", "B"):
        teil = [z for z in zeilen if z.get("model") == kennung]
        if teil:
            quote = sum(z["correct"] == z["predicted"] for z in teil) / len(teil)
            st.progress(quote, text=f"Version {kennung} · {prozent(quote)} bestätigt ({len(teil)} Bewertungen)")
    st.download_button("Feedback als ZIP", zip_archiv(zeilen), f"feedback_{int(time.time())}.zip", "application/zip",
                       icon=":material/download:")
    st.subheader("Letzte Bewertungen")
    for zeile in sorted(zeilen, key=lambda z: int(z["timestamp"]), reverse=True)[:4]:
        foto, detail = st.columns([1, 6])
        foto.image(str(FEEDBACK_BILDER / zeile["image_file"]), width=100)
        name = zeile["correct"]
        detail.text(LABELS_B_DE.get(name, name))
        status = "Bestätigt" if zeile["predicted"] == name else f"Korrigiert von {zeile['predicted']}"
        datum = time.strftime("%d.%m.%Y · %H:%M", time.localtime(int(zeile["timestamp"])))
        detail.caption(f"{status} · Version {zeile.get('model', '?')} · {datum}")


def kopfzeile():
    logo = base64.b64encode(LOGO.read_bytes()).decode("ascii")
    flecktarn = base64.b64encode((ASSETS / "flecktarn.jpg").read_bytes()).decode("ascii")
    st.html(
        '<div class="markenkopf">'
        f'<img class="tarndruck" src="data:image/jpeg;base64,{flecktarn}" alt="" aria-hidden="true">'
        f'<img class="markenzeichen" src="data:image/svg+xml;base64,{logo}" alt="" aria-hidden="true">'
        '<div class="wordmark">Drone Vision <span>AI</span></div></div>'
    )


st.html(ASSETS / "interface.css")
kopfzeile()
labels_a = []
if MODELL_A.is_file() and LABELS_A_DATEI.is_file():
    labels_a = [z.strip().split(" ", 1)[-1] for z in LABELS_A_DATEI.read_text(encoding="utf-8").splitlines() if z.strip()]
arbeitsbereich, feedback_tab, modelle_tab = st.tabs(["Bildanalyse", "Feedback-Archiv", "Modelle"])
with arbeitsbereich:
    analyse(labels_a)
with feedback_tab:
    archiv()
with modelle_tab:
    st.header("Modelle")
    a, b = st.columns(2)
    with a.container(key="info_a"):
        st.subheader("Version A · MobileNetV2")
        st.write("Der Klassifikationskopf wurde auf 502 Satellitenbildern trainiert. Die App lädt das Modell lokal als ONNX-Datei.")
        st.caption("Klassen")
        st.write(", ".join(labels_a) or "Modelldateien fehlen.")
    with b.container(key="info_b"):
        st.subheader("Version B · ResNet-50")
        st.write("Ein auf EuroSAT feinabgestimmtes Modell für zehn Landnutzungsklassen. Die Gewichte kommen beim ersten Einsatz von Hugging Face.")
        st.caption("Klassen")
        st.write(", ".join(LABELS_B_DE[k] for k in LABELS_B))
    st.subheader("Bilddaten und Auswertung")
    st.write("Beide Modelle erhalten dieselbe Aufnahme. Version A skaliert auf 224 × 224 Pixel und normiert auf −1 bis 1. Version B verwendet die Größenanpassung, den Mittelausschnitt und die Normierung aus seiner Modellkonfiguration.")
    st.write("Die Prozentwerte zeigen die Konfidenz des jeweiligen Modells. Aufnahmen mit einem anderen Maßstab als in den Trainingsdaten können schlechter erkannt werden.")
    st.write("Hochgeladene Bilder bleiben in dieser Sitzung. Wenn du eine Bewertung speicherst, landet die Aufnahme zusammen mit der Bewertung im Feedback-Archiv.")
    st.caption("Beispielaufnahme Berlin · enthält modifizierte Copernicus-Sentinel-Daten (2026). Trainingspositionen aus OpenStreetMap (ODbL).")
    st.link_button("Modellquelle und MIT-Lizenz", "https://huggingface.co/cm93/resnet50-eurosat")
