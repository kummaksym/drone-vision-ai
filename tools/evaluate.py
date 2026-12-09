"""Wertet beide Modelle aus und schreibt die Ergebnistabelle.

Zwei Messungen, die man nicht verwechseln darf:

1. **Version A** wird auf Bildern geprüft, die beim Training nicht dabei waren
   (Validierungssplit aus `models/split.json`). Das ist eine echte Trefferquote
   auf ungesehenen Daten.
2. **Version B** wird auf EuroSAT-Bildern geprüft, also auf Daten desselben
   Maßstabs, auf dem es trainiert wurde (64 × 64 Pixel = 640 m). Die selbst
   erzeugten Kacheln sind 2.240 m breit – ein anderes Maßstab, deshalb wäre eine
   Auswertung darauf keine Aussage über das Modell.

Ergebnis: `docs/vergleich-ergebnisse.md` (wird erzeugt, nicht von Hand gepflegt).

    .venv/bin/python tools/evaluate.py
"""

from __future__ import annotations

import io
import json
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import timm
from PIL import Image
from timm.data import create_transform, resolve_model_data_config

MODELLE = Path("models")
ZIEL = Path("docs/vergleich-ergebnisse.md")
EUROSAT_CACHE = Path("dataset/eurosat_test_v2")
# Reihenfolge aus `label_names` der Modell-config.json – nicht alphabetisch!
LABELS_B = ["Forest", "River", "Highway", "AnnualCrop", "SeaLake",
            "HerbaceousVegetation", "Industrial", "Residential", "PermanentCrop", "Pasture"]
LABELS_B_DE = {"AnnualCrop": "Ackerland", "Forest": "Wald", "HerbaceousVegetation": "Krautvegetation",
               "Highway": "Straße", "Industrial": "Industrie", "Pasture": "Weide",
               "PermanentCrop": "Dauerkultur", "Residential": "Wohngebiet", "River": "Fluss",
               "SeaLake": "See/Meer"}


def lade_labels_a() -> list[str]:
    datei = MODELLE / "labels_version_a.txt"
    labels = []
    for zeile in datei.read_text(encoding="utf-8").splitlines():
        if zeile.strip():
            labels.append(zeile.split(" ", 1)[1].strip() if " " in zeile else zeile.strip())
    return labels


def vorhersage_a(sitzung, labels, pfad):
    bild = Image.open(pfad).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    stapel = (np.asarray(bild, dtype=np.float32) / 127.5 - 1.0)[None, ...]
    roh = sitzung.run(None, {sitzung.get_inputs()[0].name: stapel})[0][0]
    e = np.exp(roh - roh.max())
    p = e / e.sum()
    return labels[int(p.argmax())], float(p.max())


def eurosat_holen(pro_klasse: int = 20) -> dict[str, list[Path]]:
    """Lädt Testbilder aus EuroSAT über die Datasets-Server-API.

    Die API kennt keinen Filter nach Label, und die Zeilen sind nach Dateiname
    sortiert (also klassenweise). Deshalb wird in Blöcken gelesen und lokal nach
    Label gefiltert, bis jede Klasse genug Bilder hat.
    """
    EUROSAT_CACHE.mkdir(parents=True, exist_ok=True)
    gesammelt: dict[str, list[Path]] = {name: [] for name in LABELS_B}
    for ordner_name in LABELS_B:
        (EUROSAT_CACHE / ordner_name).mkdir(exist_ok=True)
        gesammelt[ordner_name] = sorted((EUROSAT_CACHE / ordner_name).glob("*.jpg"))[:pro_klasse]

    def fertig() -> bool:
        return all(len(v) >= pro_klasse for v in gesammelt.values())

    offset = 0
    while not fertig() and offset < 8000:
        url = ("https://datasets-server.huggingface.co/rows?dataset=cm93%2Feurosat"
               f"&config=default&split=test&offset={offset}&length=100")
        try:
            daten = json.loads(urllib.request.urlopen(url, timeout=120).read())
        except Exception as fehler:
            print(f"  Abruf bei Offset {offset} fehlgeschlagen: {fehler}")
            break
        zeilen = daten.get("rows", [])
        if not zeilen:
            break
        for zeile in zeilen:
            index = zeile["row"]["label"]
            if not isinstance(index, int) or not (0 <= index < len(LABELS_B)):
                continue
            name = LABELS_B[index]
            if len(gesammelt[name]) >= pro_klasse:
                continue
            ziel = EUROSAT_CACHE / name / f"{name}_{len(gesammelt[name]):03d}.jpg"
            if not ziel.is_file():
                quelle = zeile["row"]["image"]["src"]
                try:
                    rohdaten = urllib.request.urlopen(quelle, timeout=60).read()
                    Image.open(io.BytesIO(rohdaten)).convert("RGB").save(ziel, quality=95)
                except Exception:
                    continue
            gesammelt[name].append(ziel)
        offset += 100
        time.sleep(1.2)  # Datasets-Server antwortet sonst mit 429
        print(f"  Offset {offset}: " + ", ".join(f"{LABELS_B_DE[k]} {len(v)}" for k, v in gesammelt.items()
                                                if len(v) < pro_klasse) or "  vollständig")
    for name in LABELS_B:
        gesammelt[name] = gesammelt[name][:pro_klasse]
    return {k: v for k, v in gesammelt.items() if v}


def main() -> None:
    labels_a = lade_labels_a()
    sitzung_a = ort.InferenceSession(str(MODELLE / "version_a_mobilenetv2.onnx"),
                                     providers=["CPUExecutionProvider"])
    split = json.loads((MODELLE / "split.json").read_text(encoding="utf-8"))
    bericht = json.loads((MODELLE / "training_report.json").read_text(encoding="utf-8"))

    # ---- Version A auf ungesehenen Bildern -------------------------------
    print("Version A auf Validierungsbildern …")
    richtig = 0
    pro_klasse_a: dict[str, list[int]] = {}
    konfidenzen = []
    fehler = Counter()
    for pfad in split["validierung"]:
        klasse = Path(pfad).parent.name
        antwort, konfidenz = vorhersage_a(sitzung_a, labels_a, pfad)
        pro_klasse_a.setdefault(klasse, [0, 0])
        pro_klasse_a[klasse][1] += 1
        konfidenzen.append(konfidenz)
        if antwort == klasse:
            richtig += 1
            pro_klasse_a[klasse][0] += 1
        else:
            fehler[f"{klasse} → {antwort}"] += 1
    gesamt_a = len(split["validierung"])
    quote_a = richtig / gesamt_a * 100 if gesamt_a else 0.0
    print(f"  {richtig}/{gesamt_a} richtig = {quote_a:.1f} %")

    # ---- Version B auf EuroSAT ------------------------------------------
    print("Version B auf EuroSAT-Testbildern …")
    modell_b = timm.create_model("hf-hub:cm93/resnet50-eurosat", pretrained=True).eval()
    transform_b = create_transform(**resolve_model_data_config(modell_b), is_training=False)
    bilder = eurosat_holen(20)
    richtig_b = 0
    gesamt_b = 0
    pro_klasse_b: dict[str, list[int]] = {}
    for klasse, dateien in bilder.items():
        for pfad in dateien:
            bild = Image.open(pfad).convert("RGB")
            with torch.inference_mode():
                p = torch.softmax(modell_b(transform_b(bild).unsqueeze(0)), 1)[0].numpy()
            antwort = LABELS_B[int(p.argmax())]
            pro_klasse_b.setdefault(klasse, [0, 0])
            pro_klasse_b[klasse][1] += 1
            gesamt_b += 1
            if antwort == klasse:
                richtig_b += 1
                pro_klasse_b[klasse][0] += 1
    quote_b = richtig_b / gesamt_b * 100 if gesamt_b else 0.0
    print(f"  {richtig_b}/{gesamt_b} richtig = {quote_b:.1f} %")

    # ---- Bericht ---------------------------------------------------------
    zeilen = [
        "# Messergebnisse",
        "",
        "Diese Datei wird von `tools/evaluate.py` erzeugt. Nicht von Hand ändern.",
        "",
        "## Version A — eigenes Modell",
        "",
        f"Trainiert nach dem Teachable-Machine-Verfahren auf {bericht['parameter']:,} Parametern, "
        f"{bericht['epochen']} Epochen, Lernrate {bericht['lernrate']}.".replace(",", "."),
        "",
        f"- Bilder insgesamt: {sum(v['gesamt'] for v in bericht['bilder'].values())}",
        f"- Training / Validierung: {sum(v['training'] for v in bericht['bilder'].values())} / "
        f"{sum(v['validierung'] for v in bericht['bilder'].values())}",
        f"- **Trefferquote auf ungesehenen Bildern: {quote_a:.1f} %** ({richtig}/{gesamt_a})",
        f"- Ø Konfidenz: {np.mean(konfidenzen) * 100:.1f} %",
        "",
        "| Klasse | richtig | gesamt | Quote |",
        "|---|---|---|---|",
    ]
    for klasse in sorted(pro_klasse_a):
        treffer, anzahl = pro_klasse_a[klasse]
        zeilen.append(f"| {klasse} | {treffer} | {anzahl} | {treffer / anzahl * 100:.0f} % |")
    if fehler:
        zeilen += ["", "Häufigste Verwechslungen: " +
                   ", ".join(f"{paar} ({anzahl}×)" for paar, anzahl in fehler.most_common(3))]

    zeilen += [
        "",
        "## Version B — vortrainiertes Modell",
        "",
        "Gemessen auf EuroSAT-Testbildern, also auf dem Maßstab, auf dem das Modell "
        "trainiert wurde (64 × 64 Pixel = 640 m Kantenlänge).",
        "",
        f"- **Trefferquote: {quote_b:.1f} %** ({richtig_b}/{gesamt_b})",
        "",
        "| Klasse | richtig | gesamt | Quote |",
        "|---|---|---|---|",
    ]
    for klasse in LABELS_B:
        if klasse in pro_klasse_b:
            treffer, anzahl = pro_klasse_b[klasse]
            zeilen.append(f"| {LABELS_B_DE[klasse]} | {treffer} | {anzahl} | "
                          f"{treffer / anzahl * 100:.0f} % |")

    zeilen += [
        "",
        "## Was die Zahlen bedeuten — und was nicht",
        "",
        "Beide Modelle wurden auf ihren eigenen Testdaten gemessen, nicht auf denselben Bildern.",
        "Das ist Absicht: Version B kennt nur den EuroSAT-Maßstab (640 m), die selbst erzeugten",
        "Kacheln von Version A sind 2.240 m breit. Ein gemeinsamer Test wäre kein fairer",
        "Vergleich, sondern eine Messung des Maßstabsunterschieds.",
        "",
        "Vergleichbar sind deshalb die **Bedingungen**: Version A hat rund",
        f"{sum(v['gesamt'] for v in bericht['bilder'].values())} eigene Bilder und fünf Klassen,",
        "Version B hat 27.000 Bilder und zehn Klassen. Die Differenz der Trefferquoten ist",
        "der Preis für den kleineren Datensatz — nicht für schlechtere Arbeit.",
    ]
    ZIEL.write_text("\n".join(zeilen) + "\n", encoding="utf-8")
    print(f"\nGeschrieben: {ZIEL}")


if __name__ == "__main__":
    main()
