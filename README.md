# Drone Vision AI

Zwei Bildklassifikatoren in einer Streamlit-App, gebaut für die Klausurersatzleistung
Informatik (Q1b). Beide Modelle sind in derselben Oberfläche nutzbar, damit sie unter
identischen Bedingungen verglichen werden können.

| | Version A | Version B |
|---|---|---|
| Ansatz | eigenes Modell, selbst trainiert | vortrainiertes Modell, fremde Gewichte |
| Training | Teachable Machine (Google), lokal im Browser | ResNet-50, ImageNet-Vortraining, dann Fine-Tuning auf EuroSAT RGB |
| Backbone | MobileNetV2 (width 0.5) | ResNet-50 |
| Klassen | 5: Wald, Wohngebiet, Ackerland, Industrie, Wasser | 10 Landnutzungsklassen (EuroSAT) |
| Eingabe | 224 × 224, Pixelwerte −1 … 1 | 224 × 224, ImageNet-Normierung |
| Format | `models/version_a_mobilenetv2.onnx` (2,1 MB) | Download von Hugging Face beim ersten Start |
| Parameter | 538.808 | 23,5 Mio. |
| Trainingsbilder | ~150 pro Klasse | 2.700 pro Klasse |

> **Stand des Modells:** `models/version_a_mobilenetv2.onnx` ist noch der erste
> Trainingslauf mit den Klassen Flughafen, Wald, Stadt, Ölraffinerie, Fluss
> (`models/labels_version_a.txt`). Der Datensatz für die oben genannte Klassenwahl ist
> gebaut, das Modell dafür aber noch nicht trainiert. Nach dem Training in Teachable
> Machine beide Dateien ersetzen – die Klassenliste muss zur Modellausgabe passen,
> sonst meldet die App einen Fehler.

## Dateien

```text
drone-vision-ai/
├── app.py                             Streamlit-Oberfläche, beide Modelle, Feedback-Archiv
├── requirements.txt                   Abhängigkeiten
├── models/
│   ├── keras_model.h5                 Original-Export aus Teachable Machine (Referenz)
│   ├── version_a_mobilenetv2.onnx     dasselbe Modell als ONNX (von der App genutzt)
│   └── labels_version_a.txt           Klassenreihenfolge von Version A
├── assets/
│   ├── drone_banner.png
│   └── flecktarn.jpg                  Hintergrundbild
├── tools/
│   ├── build_dataset.py               Trainingsdaten aus OSM + Sentinel-2
│   └── convert_model.py               Teachable-Machine-Export nach ONNX umwandeln
└── docs/
    ├── konzept.md                     Problem, Idee, Zielgruppe, Grenzen
    ├── design.md                      Persona, Bedürfnisse, Designentscheidungen
    ├── dokumentation.md               Umsetzung, Schwierigkeiten, Reflexion KI-Einsatz
    └── vergleich.md                   Testprotokoll für den Modellvergleich
```

## Lokal starten

Python 3.12 wird benötigt (Version A läuft über ONNX, deshalb kein TensorFlow).

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Die App ist danach unter `http://localhost:8501` erreichbar.

Beim ersten Start lädt Version B rund 100 MB Gewichte von Hugging Face. Ohne Internet
steht nur Version A zur Verfügung. Für Vorführungen ohne Netz vorher einmal starten –
danach liegen die Gewichte im Cache (`~/.cache/huggingface`).

## Bedienung

1. In der Seitenleiste ein Modell wählen: Version A, Version B oder „Vergleich A + B“.
2. Ein oder mehrere Bilder hochladen.
3. Ergebnis prüfen und mit **Bestätigen** oder **Korrektur speichern** bewerten.
4. Im Vergleichsmodus erscheint unter den Ergebnissen eine Tabelle mit beiden
   Vorhersagen, Konfidenzen und – wenn eine echte Klasse angegeben wurde – der
   Trefferquote pro Modell. Die Tabelle lässt sich als CSV sichern.
5. Das Feedback-Archiv lässt sich als ZIP exportieren (CSV + Bilder).

## Trainingsdaten für Version A erzeugen

Die Bilder für Version A kommen aus OpenStreetMap (Positionen) und Sentinel-2
(Bilddaten). Beides ist frei und ohne API-Key nutzbar, jedes Bild ist damit belegbar.

```bash
pip install -r requirements.txt

# Variante 1: Positionen aus einem OSM-Extrakt (empfohlen, keine Ratenbegrenzung)
curl -L -o brandenburg.osm.pbf \
  https://download.geofabrik.de/europe/germany/brandenburg/brandenburg-latest.osm.pbf
python tools/build_dataset.py --klasse Wald --anzahl 150 --pbf brandenburg.osm.pbf

# Variante 2: Positionen über die Overpass-API (kein Download, aber rate-limited)
python tools/build_dataset.py --klasse Wald --anzahl 150
```

| Klasse | OSM-Filter | Fenster |
|---|---|---|
| Wald | `natural=wood` | 224 px |
| Wohngebiet | `landuse=residential` | 224 px |
| Ackerland | `landuse=farmland` | 224 px |
| Industrie | `landuse=industrial` | 224 px |
| Wasser | `natural=water` | 224 px |

Ergebnis: `dataset/<klasse>/*.jpg` plus `dataset/sources.csv` mit OSM-ID, Koordinaten,
Sentinel-2-Szene, Aufnahmedatum, Wolkenanteil, Auflösung und Lizenz je Bild. Diese
Tabelle gehört in die Dokumentation.

Die Extrakt-Variante ist die zuverlässige: Die öffentliche Overpass-API sperrt nach
einigen Dutzend Abfragen die Verbindung, und die freien Ausweich-Server sind
unzuverlässig. Ein Bundesland-Extrakt (Brandenburg ~285 MB) reicht für alle fünf
Klassen mit einigen tausend Kandidaten.

Jede Klasse hat eine Mindestgröße (`min_km`): Objekte, deren Fläche kleiner ist als die
Bildkachel, werden verworfen, weil das Bild dann überwiegend die Umgebung zeigt. Filter
und Fenstergröße lassen sich überschreiben:

```bash
python tools/build_dataset.py --klasse Flughafen --anzahl 100 \
  --tag '["aerodrome:type"~"international|regional"]' --pixel 320
```

## Version A neu trainieren und einbinden

1. Bilder aus `dataset/<klasse>/` in Teachable Machine hochladen (Bildprojekt,
   224 × 224, Normalisierung −1 … 1) und trainieren.
2. Modell exportieren: TensorFlow → Keras (`keras_model.h5`), Labels als `labels.txt`.
3. Beides in `models/` ablegen und umwandeln:

```bash
python3.11 -m venv .venv-tf && source .venv-tf/bin/activate
pip install "tensorflow-cpu==2.15.1" tf2onnx "onnx==1.16.2"
python tools/convert_model.py --h5 models/keras_model.h5
```

Das Skript prüft automatisch, ob die ONNX-Ausgabe mit der Keras-Ausgabe übereinstimmt,
und ob die Zahl der Labels zur Zahl der Modellausgaben passt.

## Modellquellen und Lizenzen

**Version A – eigenes Modell.**
Trainiert über Teachable Machine (Google LLC), lokal im Browser auf eigenen,
aus Sentinel-2 zusammengestellten Bildern. Export als Keras-Modell
(`keras_model.h5`, Keras 2.4), Architektur: MobileNetV2 (width 0.5) als eingefrorener
Feature-Extraktor, Global Average Pooling, `Dense(100, relu)`, `Dense(5, softmax)`.
Die Gewichte sind Eigentum des Projektteams. Die ONNX-Datei wurde daraus erzeugt
(`tf2onnx`, Opset 13) und gegen die Keras-Ausgabe geprüft: maximale Abweichung
8,7 × 10⁻¹⁰.

**Version B – vortrainiertes Modell.**
`cm93/resnet50-eurosat` auf Hugging Face: https://huggingface.co/cm93/resnet50-eurosat
Lizenz: **MIT**. ResNet-50, vortrainiert auf ImageNet-1k, fine-tuned auf EuroSAT RGB
(20 Epochen, AdamW, LR 3e-5, Batch 64). Quellcode des Trainings:
https://github.com/chathumal93/EuroSat-RGB-Classifiers

**Datensätze.**
EuroSAT: Helber et al., 2019, 27.000 Sentinel-2-Bilder, 10 Klassen, MIT-Lizenz.
https://github.com/phelber/EuroSAT
Sentinel-2 L2A über Earth Search (element84 / AWS Open Data), Copernicus-Lizenz,
Quellenangabe ESA. OpenStreetMap: Mitwirkende, ODbL 1.0.

**Bibliotheken.** Streamlit (Apache 2.0), PyTorch/torchvision (BSD), timm (Apache 2.0),
onnxruntime (MIT), rasterio (BSD), Hugging Face Hub (Apache 2.0), Pillow (MIT-CMU),
pandas (BSD-3).

## Bekannte Grenzen

- **Auflösung ist die harte Grenze.** Sentinel-2 liefert 10 m pro Pixel. Große
  Verkehrsflughäfen sind als helle Rollbahnen erkennbar, kleine Segelflugplätze nicht.
  Deshalb wurden Klassen gewählt, die eine 2,2-km-Kachel überwiegend ausfüllen: Wald,
  Wohnbebauung, Ackerland, Industrie, Wasser. Flüsse als Linien sind bei 10 m nicht
  darstellbar, deshalb steht „Wasser“ für Seen und breite Gewässer.
- Version A kennt nur fünf Klassen. Ein Bild, das nicht in dieses Schema passt, wird
  trotzdem einer der fünf Klassen zugeordnet.
- Version A hat rund 150 Trainingsbilder pro Klasse, Version B 2.700.
- Die Klassenmengen überschneiden sich nur teilweise; auswertbar sind die fünf Paare aus
  `docs/vergleich.md`.
- Auf Streamlit Community Cloud ist das Dateisystem flüchtig: gespeichertes Feedback
  geht bei einem Redeploy verloren. Vorher als ZIP sichern.

## Veröffentlichen (Streamlit Community Cloud)

1. Repository ist privat – Streamlit Cloud braucht Lesezugriff: beim Anlegen der App
   „GitHub-Konto verbinden" und diesem Repository Zugriff geben.
2. Auf https://share.streamlit.io „New app" → Repository, Branch `main`, Main file
   `app.py`.
3. Python-Version 3.12 wählen (in den Advanced settings), sonst schlägt die Installation
   von `onnxruntime` fehl.
4. Nach dem Deploy den Link ins README eintragen.

Der Ordner `feedback/` ist nicht Teil des Repositorys (siehe `.gitignore`) und auf der
Cloud flüchtig: gespeichertes Feedback geht bei einem Redeploy verloren, vorher als ZIP
sichern.

## Projektstatus

- [x] Version A eingebunden (Teachable-Machine-Modell als ONNX)
- [x] Version B eingebunden (EuroSAT ResNet-50)
- [x] Umschalter und Vergleichsmodus in einer App
- [x] Feedback-Archiv mit CSV- und ZIP-Export
- [x] Trefferquote je Modell bei angegebener echter Klasse, CSV-Export
- [x] Trainingsdaten-Pipeline mit Quellenprotokoll
- [x] Konzept, Design, Dokumentation, Testprotokoll
- [ ] Version A mit dem neuen Datensatz in Teachable Machine trainieren
- [ ] Testprotokoll mit 100 Bildern ausfüllen
- [ ] Veröffentlichung (Streamlit Community Cloud)
