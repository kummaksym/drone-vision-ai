# Drone Vision AI

Zwei Bildklassifikatoren in einer Streamlit-App, gebaut für die Klausurersatzleistung
Informatik (Q1b). Beide Modelle sind in derselben Oberfläche nutzbar, damit sie unter
identischen Bedingungen verglichen werden können.

| | Version A | Version B |
|---|---|---|
| Ansatz | eigenes Modell, selbst trainiert | vortrainiertes Modell, fremde Gewichte |
| Training | Teachable Machine (Google) | ResNet-50, ImageNet-Vortraining, dann Fine-Tuning auf EuroSAT RGB |
| Backbone | MobileNetV2 (width 0.5) | ResNet-50 |
| Klassen | 5: Flughafen, Wald, Stadt, Ölraffinerie, Fluss | 10 Landnutzungsklassen (EuroSAT) |
| Eingabe | 224 × 224, Pixelwerte −1 … 1 | 224 × 224, ImageNet-Normierung |
| Format | `models/version_a_mobilenetv2.onnx` (2,1 MB) | Hugging Face Hub, Download beim ersten Start |
| Parameter | 538.808 | 23,5 Mio. |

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
│   └── build_dataset.py               Trainingsdaten aus OSM + Sentinel-2
└── docs/
    └── vergleich.md                   Vorlage für das Testprotokoll
```

## Trainingsdaten für Version A erzeugen

Die Bilder für Version A kommen aus OpenStreetMap (Positionen) und Sentinel-2
(Bilddaten). Beides ist frei und ohne API-Key nutzbar, jedes Bild ist damit belegbar.

```bash
pip install rasterio
python tools/build_dataset.py --klasse Wald --anzahl 300
```

| Klasse | OSM-Filter | Fenster |
|---|---|---|
| Flughafen | `aeroway=aerodrome` | 256 px |
| Wald | `natural=wood` | 224 px |
| Stadt | `landuse=residential` | 224 px |
| Oelraffinerie | `landuse=industrial` + `industrial=refinery|oil` | 224 px |
| Fluss | `waterway=river` | 224 px |

Ergebnis: `dataset/<klasse>/*.jpg` plus `dataset/sources.csv` mit OSM-ID, Koordinaten,
Sentinel-2-Szene, Aufnahmedatum, Wolkenanteil, Auflösung und Lizenz je Bild.
Diese Tabelle gehört in die Dokumentation.

Filter und Fenstergröße lassen sich überschreiben, um Klassen zu schärfen:

```bash
python tools/build_dataset.py --klasse Flughafen --anzahl 100 \
  --tag '["aerodrome:type"~"international|regional"]' --pixel 320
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
   Vorhersagen, Konfidenzen und der Übereinstimmung.
5. Das Feedback-Archiv lässt sich als ZIP exportieren (CSV + Bilder) und in die
   Dokumentation übernehmen.

## Modellquellen und Lizenzen

**Version A – eigenes Modell.**
Trainiert über Teachable Machine (Google LLC) auf eigenen, selbst zusammengestellten
Satelliten- und Drohnenaufnahmen. Export als Keras-Modell (`keras_model.h5`, Keras 2.4),
Architektur: MobileNetV2 (width 0.5) als eingefrorener Feature-Extraktor, Global Average
Pooling, `Dense(100, relu)`, `Dense(5, softmax)`.
Die Gewichte sind Eigentum des Projektteams. Die ONNX-Datei wurde daraus erzeugt
(`tf2onnx`, Opset 13) und gegen die Keras-Ausgabe geprüft: maximale Abweichung 8,7 × 10⁻¹⁰.

> Hinweis zur Trainingsdatenmenge: Teachable Machine arbeitet mit wenigen hundert Bildern
> pro Klasse. Das begrenzt die Genauigkeit – genau das ist ein Ergebnis des Vergleichs.

**Version B – vortrainiertes Modell.**
`cm93/resnet50-eurosat` auf Hugging Face: https://huggingface.co/cm93/resnet50-eurosat
Lizenz: **MIT**. ResNet-50, vortrainiert auf ImageNet-1k, fine-tuned auf EuroSAT RGB
(20 Epochen, AdamW, LR 3e-5, Batch 64). Quellcode des Trainings:
https://github.com/chathumal93/EuroSat-RGB-Classifiers

**Datensatz EuroSAT.**
Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and
Land Cover Classification*, IEEE JSTARS 2019. 27.000 Bilder aus Sentinel-2, 10 Klassen.
Lizenz: MIT. https://github.com/phelber/EuroSAT

**Verwendete Bibliotheken.** Streamlit, PyTorch/torchvision (BSD), timm (Apache 2.0),
onnxruntime (MIT), Hugging Face Hub (Apache 2.0), Pillow (MIT-CMU), pandas (BSD-3).

## Bekannte Grenzen

- **Auflösung ist die harte Grenze.** Sentinel-2 liefert 10 m pro Pixel. Große
  Verkehrsflughäfen sind als helle Rollbahnen erkennbar, kleine Segelflugplätze nicht –
  die Klasse „Flughafen“ ist damit nur teilweise trennscharf. Gleiches gilt für
  Raffinerien. Klassen, die bei 10 m sauber trennbar sind: Wald, Wohnbebauung,
  Wasser/Fluss, Ackerland, Industriefläche.
- Version A kennt nur fünf Klassen. Ein Waldbild kann nur als eine dieser fünf Klassen
  ausgegeben werden – auch wenn „Wald“ passt, ist die Aussage bei anderen Motiven wertlos.
- Version A hat wenige Trainingsbilder pro Klasse, Version B 2.700 pro Klasse.
- Die Klassenmengen überschneiden sich nur teilweise, ein direkter Genauigkeitsvergleich
  braucht deshalb Bilder, die in beiden Klassenschemata eine eindeutige Antwort haben.
- Auf Streamlit Community Cloud ist das Dateisystem flüchtig: gespeichertes Feedback
  geht bei einem Redeploy verloren. Vorher als ZIP sichern.

## Projektstatus

- [x] Version A eingebunden (Teachable-Machine-Modell, 5 Klassen)
- [x] Version B eingebunden (EuroSAT ResNet-50, 10 Klassen)
- [x] Umschalter und Vergleichsmodus in einer App
- [x] Feedback-Archiv mit CSV- und ZIP-Export
- [ ] Testprotokoll mit festen Testbildern und echter Klasse (`docs/vergleich.md`)
- [ ] Trainingsdaten-Dokumentation für Version A (Anzahl Bilder pro Klasse, Quellen)
- [ ] Veröffentlichung (Streamlit Community Cloud)
