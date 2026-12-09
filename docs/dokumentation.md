# Dokumentation

## 1. Ideenfindung

Der Ausgangspunkt war die Frage, wie Drohnenaufnahmen automatisch ausgewertet werden
können. Beim ersten Versuch bestand die Anwendung aus einer Oberfläche ohne Funktion –
Bild hochladen, Vorschau anzeigen, fertig. Der nächste Schritt war ein eigenes Modell
über Teachable Machine mit zwei Klassen. Erst danach kam die Idee, ein vortrainiertes
Modell gegenüberzustellen, weil damit die Frage beantwortbar wird, ob sich der Aufwand
für ein eigenes Modell überhaupt lohnt.

Der Weg war also nicht gradlinig, sondern eine Kette von Versuchen, bei der jeder
Versuch eine Frage beantwortet hat: Was kann die Oberfläche? Was kann ein eigenes
Modell mit wenigen Daten? Was kann ein Modell mit 27.000 Trainingsbildern?

## 2. Ziel

Eine Anwendung, die beide Modelle unter identischen Bedingungen zeigt, sodass der
Unterschied nachvollziehbar wird statt behauptet. Zweitrangig war Funktionsumfang;
wichtig war, dass jede Aussage über die Modelle belegt werden kann.

## 3. Aufbau

| Teil | Datei | Aufgabe |
|---|---|---|
| Oberfläche | `app.py` | Umschalter, Upload, Ergebnis, Feedback, Vergleichstabelle |
| Version A | `models/version_a_mobilenetv2.onnx` | eigenes Modell, 5 Klassen |
| Version B | Hugging Face `cm93/resnet50-eurosat` | vortrainiertes Modell, 10 Klassen |
| Datensatz | `tools/build_dataset.py` | Trainingsdaten aus OSM + Sentinel-2 |
| Testprotokoll | `docs/vergleich.md` | faire Bedingungen, Ergebnistabelle |
| Konzept / Design | `docs/konzept.md`, `docs/design.md` | Problembezug, Persona |

**Warum ONNX statt TensorFlow.** Das Teachable-Machine-Modell liegt als Keras-Datei vor
(`models/keras_model.h5`). TensorFlow 2.15 läuft nicht auf Python 3.12 und bringt rund
600 MB mit. Die Gewichte wurden deshalb einmalig mit `tf2onnx` nach ONNX übertragen
(Opset 13) und werden mit `onnxruntime` (20 MB) geladen. Gegenprobe: Die Ausgabe von
ONNX und Keras stimmt auf 8,7 × 10⁻¹⁰ überein, ist also identisch. Damit laufen beide
Modelle im selben Prozess, was die Vergleichsbedingungen fair hält.

## 4. Trainingsdaten für Version A

Selbst zusammengestellte Bilder über eine offene Pipeline:

1. **Positionen** aus OpenStreetMap über die Overpass-API. Filter je Klasse:
   `natural=wood`, `landuse=residential`, `landuse=farmland`, `landuse=industrial`,
   `natural=water`.
2. **Bilder** aus Sentinel-2 L2A über die Earth-Search-STAC-API von element84. Gelesen
   wird nur ein Fenster von 224 × 224 Pixeln um die Position, direkt aus dem
   Cloud-Optimized-GeoTIFF (HTTP-Range-Requests, kein Download kompletter Szenen).
3. **Protokoll** in `dataset/sources.csv`: pro Bild OSM-ID, Koordinaten, Szene,
   Aufnahmedatum, Wolkenanteil, Bodenauflösung und Lizenz.

Ausschlusskriterien: Szenen mit mehr als 5 % Wolkenanteil; Positionen, die weniger als
1,5 Fensterbreiten auseinanderliegen (sonst fast identische Bilder).

**Umfang.** Am Ende: Wald 96, Wohngebiet 200, Ackerland 200, Industrie 53, Wasser 81
Bilder – 630 insgesamt, aufgeteilt in 502 Training und 128 Validierung. Jede Kachel ist
224 × 224 Pixel bei 10 m/Pixel, entspricht also 2,24 km Kantenlänge.

**Warum diese Klassen und nicht Flughafen/Raffinerie.** Sentinel-2 löst 10 m pro Pixel
auf. Ein Rollfeld ist rund 45 m breit, also vier bis fünf Pixel – große Verkehrsflughäfen
sind erkennbar, kleine Segelflugplätze nicht. Getestet mit sechs Flugplätzen aus
Brandenburg: Die Bilder zeigen überwiegend Felder und Wald mit einem schmalen hellen
Streifen. Eine Klasse, die nur bei großen Anlagen funktioniert, verfälscht die
Trefferquote. Deshalb wurden Klassen gewählt, die eine 2,2-km-Kachel überwiegend
ausfüllen und in EuroSAT eine Entsprechung haben. Aus demselben Grund heißt die
Wasserklasse nicht „Fluss“: Ein Fluss ist bei 10 m/Pixel eine Linie von wenigen Pixeln,
`waterway=river` liefert praktisch keine erkennbaren Bilder. `natural=water` (Seen und
breite Gewässer) füllt die Kachel.
- **Mindestgröße je Objekt.** Ein Waldstück von 300 m Kantenlänge verschwindet in einer
  2,2-km-Kachel. Jede Klasse hat deshalb eine Mindestgröße (`min_km`); kleinere Objekte
  werden verworfen. In Brandenburg allein bleiben dadurch nur 81 Wald- und 23
  Industriekandidaten – zu wenig, deshalb wurde der Datensatz aus dem
  Deutschland-Extrakt gebaut.

## 5. Schwierigkeiten und Lösungen

| Schwierigkeit | Ursache | Lösung |
|---|---|---|
| App lief, klassifizierte aber nicht | Erste Version war nur Oberfläche | Modell eingebunden, dann erst Oberfläche ausgebaut |
| TensorFlow 2.15 nicht installierbar | Python 3.12 auf dem Rechner | Übertragung nach ONNX, `onnxruntime` statt TensorFlow |
| Overpass antwortet mit 502 | Deutschlandweite Anfrage in einem Stück | Bounding-Box in 1,5°-Kacheln zerlegt, parallel abgefragt, Ausweich-Server |
| Nur 7 von 200 Bildern geladen | GDAL signierte S3-Anfragen und scheiterte ohne AWS-Zugangsdaten | `AWS_NO_SIGN_REQUEST=YES` im GDAL-Kontext |
| Datensatz brauchte Stunden | Cloud-Optimized-GeoTIFF pro Bild neu geöffnet (1,6 s + 3,8 s erster Lesezugriff) | Datensatz pro Thread offen halten, Zwischenspeicher aktiviert |
| Alle Trainingsbilder aus einer Region | Erste Kachel lieferte mehr Positionen als benötigt | Kacheln gemischt, anteilige Entnahme pro Kachel |
| Klassen von A und B nicht vergleichbar | 5 gegen 10 Klassen | Zuordnungstabelle im Code (`ENTSPRECHUNG`), nur gemeinsame Klassen auswerten |
| Trainingsbilder komplett schwarz | Manche Szenen liegen nur im „requester pays"-Bucket von AWS; anonyme Lesezugriffe liefern dort keine Fehlermeldung, sondern Nullwerte | Nur Szenen aus dem frei zugänglichen Bucket verwenden (`href` beginnt mit `https://`) und nach dem Lesen prüfen, ob das Bild überhaupt Inhalt hat |
| Overpass-API sperrt nach vielen Abfragen (Verbindung wird verweigert) | 42 Kacheln × 5 Klassen mit Wiederholungen | Positionen aus einem regionalen OSM-Extrakt lesen (`--pbf`), das ist lokal und ohne Ratenbegrenzung |
| **Version B beschriftete alle Klassen falsch** | Die Klassenreihenfolge wurde alphabetisch angenommen. Das Modell nutzt laut `label_names` in seiner `config.json` aber: Forest, River, Highway, AnnualCrop, SeaLake, HerbaceousVegetation, Industrial, Residential, PermanentCrop, Pasture | Reihenfolge aus der `config.json` übernehmen, nicht aus dem Gedächtnis. Danach stieg die Trefferquote von Version B von 0 % auf 82,5 % – der Fehler steckte seit der ersten Version in der App |
| Messung ergab 0 % für Version B | Testbilder waren 2.240 m breit, das Modell kennt nur 640 m (EuroSAT, 64 × 64 Pixel) | Jedes Modell auf seinem eigenen Maßstab messen und das im Bericht benennen |

## 6. Messergebnisse

Vollständig in `docs/vergleich-ergebnisse.md`, erzeugt von `tools/evaluate.py`:

| | Version A | Version B |
|---|---|---|
| Trefferquote | 71,1 % (91/128) | 82,5 % (165/200) |
| Schlechteste Klasse | Wald 35 % | Wald 25 % |
| Beste Klasse | Wohngebiet 98 % | Industrie, See, Weide 100 % |
| Ø Konfidenz | 34,6 % | – |

Auffällig: Beide Modelle haben ihre Schwäche bei **Wald**. Bei Version A liegt das an
der Datenlage – viele Kacheln enthalten Feldflächen, weil deutsche Wälder zerschnitten
sind. Bei Version B liegt es an der Klasse selbst: EuroSAT-Waldbilder sind sehr
unterschiedlich belichtet, das Modell verwechselt sie mit See/Meer (dunkle Flächen).

## 7. Reflexion des KI-Einsatzes

Beim Programmieren wurde ein KI-Assistent verwendet. Das ist hier offen dokumentiert,
weil die Bewertung genau das verlangt – und weil es Konsequenzen hatte, die benannt
werden müssen.

**Was der Assistent übernommen hat:** Struktur der Anwendung, die Übertragung des
Keras-Modells nach ONNX samt Gegenprobe, die Datensatz-Pipeline, Teile der
Textbausteine in dieser Dokumentation.

**Was nicht funktioniert hat:** Der Assistent hat mehrfach Dinge behauptet, die falsch
waren – etwa dass Teachable Machine in der Cloud trainiert (es trainiert lokal im
Browser) und dass eine RX-580-Grafikkarte für dieses Projekt nutzlos sei (im Browser
über Vulkan ist sie nutzbar). Beides wurde korrigiert. Lehre daraus: Aussagen des
Assistenten sind Vorschläge, keine Fakten; jede Behauptung muss am Code oder an einer
Messung geprüft werden.

**Was verifiziert wurde, bevor es als fertig galt:**

- Die ONNX-Datei liefert dieselben Werte wie das Keras-Original (Abweichung < 10⁻⁹).
- Die App läuft ohne Ausnahme durch, geprüft mit dem Test-Framework von Streamlit, auch
  nach Umschalten des Modus.
- Beide Modelle geben Wahrscheinlichkeiten aus, die sich zu 1 addieren.
- Die Trainingsbilder wurden gesichtet, nicht nur gezählt: Die ersten Flughafen-Bilder
  zeigten, dass die Klasse bei 10 m nicht tragfähig ist.

**Was der Assistent nicht leisten kann:** das Training in Teachable Machine, die
Entscheidung über die Klassen, das Ausfüllen des Testprotokolls mit echten Bildern und
die Verteidigung des Codes im Gespräch. Wer den Code nicht erklären kann, hat ihn nicht
gebaut – das ist der Punkt, an dem KI-Nutzung in einer Prüfungsleistung riskant wird.

**Regel für dieses Projekt:** KI für Struktur und Routinearbeit, eigene Kontrolle für
jede Zahl, die in der Dokumentation steht.

## 8. Quellen

- Teachable Machine, Google LLC: https://teachablemachine.withgoogle.com
  (Transfer Learning im Browser, Basisnetz MobileNetV2)
- EuroSAT: Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land
  Use and Land Cover Classification*, IEEE JSTARS 2019. 27.000 Bilder, Sentinel-2, 10
  Klassen, MIT-Lizenz. https://github.com/phelber/EuroSAT
- Modell Version B: `cm93/resnet50-eurosat`, Hugging Face, MIT-Lizenz.
  https://huggingface.co/cm93/resnet50-eurosat (Training: 20 Epochen, AdamW, LR 3e-5)
- Sentinel-2 L2A über Earth Search (element84 / AWS Open Data):
  https://earth-search.aws.element84.com/v1 · Copernicus-Daten, Quellenangabe ESA
- OpenStreetMap: Mitwirkende, ODbL 1.0. https://www.openstreetmap.org
- Bibliotheken: Streamlit (Apache 2.0), PyTorch (BSD), timm (Apache 2.0),
  onnxruntime (MIT), rasterio (BSD), Pillow (MIT-CMU)

## 9. Offene Punkte

- Testprotokoll mit eigenen Bildern in der App ausfüllen (die Messung aus
  `tools/evaluate.py` ist unabhängig davon, aber die App soll es vorführen können).
- Veröffentlichung auf Streamlit Community Cloud, Link im README.
- Persona-Annahmen aus `docs/design.md` mit Testpersonen überprüfen.
