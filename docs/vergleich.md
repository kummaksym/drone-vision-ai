# Testprotokoll: Version A gegen Version B

Ziel: Beide Modelle unter fairen, dokumentierten Bedingungen vergleichen. Die Tabelle
wird aus den Ergebnissen der App gefüllt, nicht geschätzt.

## 0. Bereits gemessene Werte

`tools/evaluate.py` hat die Modelle auf ihren eigenen Testdaten gemessen:

| | Version A | Version B |
|---|---|---|
| Trefferquote | 71,1 % (91/128) | 82,5 % (165/200) |
| Testdaten | eigene Bilder, nicht im Training | EuroSAT-Testbilder |

Vollständige Tabellen je Klasse: `docs/vergleich-ergebnisse.md`.
Das Protokoll unten ist für die **Vorführung in der App** gedacht, mit eigenen Bildern.

## 1. Testbedingungen

Vor dem Test festlegen und danach nicht mehr ändern.

| Punkt | Festlegung |
|---|---|
| Testbilder | 100 Stück, 20 pro Klasse |
| Auswahl | zufällig aus dem Datensatz von Version A, Startwert: 42 |
| Echte Klasse | vorab im Dateinamen notiert, dem Testenden beim Hochladen nicht bekannt |
| Bildgröße | unverändert, keine manuelle Bearbeitung, keine Drehung |
| Modelle | Version A und Version B, gleiches Bild, gleiche Sitzung |
| Ausgewertet | Top-1-Vorhersage |
| Datum | ____ |

Die Testbilder sind **nicht** die Trainingsbilder von Version A. Wer mit denselben
Bildern trainiert und testet, misst nur die Fähigkeit zum Auswendiglernen.

## 2. Klassenpaare

Nur diese fünf Paare werden verglichen. Version B kennt fünf weitere Klassen, die
Version A nicht unterscheiden kann; Bilder dieser Klassen sind hier nicht verwendbar.
Bei „Wasser“ gelten für Version B beide Antworten (River und Sea Lake) als richtig, weil
EuroSAT Flüsse und Seen trennt, Version A aber nicht.

| Version A | Version B (EuroSAT) |
|---|---|
| Wald | Forest |
| Wohngebiet | Residential |
| Ackerland | Annual Crop |
| Industrie | Industrial |
| Wasser | River **oder** Sea Lake |

## 3. Durchführung

1. Testbilder nach Klasse sortiert in Ordnern ablegen (`test/Wald/*.jpg` usw.).
2. In der App den Modus „Vergleich A + B" wählen.
3. Bilder klassenweise hochladen, echtes Label im Feld „Echte Klasse" auswählen.
4. Nach jedem Durchgang „Testprotokoll als CSV" herunterladen und ablegen.

## 4. Ergebnis

| # | Datei | Echte Klasse | A: Vorhersage | A: korrekt | A: Konfidenz | B: Vorhersage | B: korrekt | B: Konfidenz |
|---|---|---|---|---|---|---|---|---|
| 1 | | | | | | | | |
| 2 | | | | | | | | |

(Die vollständige Tabelle kommt aus dem CSV-Export der App.)

## 5. Auswertung

| Kennzahl | Version A | Version B |
|---|---|---|
| Trefferquote gesamt | | |
| Trefferquote Wald | | |
| Trefferquote Wohngebiet | | |
| Trefferquote Ackerland | | |
| Trefferquote Industrie | | |
| Trefferquote Wasser | | |
| Ø Konfidenz bei richtiger Antwort | | |
| Ø Konfidenz bei falscher Antwort | | |
| Trainingsbilder pro Klasse | | 2.700 |
| Klassen | 5 | 10 |
| Parameter | 538.808 | 23,5 Mio. |
| Antwortzeit (CPU, Ø) | | |

## 6. Typische Verwechslungen

Je Modell zwei Beispiele nennen, mit Datei und Begründung, warum die Verwechslung
plausibel ist. Beispiele für erwartbare Fälle:

- **Ackerland ↔ Wohngebiet:** Neubaugebiete am Stadtrand haben große Grünflächen
  zwischen den Häusern; bei 10 m sieht beides ähnlich aus.
- **Industrie ↔ Wohngebiet:** Große Gewerbebauten mit begrünten Dächern.
- **Wasser ↔ Ackerland:** Flüsse sind im Sommer schmal und von Ufervegetation
  überwachsen; nach Regen führen sie Sedimente und werden braun.

## 7. Fazit

Kurz begründet: Welches Modell ist für welchen Zweck geeignet? Was kostet das eigene
Modell an Genauigkeit, was gewinnt es an Kontrolle über die Klassen? Wo versagt das
eigene Modell systematisch, und liegt das an den Daten oder am Verfahren?
