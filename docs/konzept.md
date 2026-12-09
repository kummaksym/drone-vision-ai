# Konzept

**Projekt:** Klassifikation von Satelliten- und Drohnenaufnahmen
**Fach:** Informatik, Q1b · Klausurersatzleistung
**Bearbeitung:** ____

## 1. Problem

Luft- und Satellitenbilder sind heute leicht verfügbar: Sentinel-2 liefert alle fünf Tage
kostenlos Aufnahmen der gesamten Erdoberfläche, Drohnen machen Bildserien im
Gelände. Die Bilder sind aber unstrukturiert – wer wissen will, ob eine Fläche Wald,
Acker, Siedlung oder Industrie ist, muss sie einzeln ansehen. Bei einigen hundert Bildern
ist das noch machbar, bei einigen tausend nicht mehr.

Gleichzeitig sind die Werkzeuge für Bildklassifikation für Außenstehende schwer
zugänglich: Man braucht Trainingsdaten, eine Trainingsumgebung und ein Verständnis
dafür, wie viel ein Modell überhaupt wissen kann.

## 2. Idee

Eine Web-App, die ein Bild entgegennimmt, eine Klasse vorhersagt und die Antwort
**begründbar macht**: mit Konfidenz, mit den zweit- und drittsichersten Klassen und mit
der Möglichkeit, die Vorhersage zu korrigieren. Die Korrekturen werden gespeichert,
sodass daraus ein Protokoll entsteht, wie zuverlässig das Modell tatsächlich arbeitet.

Der Kern der Idee ist der **Vergleich zweier Wege**, dieselbe Aufgabe zu lösen:

| | Version A | Version B |
|---|---|---|
| Modell | selbst trainiert mit Teachable Machine | vortrainiertes ResNet-50 (EuroSAT) |
| Trainingsdaten | eigene, selbst zusammengestellte Bilder | 27.000 Bilder des EuroSAT-Datensatzes |
| Klassen | 5, selbst festgelegt | 10, vorgegeben |
| Aufwand | Datensammlung + Training selbst gemacht | Modell laden, einbinden |
| Kontrolle | volle Kontrolle über Klassen und Daten | keine, nur Nutzung |

Diese Gegenüberstellung ist der eigentliche Erkenntnisgewinn: *Was kostet es, ein
eigenes Modell zu bauen, und was gewinnt man dabei?*

## 3. Zielgruppe

**Primär:** Schülerinnen und Schüler sowie Lehrkräfte, die für ein Projekt schnell
herausfinden wollen, ob eine Fläche bewaldet, bebaut oder landwirtschaftlich genutzt ist,
ohne ein Modell selbst zu trainieren. Sekundarstufe II, kein Vorwissen in Machine Learning.

**Sekundär:** Personen, die einen Einstieg in Bildklassifikation suchen und den
Unterschied zwischen „eigenes Modell" und „vortrainiertes Modell" an einem konkreten
Beispiel nachvollziehen wollen.

**Nicht Zielgruppe:** Fachanwender mit Genauigkeitsanforderungen (Kataster, Fernerkundung
im Produktivbetrieb). Die App ist ein Lernwerkzeug, kein Messinstrument.

## 4. Warum eine App und nicht ein Skript

Ein Skript würde dieselbe Vorhersage liefern. Eine App ist hier aus drei Gründen das
passende Mittel:

1. **Bilder lassen sich ohne Umwege prüfen.** Der Vergleich zwischen Bild und Vorhersage
   ist die eigentliche Tätigkeit – dafür braucht es eine Ansicht, nicht eine Konsole.
2. **Bewertungen müssen festgehalten werden.** Für den Modellvergleich braucht es ein
   Protokoll mit echter Klasse. Das ist in einer Oberfläche ein Klick, in einem Skript
   eine Handarbeit in einer CSV-Datei.
3. **Die Zielgruppe hat kein Python.** Wer die App benutzt, soll kein venv einrichten.

## 5. Grenzen (bewusst benannt)

- **Auflösung.** Sentinel-2 löst 10 m pro Pixel auf. Ein Auto ist damit ein Pixel, ein
  Rollfeld vier. Klassen, die von feinen Strukturen abhängen (Flughafen, Raffinerie),
  sind nur bei großen Anlagen erkennbar. Deshalb wurden die Klassen von Version A auf
  Wald, Wohngebiet, Ackerland, Industrie und Wasser festgelegt.
- **Keine Ortung, keine Zeit.** Die App sagt, *was* zu sehen ist, nicht *wo* oder *wann*.
- **Fünf gegen zehn Klassen.** Version A kann nur fünf Antworten geben; ein Bild, das
  nicht in dieses Schema passt, wird trotzdem einer der fünf Klassen zugeordnet.
- **Keine Garantie.** Die Konfidenz ist die Selbsteinschätzung des Modells, kein
  Messwert. Sie kann hoch sein und trotzdem falsch.
- **Flüchtiger Speicher** bei Veröffentlichung auf Streamlit Community Cloud: Feedback
  muss vor einem Redeploy als ZIP gesichert werden.

## 6. Abgrenzung

Nicht Teil des Projekts: Kartierung, Objekterkennung (mehrere Objekte pro Bild),
Positionsbestimmung, Änderungsdetektion über Zeitreihen. Das wären eigene Aufgaben mit
eigenem Datenbedarf.
