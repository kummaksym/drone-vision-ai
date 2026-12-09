# Testprotokoll: Version A gegen Version B

Ziel: Beide Modelle unter fairen, dokumentierten Bedingungen vergleichen.
Die Tabelle wird aus den Ergebnissen der App gefüllt, nicht geschätzt.

## Testbedingungen (vor dem Test festlegen und nicht mehr ändern)

| Punkt | Festlegung |
|---|---|
| Testbilder | ____ Stück, pro Klasse gleich viele |
| Auswahl | zufällig gezogen aus ____ , Zufallsstartwert: ____ |
| Echte Klasse | für jedes Bild vorab notiert, dem Testenden unbekannt (Blindtest) |
| Bildgröße | unverändert übernommen, keine manuelle Bearbeitung |
| Modell | Version A und Version B, gleiches Bild, gleiche Sitzung |
| Ausgewertet | Top-1-Vorhersage |
| Datum | ____ |

Wichtig: Die Klassenmengen unterscheiden sich (5 gegen 10). Für den Vergleich nur
Bilder verwenden, die in beiden Schemata eine eindeutige Entsprechung haben, oder
die Zuordnung in einer Spalte „erwartete Klasse A“ / „erwartete Klasse B“ festhalten.

## Ergebnistabelle

| # | Datei | echte Klasse | A: Vorhersage | A: korrekt | A: Konfidenz | B: Vorhersage | B: korrekt | B: Konfidenz |
|---|---|---|---|---|---|---|---|---|
| 1 | | | | | | | | |
| 2 | | | | | | | | |
| 3 | | | | | | | | |

## Auswertung

| Kennzahl | Version A | Version B |
|---|---|---|
| Trefferquote (Top-1) | | |
| Ø Konfidenz bei richtiger Antwort | | |
| Ø Konfidenz bei falscher Antwort | | |
| Trainingsbilder pro Klasse | | 2.700 |
| Klassen | 5 | 10 |
| Antwortzeit | | |

## Typische Fehler

Welche Klassen wurden verwechselt? Jeweils ein Beispielbild nennen und begründen,
warum die Verwechslung plausibel ist (z. B. ähnliche Textur, ähnlicher Maßstab).

## Fazit

Kurz begründet: Welches Modell ist für welchen Zweck geeignet? Was kostet das eigene
Modell an Genauigkeit, was gewinnt es an Kontrolle über die Klassen?
