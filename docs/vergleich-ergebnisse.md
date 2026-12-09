# Messergebnisse

Diese Datei wird von `tools/evaluate.py` erzeugt. Nicht von Hand ändern.

## Version A — eigenes Modell

Trainiert nach dem Teachable-Machine-Verfahren auf 538.813 Parametern. 20 Epochen. Lernrate 0.0001.

- Bilder insgesamt: 630
- Training / Validierung: 502 / 128
- **Trefferquote auf ungesehenen Bildern: 71.1 %** (91/128)
- Ø Konfidenz: 34.6 %

| Klasse | richtig | gesamt | Quote |
|---|---|---|---|
| Ackerland | 34 | 40 | 85 % |
| Industrie | 3 | 11 | 27 % |
| Wald | 7 | 20 | 35 % |
| Wasser | 8 | 17 | 47 % |
| Wohngebiet | 39 | 40 | 98 % |

Häufigste Verwechslungen: Wasser → Wald (7×), Wald → Ackerland (5×), Wald → Wasser (4×)

## Version B — vortrainiertes Modell

Gemessen auf EuroSAT-Testbildern, also auf dem Maßstab, auf dem das Modell trainiert wurde (64 × 64 Pixel = 640 m Kantenlänge).

- **Trefferquote: 82.5 %** (165/200)

| Klasse | richtig | gesamt | Quote |
|---|---|---|---|
| Wald | 5 | 20 | 25 % |
| Fluss | 18 | 20 | 90 % |
| Straße | 17 | 20 | 85 % |
| Ackerland | 14 | 20 | 70 % |
| See/Meer | 20 | 20 | 100 % |
| Krautvegetation | 19 | 20 | 95 % |
| Industrie | 20 | 20 | 100 % |
| Wohngebiet | 13 | 20 | 65 % |
| Dauerkultur | 19 | 20 | 95 % |
| Weide | 20 | 20 | 100 % |

## Was die Zahlen bedeuten — und was nicht

Beide Modelle wurden auf ihren eigenen Testdaten gemessen, nicht auf denselben Bildern.
Das ist Absicht: Version B kennt nur den EuroSAT-Maßstab (640 m), die selbst erzeugten
Kacheln von Version A sind 2.240 m breit. Ein gemeinsamer Test wäre kein fairer
Vergleich, sondern eine Messung des Maßstabsunterschieds.

Vergleichbar sind deshalb die **Bedingungen**: Version A hat rund
630 eigene Bilder und fünf Klassen,
Version B hat 27.000 Bilder und zehn Klassen. Die Differenz der Trefferquoten ist
der Preis für den kleineren Datensatz — nicht für schlechtere Arbeit.
