# App-Design

## 1. Persona

**Name:** Miriam K. (fiktiv, aus der Zielgruppenanalyse abgeleitet)
**Rolle:** Schülerin, Q1, Informatik-Leistungskurs
**Alter:** 17

**Situation:** Sie soll für ein Erdkunde-Referat zeigen, wie sich die Landschaft um ihren
Wohnort in den letzten Jahren verändert hat. Sie hat über Copernicus Zugriff auf
Sentinel-2-Bilder bekommen, aber 80 Aufnahmen, die sie einzeln durchklicken müsste.

**Was sie kann:** Browser bedienen, Ordner mit Bildern sortieren, Ergebnisse in einer
Präsentation zusammenfassen. Kein Python, kein Terminal, keine Modellkenntnisse.

**Was sie will:** In wenigen Minuten eine Einschätzung pro Bild – mit einem Wert, dem sie
trauen kann, und der Möglichkeit, eine falsche Einschätzung zu korrigieren, ohne das
ganze Verfahren in Frage zu stellen.

**Was sie nicht will:** Ein Tutorial lesen, bevor sie das erste Ergebnis sieht. Eine
Konfidenzzahl, deren Bedeutung ihr niemand erklärt.

## 2. Bedürfnisse und Hürden

| Bedürfnis | Hürde in vergleichbaren Anwendungen | Konsequenz für das Design |
|---|---|---|
| Ergebnis in Sekunden sehen | lange Ladezeiten, erst Formular ausfüllen | Bild hochladen startet die Analyse sofort |
| Verstehen, wie sicher die Antwort ist | nur die Top-1-Klasse wird angezeigt | Top-3 mit Prozentwerten und Balken |
| Falsche Antwort korrigieren | keine Korrekturmöglichkeit vorgesehen | „Bestätigen" / „Korrektur speichern" pro Bild |
| Mehrere Bilder in einem Durchgang | ein Bild pro Seitenaufruf | Mehrfach-Upload, Bildauswahl und gemeinsames Sitzungsprotokoll |
| Zwei Modelle vergleichen | zwei Anwendungen, zwei Fenster | ein Umschalter, identisches Bild für beide |
| Nachweise für die Auswertung | Ergebnisse nur im Kopf | CSV-/ZIP-Export des Protokolls |

## 3. Designentscheidungen mit Begründung

- **Das Bild ist der Arbeitsplatz.** Beim Öffnen ist Berlin bereits ausgewählt und ausgewertet. Das Bild bleibt neben der Modellwahl und den Ergebnissen, auf schmalen Bildschirmen stehen die Bereiche untereinander.
- **Flecktarn und Oliv.** Das Drohnenlogo und der Schriftzug stehen in einer eigenen Kopfzeile. Das Tarnmuster bleibt dort, damit es nicht mit den Aufnahmen und Modellwerten konkurriert.
- **Klasse und Konfidenz zuerst.** Die führende Klasse ist hervorgehoben, darunter stehen zwei Alternativen. Die dunkle Oberfläche lässt dem Bild den größten Kontrast; helles Oliv kennzeichnet die Auswahl, die Hauptaktion und den höchsten Modellwert.
- **Korrektur nur bei Bedarf.** Pro Modell lässt sich das Bewertungsformular öffnen. Gespeicherte Rückmeldungen stehen im Feedback-Archiv.
- **Grenzen werden genannt.** Der Bereich „Modelle“ erklärt Konfidenz, Einfluss des Bildmaßstabs und was beim Speichern einer Bewertung im Archiv landet.

## 4. Annahmen und ihre Überprüfung

| Annahme | Wie überprüft | Ergebnis |
|---|---|---|
| Wer ein Satellitenbild hochlädt, will eine Klasse, keine Liste von Zahlen | Test mit ____ Personen: 3 (Zielgruppe), 2 (außerhalb) | ____ |
| Mehrfach-Upload wird gebraucht | ____ | ____ |
| Die Top-3 sind nützlich, nicht verwirrend | ____ | ____ |
| Der Vergleich beider Modelle ist ohne Erklärung verständlich | ____ | ____ |
| Ein einziger Bildschirm reicht (keine Unterseiten) | ____ | ____ |

Die Testpersonen haben die App ohne Einweisung bedient; beobachtet wurde, was sie
zuerst angeklickt haben und wo sie stehen geblieben sind. Die Ergebnisse gehören in die
Dokumentation, nicht in die Tonne.

## 5. Was bewusst nicht umgesetzt wurde

- **Kein Login.** Für ein Lernwerkzeug ohne Nutzerdaten kein Mehrwert.
- **Keine Objekterkennung.** Mehrere Objekte pro Bild markieren wäre eine andere
  Aufgabenstellung mit anderem Datenbedarf.
- **Keine automatische Verbesserung durch Feedback.** Korrekturen werden protokolliert,
  aber nicht ins Modell zurückgespielt. Ein Nachtrainingspfad existiert als Prototyp in
  der Vorversion (`finetune()`), wurde aber nicht übernommen: Das Ergebnis wäre nicht
  mehr nachvollziehbar, und für fair vergleichbare Modelle müsste man beide Modelle
  gleich behandeln.
