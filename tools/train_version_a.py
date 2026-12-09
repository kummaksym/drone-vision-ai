"""Trainiert Version A nach dem Verfahren von Teachable Machine.

Warum nicht in Teachable Machine selbst: Das Training dort läuft als
TensorFlow.js im Browser-Tab (googlecreativelab/teachablemachine-community,
`libraries/image/src/teachable-mobilenet.ts`). Hier wird dasselbe Verfahren
nachgebaut, damit es reproduzierbar und versioniert ist:

    MobileNetV2 (alpha 0.35, ImageNet-Gewichte, eingefroren)
      → GlobalAveragePooling → Dense(100, relu) → Dense(n Klassen, softmax)
      → Adam, categorical cross-entropy

Das Basisnetz bleibt eingefroren, trainiert wird nur der Kopf – genau wie bei
Teachable Machine. Aufruf:

    .venv-tf/bin/python tools/train_version_a.py --klassen Wald Wohngebiet ...

Ergebnis:
    models/version_a_mobilenetv2.onnx   Modell für die App
    models/labels_version_a.txt          Klassen in Ausgabereihenfolge
    models/training_report.json          Epochen, Genauigkeit, Datenlage
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

DATEN_ORDNER = Path("dataset")
MODELLE = Path("models")
BILD_KANTE = 224
ALPHA = 0.35          # Standardwert von Teachable Machine v2
DENSE_UNITS = 100     # wie im Original
EPOCHEN = 20
LERNRATE = 0.0001


def lade_daten(klassen: list[str], kante: int, split: float, seed: int):
    """Bilder und Labels laden. Teachable Machine normalisiert auf -1 … 1."""
    random.seed(seed)
    x_train, y_train, x_val, y_val = [], [], [], []
    pro_klasse = {}
    split_dateien = {"training": [], "validierung": []}
    for index, klasse in enumerate(klassen):
        dateien = sorted((DATEN_ORDNER / klasse).glob("*.jpg"))
        if not dateien:
            raise SystemExit(f"Keine Bilder in {DATEN_ORDNER / klasse}")
        random.shuffle(dateien)
        grenze = int(len(dateien) * (1 - split))
        pro_klasse[klasse] = {"gesamt": len(dateien), "training": grenze,
                              "validierung": len(dateien) - grenze}
        for i, datei in enumerate(dateien):
            bild = Image.open(datei).convert("RGB").resize((kante, kante), Image.Resampling.BILINEAR)
            array = np.asarray(bild, dtype=np.float32) / 127.5 - 1.0
            ziel = index
            if i < grenze:
                x_train.append(array); y_train.append(ziel)
                split_dateien["training"].append(str(datei))
            else:
                x_val.append(array); y_val.append(ziel)
                split_dateien["validierung"].append(str(datei))
    return (np.stack(x_train), np.array(y_train),
            np.stack(x_val), np.array(y_val), pro_klasse, split_dateien)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--klassen", nargs="+", default=None,
                        help="Standard: alle Ordner in dataset/")
    parser.add_argument("--split", type=float, default=0.2, help="Anteil Validierung")
    parser.add_argument("--epochen", type=int, default=EPOCHEN)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        import tensorflow as tf
    except ImportError:
        raise SystemExit("TensorFlow fehlt – Skript im .venv-tf (Python 3.11) starten.")

    klassen = args.klassen or sorted(p.name for p in DATEN_ORDNER.iterdir() if p.is_dir())
    print(f"Klassen: {klassen}")

    (x_train, y_train, x_val, y_val, pro_klasse,
     split_dateien) = lade_daten(klassen, BILD_KANTE, args.split, args.seed)
    print(f"Training: {len(x_train)} Bilder · Validierung: {len(x_val)} Bilder")
    for klasse, zahlen in pro_klasse.items():
        print(f"  {klasse:12s} {zahlen['gesamt']:4d} Bilder "
              f"({zahlen['training']} Training / {zahlen['validierung']} Validierung)")

    basis = tf.keras.applications.MobileNetV2(
        input_shape=(BILD_KANTE, BILD_KANTE, 3), alpha=ALPHA,
        include_top=False, weights="imagenet",
    )
    basis.trainable = False

    modell = tf.keras.Sequential([
        basis,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(DENSE_UNITS, activation="relu"),
        tf.keras.layers.Dense(len(klassen), activation="softmax"),
    ])
    modell.compile(optimizer=tf.keras.optimizers.Adam(LERNRATE),
                   loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    modell.summary()

    start = time.time()
    verlauf = modell.fit(
        x_train, y_train, validation_data=(x_val, y_val),
        epochs=args.epochen, batch_size=16, verbose=2,
    )
    dauer = time.time() - start

    _, genauigkeit = modell.evaluate(x_val, y_val, verbose=0)
    print(f"\nValidierungsgenauigkeit: {genauigkeit * 100:.1f} %  ({dauer:.0f} s Training)")

    MODELLE.mkdir(parents=True, exist_ok=True)
    h5 = MODELLE / "version_a_trained.h5"
    modell.save(str(h5))
    (MODELLE / "labels_version_a.txt").write_text(
        "\n".join(f"{i} {k}" for i, k in enumerate(klassen)) + "\n", encoding="utf-8")

    bericht = {
        "verfahren": "Teachable Machine (nachgebaut): MobileNetV2 alpha 0.35 eingefroren, "
                     "GAP, Dense(100, relu), Dense(n, softmax), Adam, categorical CE",
        "quelle": "googlecreativelab/teachablemachine-community, libraries/image/src/teachable-mobilenet.ts",
        "klassen": klassen,
        "bilder": pro_klasse,
        "epochen": args.epochen,
        "lernrate": LERNRATE,
        "batch": 16,
        "alpha": ALPHA,
        "validierungsgenauigkeit": round(float(genauigkeit), 4),
        "verlauf": {k: [round(float(v), 4) for v in werte] for k, werte in verlauf.history.items()},
        "trainingszeit_sekunden": round(dauer, 1),
        "parameter": int(modell.count_params()),
    }
    (MODELLE / "training_report.json").write_text(json.dumps(bericht, indent=2, ensure_ascii=False),
                                                  encoding="utf-8")
    (MODELLE / "split.json").write_text(json.dumps(split_dateien, indent=1), encoding="utf-8")

    # nach ONNX, damit die App ohne TensorFlow läuft
    print("\nKonvertiere nach ONNX …")
    ziel = MODELLE / "version_a_mobilenetv2.onnx"
    modell.save(str(h5), include_optimizer=False)
    import tf2onnx
    spezifikation = (tf.TensorSpec((None, BILD_KANTE, BILD_KANTE, 3), tf.float32, name="input"),)
    tf2onnx.convert.from_keras(modell, input_signature=spezifikation, opset=13,
                              output_path=str(ziel))

    import onnxruntime as ort
    probe = x_val[:32]
    keras_ausgabe = modell.predict(probe, verbose=0)
    sitzung = ort.InferenceSession(str(ziel), providers=["CPUExecutionProvider"])
    onnx_ausgabe = sitzung.run(None, {sitzung.get_inputs()[0].name: probe})[0]
    abweichung = float(np.abs(keras_ausgabe - onnx_ausgabe).max())
    print(f"Gegenprobe Keras ↔ ONNX: {abweichung:.2e}")
    if abweichung > 1e-5:
        raise SystemExit("Konvertierung fehlerhaft – nicht verwenden.")

    # Zufallsstichprobe statt der ersten Zeilen: die sind nach Klasse sortiert
    stichprobe = np.random.default_rng(0).choice(len(y_val), size=min(16, len(y_val)), replace=False)
    richtige = int(np.sum(np.argmax(onnx_ausgabe[stichprobe], axis=1) == y_val[stichprobe]))
    print(f"Stichprobe: {richtige}/{len(stichprobe)} richtig")
    print(f"\nFertig: {ziel} ({ziel.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
