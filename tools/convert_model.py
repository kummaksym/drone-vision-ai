"""Konvertiert den Teachable-Machine-Export in das Format, das die App lädt.

Teachable Machine exportiert ein Keras-Modell (`keras_model.h5`). Die App nutzt
stattdessen ONNX, weil onnxruntime rund 20 MB wiegt statt 600 MB für TensorFlow –
und weil TensorFlow 2.15 nicht auf Python 3.12 läuft.

Aufruf in einer Umgebung mit TensorFlow (Python 3.11):

    python3.11 -m venv .venv-tf
    source .venv-tf/bin/activate
    pip install "tensorflow-cpu==2.15.1" "tf2onnx" "onnx==1.16.2"
    python tools/convert_model.py --h5 models/keras_model.h5

Danach liegen `models/version_a_mobilenetv2.onnx` und ein Prüfprotokoll vor.
Die Gegenprobe vergleicht Keras- und ONNX-Ausgabe; der Unterschied muss unter
1e-6 liegen, sonst ist die Konvertierung fehlerhaft.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", default="models/keras_model.h5", help="Export aus Teachable Machine")
    parser.add_argument("--onnx", default="models/version_a_mobilenetv2.onnx", help="Ziel")
    parser.add_argument("--opset", type=int, default=13)
    parser.add_argument("--pixel", type=int, default=224, help="Kantenlänge der Eingabe")
    args = parser.parse_args()

    try:
        import tensorflow as tf          # noqa: F401
        import tf2onnx
    except ImportError:
        raise SystemExit(
            "TensorFlow und tf2onnx fehlen. Siehe Docstring oben – benötigt Python 3.11."
        )

    quelle = Path(args.h5)
    if not quelle.is_file():
        raise SystemExit(f"{quelle} nicht gefunden. Erst in Teachable Machine exportieren.")

    print(f"Lade {quelle} …")
    modell = tf.keras.models.load_model(str(quelle), compile=False)
    modell.summary()

    spezifikation = (
        tf.TensorSpec((None, args.pixel, args.pixel, 3), tf.float32, name="input"),
    )
    ziel = Path(args.onnx)
    ziel.parent.mkdir(parents=True, exist_ok=True)
    print(f"Konvertiere nach {ziel} …")
    tf2onnx.convert.from_keras(modell, input_signature=spezifikation, opset=args.opset,
                               output_path=str(ziel))

    # Gegenprobe: identische Ausgabe?
    import onnxruntime as ort
    probe = np.random.rand(2, args.pixel, args.pixel, 3).astype(np.float32)
    keras_ausgabe = modell.predict(probe, verbose=0)
    sitzung = ort.InferenceSession(str(ziel), providers=["CPUExecutionProvider"])
    onnx_ausgabe = sitzung.run(None, {sitzung.get_inputs()[0].name: probe})[0]
    abweichung = float(np.abs(keras_ausgabe - onnx_ausgabe).max())

    print(f"\nKlassen laut Modell: {keras_ausgabe.shape[1]}")
    print(f"Maximale Abweichung Keras ↔ ONNX: {abweichung:.3e}")
    if abweichung > 1e-6:
        raise SystemExit("Abweichung zu groß – Konvertierung nicht verwenden.")
    print("Gegenprobe bestanden.")

    label_datei = Path("models/labels_version_a.txt")
    print(f"\nWichtig: {label_datei} muss die Klassen in genau dieser Reihenfolge enthalten.")
    if label_datei.is_file():
        vorhanden = [z for z in label_datei.read_text(encoding="utf-8").splitlines() if z.strip()]
        if len(vorhanden) != keras_ausgabe.shape[1]:
            print(f"  ACHTUNG: Datei hat {len(vorhanden)} Zeilen, das Modell "
                  f"{keras_ausgabe.shape[1]} Klassen.")
        else:
            print(f"  Passt ({len(vorhanden)} Zeilen).")


if __name__ == "__main__":
    main()
