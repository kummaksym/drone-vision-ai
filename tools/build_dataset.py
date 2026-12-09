"""Baut Trainingsdaten fuer Version A aus OpenStreetMap und Sentinel-2.

Idee: OpenStreetMap liefert die *Positionen* (wo ist ein Flughafen, wo ein Wald),
Sentinel-2 liefert das *Bild* an dieser Position. Beides ist frei und ohne
API-Key nutzbar, damit ist die Herkunft jedes Trainingsbildes belegbar.

    python tools/build_dataset.py --klasse Flughafen --anzahl 50

Ergebnis:
    dataset/<klasse>/<klasse>_0001.jpg ...
    dataset/sources.csv          eine Zeile pro Bild mit Quelle und Lizenz

Die Bilder sind 10-m-Pixel aus Sentinel-2 L2A (RGB). Bei 224 px Kantenlaenge
entspricht ein Bild etwa 2,2 km x 2,2 km Bodenflaeche.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import rasterio
    from rasterio.warp import transform as warp_transform
    from rasterio.windows import Window
except ImportError:  # pragma: no cover
    raise SystemExit("rasterio fehlt: pip install rasterio")

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
STAC_URL = "https://earth-search.aws.element84.com/v1/search"
CHUNK_GRAD = 2.0  # Bounding-Box in 2°-Kacheln zerlegen, sonst antwortet Overpass mit 502
USER_AGENT = "drone-vision-ai/1.0 (Schulprojekt; Kontakt: siehe Repository)"

# Deutschland grob. Kleinere Box = schnellere Overpass-Antwort.
DEFAULT_BBOX = (47.20, 5.80, 55.10, 15.10)  # sued, west, nord, ost

# Klassen von Version A. tag = Overpass-Filter, fenster = Kantenlaenge in Pixeln.
#
# Zur Klassenwahl: Sentinel-2 loest 10 m pro Pixel auf. Ein Rollfeld ist rund 45 m
# breit, also 4-5 Pixel – grosse Verkehrsflughaefen sind gut erkennbar, kleine
# Segelflugplaetze kaum. Genau dort entstehen die Fehler, die im Testprotokoll
# dokumentiert werden sollten.
KLASSEN = {
    "Flughafen": {"tag": '["aeroway"="aerodrome"]', "fenster": 256},
    "Wald": {"tag": '["natural"="wood"]', "fenster": 224},
    # place=city liefert nur wenige Punkte (eine Stadt = ein Knoten).
    # landuse=residential liefert dichte Wohnbebauung in ausreichender Zahl.
    "Stadt": {"tag": '["landuse"="residential"]', "fenster": 224},
    "Oelraffinerie": {
        "tag": '["landuse"="industrial"]["industrial"~"refinery|oil"]',
        "fenster": 224,
    },
    "Fluss": {"tag": '["waterway"="river"]', "fenster": 224},
}

SOURCES_CSV = Path("dataset/sources.csv")
FELDER = [
    "klasse", "datei", "osm_id", "lat", "lon", "szene", "datum",
    "wolken_prozent", "pixel", "meter_pro_pixel", "lizenz_bild", "lizenz_position",
]


def http_post(url: str, payload: dict, timeout: int = 180) -> bytes:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def http_get(url: str, timeout: int = 180) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def overpass_anfrage(query: str) -> list[dict]:
    """Schickt eine Overpass-Query ab, mit Ausweich-Server bei Ueberlastung."""
    letzter_fehler = None
    for url in OVERPASS_URLS:
        for versuch in range(2):
            try:
                daten = urllib.parse.urlencode({"data": query}).encode("utf-8")
                request = urllib.request.Request(
                    url, data=daten,
                    headers={"User-Agent": USER_AGENT,
                             "Content-Type": "application/x-www-form-urlencoded"},
                )
                with urllib.request.urlopen(request, timeout=180) as response:
                    return json.loads(response.read()).get("elements", [])
            except Exception as fehler:  # 429/502/Timeout: kurz warten, dann erneut
                letzter_fehler = fehler
                time.sleep(2 + 2 * versuch)
    raise RuntimeError(f"Overpass nicht erreichbar: {letzter_fehler}")


def overpass_positionen(tag_filter: str, bbox, limit: int) -> list[dict]:
    """Holt Positionen (Mittelpunkte) aller Objekte, die zum Filter passen.

    Die Bounding-Box wird in Kacheln zerlegt: eine Deutschland-weite Query auf
    einmal bringt den oeffentlichen Overpass-Server zuverlaessig zum Timeout.
    """
    sued, west, nord, ost = bbox
    punkte: list[dict] = []
    breite = max(0.5, CHUNK_GRAD)
    lat = sued
    while lat < nord and len(punkte) < limit * 4:
        lon = west
        while lon < ost and len(punkte) < limit * 4:
            kachel = (lat, lon, min(lat + breite, nord), min(lon + breite, ost))
            query = (
                f"[out:json][timeout:120];"
                f"nwr{tag_filter}({kachel[0]},{kachel[1]},{kachel[2]},{kachel[3]});"
                f"out center {limit * 4};"
            )
            try:
                elemente = overpass_anfrage(query)
            except RuntimeError as fehler:
                print(f"  Kachel {kachel} uebersprungen: {fehler}")
                elemente = []
            punkte.extend(_elemente_zu_punkten(elemente))
            print(f"  Kachel {kachel[0]:.1f},{kachel[1]:.1f}: {len(elemente)} Objekte "
                  f"(gesamt {len(punkte)})")
            lon += breite
            time.sleep(1.0)
        lat += breite
    return punkte


def _elemente_zu_punkten(elemente: list[dict]) -> list[dict]:
    punkte = []
    for element in elemente:
        center = element.get("center")
        lat = element.get("lat") or (center or {}).get("lat")
        lon = element.get("lon") or (center or {}).get("lon")
        if lat is None or lon is None:
            continue
        punkte.append({"osm_id": f"{element['type']}/{element['id']}", "lat": lat, "lon": lon})
    return punkte


def szene_finden(lon: float, lat: float, max_wolken: float, cache: dict) -> dict | None:
    """Sucht eine moeglichst wolkenarme Sentinel-2-Szene an dieser Position."""
    schluessel = (round(lon, 1), round(lat, 1), max_wolken)
    if schluessel in cache:
        return cache[schluessel]

    delta = 0.05
    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": [lon - delta, lat - delta, lon + delta, lat + delta],
        "limit": 20,
        "query": {"eo:cloud_cover": {"lt": max_wolken}},
        "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
    }
    try:
        antwort = json.loads(http_post(STAC_URL, payload))
    except (urllib.error.URLError, TimeoutError):
        cache[schluessel] = None
        return None
    merkmale = antwort.get("features", [])
    cache[schluessel] = merkmale[0] if merkmale else None
    return cache[schluessel]


def kachel_lesen(szene: dict, lon: float, lat: float, fenster: int) -> tuple[Image.Image, float]:
    """Liest ein quadratisches Fenster um die Position aus dem COG der Szene."""
    url = szene["assets"]["visual"]["href"]
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_USE_HEAD="NO",
        GDAL_HTTP_TIMEOUT="60",
    ):
        with rasterio.open(url) as daten:
            xs, ys = warp_transform({"init": "EPSG:4326"}, daten.crs, [lon], [lat])
            spalte, zeile = ~daten.transform * (xs[0], ys[0])
            halb = fenster / 2
            ausschnitt = Window(spalte - halb, zeile - halb, fenster, fenster)
            daten_array = daten.read([1, 2, 3], window=ausschnitt)
            meter_pro_pixel = abs(daten.transform.a)
    if daten_array.shape[1] != fenster or daten_array.shape[2] != fenster:
        raise ValueError("Fenster liegt ausserhalb der Szene")
    bild = Image.fromarray(np.transpose(daten_array, (1, 2, 0))).convert("RGB")
    return bild, meter_pro_pixel


def entfernung_km(a, b) -> float:
    dlat = (a[0] - b[0]) * 111.0
    dlon = (a[1] - b[1]) * 111.0 * math.cos(math.radians(a[0]))
    return math.hypot(dlat, dlon)


def quelle_eintragen(zeile: dict) -> None:
    SOURCES_CSV.parent.mkdir(parents=True, exist_ok=True)
    neu = not SOURCES_CSV.is_file()
    with open(SOURCES_CSV, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FELDER)
        if neu:
            writer.writeheader()
        writer.writerow(zeile)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--klasse", required=True, choices=sorted(KLASSEN))
    parser.add_argument("--anzahl", type=int, default=50, help="gewuenschte Bilder")
    parser.add_argument("--ausgabe", default="dataset")
    parser.add_argument("--wolken", type=float, default=5.0, help="max. Wolkenanteil in Prozent")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default=None,
                        help="Overpass-Filter ueberschreiben, z. B. '\"aerodrome:type\"~\"international\"'")
    parser.add_argument("--pixel", type=int, default=None, help="Kantenlaenge in Pixeln ueberschreiben")
    parser.add_argument("--bbox", default=",".join(str(v) for v in DEFAULT_BBOX),
                        help="sued,west,nord,ost")
    args = parser.parse_args()

    bbox = tuple(float(v) for v in args.bbox.split(","))
    fenster = args.pixel or KLASSEN[args.klasse]["fenster"]
    tag_filter = args.tag or KLASSEN[args.klasse]["tag"]
    ziel_ordner = Path(args.ausgabe) / args.klasse
    ziel_ordner.mkdir(parents=True, exist_ok=True)

    print(f"Suche Positionen fuer {args.klasse} mit Filter {tag_filter} …")
    positionen = overpass_positionen(tag_filter, bbox, args.anzahl)
    if not positionen:
        raise SystemExit("Keine Positionen gefunden – Filter oder Bounding-Box pruefen.")
    random.Random(args.seed).shuffle(positionen)
    print(f"{len(positionen)} Positionen gefunden.")

    zwischenraum_km = fenster * 10 / 1000 * 1.5  # 1,5 Fenster Abstand, sonst ueberlappen Bilder
    verwendet: list[tuple[float, float]] = []
    szenen_cache: dict = {}
    gespeichert = 0
    vorzeichen = 1_000_000

    for punkt in positionen:
        if gespeichert >= args.anzahl:
            break
        position = (punkt["lat"], punkt["lon"])
        if any(entfernung_km(position, alt) < zwischenraum_km for alt in verwendet):
            continue

        szene = szene_finden(punkt["lon"], punkt["lat"], args.wolken, szenen_cache)
        if szene is None:
            continue

        try:
            bild, meter_pro_pixel = kachel_lesen(szene, punkt["lon"], punkt["lat"], fenster)
        except Exception as fehler:
            print(f"  übersprungen ({punkt['osm_id']}): {fehler}")
            continue

        vorzeichen += 1
        dateiname = f"{args.klasse}_{vorzeichen:04d}.jpg"
        bild.save(ziel_ordner / dateiname, quality=92)
        quelle_eintragen({
            "klasse": args.klasse,
            "datei": str(ziel_ordner / dateiname),
            "osm_id": punkt["osm_id"],
            "lat": f"{punkt['lat']:.6f}",
            "lon": f"{punkt['lon']:.6f}",
            "szene": szene["id"],
            "datum": szene["properties"]["datetime"][:10],
            "wolken_prozent": f"{szene['properties']['eo:cloud_cover']:.2f}",
            "pixel": fenster,
            "meter_pro_pixel": f"{meter_pro_pixel:.1f}",
            "lizenz_bild": "Copernicus Sentinel-2 L2A (frei, Quellenangabe ESA/Copernicus)",
            "lizenz_position": "OpenStreetMap-Mitwirkende, ODbL 1.0",
        })
        verwendet.append(position)
        gespeichert += 1
        print(f"  [{gespeichert}/{args.anzahl}] {dateiname}  {szene['id']}")
        time.sleep(0.3)  # Ruecksicht auf die oeffentlichen Dienste

    print(f"\nFertig: {gespeichert} Bilder in {ziel_ordner}")
    print(f"Quellen: {SOURCES_CSV}")


if __name__ == "__main__":
    main()
