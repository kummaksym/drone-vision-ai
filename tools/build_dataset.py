"""Baut Trainingsdaten fuer Version A aus OpenStreetMap und Sentinel-2.

Idee: OpenStreetMap liefert die *Positionen* (wo ist ein Wald, wo eine Industrie-
flaeche), Sentinel-2 liefert das *Bild* an dieser Position. Beides ist frei und
ohne API-Key nutzbar, damit ist die Herkunft jedes Trainingsbildes belegbar.

    python tools/build_dataset.py --klasse Wald --anzahl 300

Ergebnis:
    dataset/<klasse>/<klasse>_0001.jpg ...
    dataset/sources.csv          eine Zeile pro Bild mit Quelle und Lizenz

Die Bilder sind 10-m-Pixel aus Sentinel-2 L2A (RGB). Bei 224 px Kantenlaenge
entspricht ein Bild etwa 2,2 km x 2,2 km Bodenflaeche.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import rasterio
    from rasterio.warp import transform as warp_transform
    from rasterio.windows import Window
except ImportError:  # pragma: no cover
    raise SystemExit("rasterio fehlt: pip install rasterio")

# Reihenfolge = Ausweichkette. overpass-api.de sperrt nach zu vielen Anfragen
# (Connection refused), deshalb stehen die Spiegel vorn.
OVERPASS_URLS = [
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.osm.ch/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass-api.de/api/interpreter",
]
STAC_URL = "https://earth-search.aws.element84.com/v1/search"
USER_AGENT = "drone-vision-ai/1.0 (Schulprojekt; siehe Repository)"
CHUNK_GRAD = 1.5  # kleinere Kacheln: 2-Grad-Kacheln brauchen bei Overpass ~40 s pro Anfrage

# Deutschland grob.
DEFAULT_BBOX = (47.20, 5.80, 55.10, 15.10)  # sued, west, nord, ost

# Klassen von Version A. Bewusst so gewaehlt, dass sie bei 10 m/Pixel trennbar
# sind und in EuroSAT (Version B) eine Entsprechung haben.
KLASSEN = {
    # min_km: kleinste Kantenlänge des Objekts (Bounding-Box). Ohne diese Grenze
    # landet der Mittelpunkt eines kleinen Waldstücks in einer Kachel, die
    # überwiegend aus Feldern besteht – das Bild zeigt dann nicht die Klasse.
    "Wald": {"tags": {"natural": "wood"}, "fenster": 224, "min_km": 1.0},
    "Wohngebiet": {"tags": {"landuse": "residential"}, "fenster": 224, "min_km": 1.5},
    "Ackerland": {"tags": {"landuse": "farmland"}, "fenster": 224, "min_km": 1.5},
    "Industrie": {"tags": {"landuse": "industrial"}, "fenster": 224, "min_km": 1.0},
    # Achtung: waterway=river ist bei 10 m/Pixel als Linie praktisch unsichtbar.
    # natural=water liefert Seen und breite Flüsse, die die Kachel füllen.
    "Wasser": {"tags": {"natural": "water"}, "fenster": 224, "min_km": 1.0},
    # Nicht im Standard-Set, weil bei 10 m/Pixel kaum trennscharf:
    "Flughafen": {"tags": {"aeroway": "aerodrome"}, "fenster": 320, "min_km": 1.5},
    "Oelraffinerie": {
        "tags": {"landuse": "industrial", "industrial": "refinery|oil"},
        "fenster": 224,
        "min_km": 1.0,
    },
}


def overpass_filter(tags: dict) -> str:
    """Baut aus strukturierten Tags den Overpass-Filter, z. B. ["natural"="wood"]."""
    teile = []
    for schluessel, wert in tags.items():
        if "|" in wert:
            teile.append(f'["{schluessel}"~"{wert}"]')
        else:
            teile.append(f'["{schluessel}"="{wert}"]')
    return "".join(teile)

# Zuordnung Version A -> EuroSAT-Klasse (Version B).
ENTSPRECHUNG = {
    "Wald": "Forest",
    "Wohngebiet": "Residential",
    "Ackerland": "AnnualCrop",
    "Industrie": "Industrial",
    "Wasser": ("River", "SeaLake"),  # EuroSAT trennt Fluesse und Seen
}

SOURCES_CSV = Path("dataset/sources.csv")
FELDER = [
    "klasse", "datei", "osm_id", "lat", "lon", "szene", "datum",
    "wolken_prozent", "pixel", "meter_pro_pixel", "lizenz_bild", "lizenz_position",
]

_thread_local = threading.local()
_stac_cache: dict = {}
_stac_lock = threading.Lock()


# ---------------------------------------------------------------------------
# HTTP-Helfer
# ---------------------------------------------------------------------------

def http_post(url: str, payload: dict, timeout: int = 180) -> bytes:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


# ---------------------------------------------------------------------------
# OpenStreetMap: Positionen je Klasse
# ---------------------------------------------------------------------------

def overpass_anfrage(query: str) -> list[dict]:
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


def overpass_positionen(tag_filter: str, bbox, limit: int, seed: int = 42) -> list[dict]:
    """Holt Mittelpunkte aller passenden Objekte, in Kacheln parallel abgefragt.

    Die Kacheln werden gemischt und jede liefert nur einen Anteil, damit die
    Positionen ueber die Flaeche verteilt sind und nicht alle aus der ersten
    Kachel kommen (sonst sind alle Waldbilder aus derselben Ecke).
    """
    sued, west, nord, ost = bbox
    breite = max(0.5, CHUNK_GRAD)
    kacheln = []
    lat = sued
    while lat < nord:
        lon = west
        while lon < ost:
            kacheln.append((lat, lon, min(lat + breite, nord), min(lon + breite, ost)))
            lon += breite
        lat += breite
    random.Random(seed).shuffle(kacheln)

    pro_kachel = max(10, math.ceil(limit * 4 / max(1, len(kacheln))))
    ziel = limit * 2

    def kachel_holen(kachel) -> list[dict]:
        query = (
            f"[out:json][timeout:90];"
            f"nwr{tag_filter}({kachel[0]},{kachel[1]},{kachel[2]},{kachel[3]});"
            f"out center {pro_kachel * 3};"
        )
        try:
            elemente = overpass_anfrage(query)
        except RuntimeError as fehler:
            print(f"  Kachel {kachel} uebersprungen: {fehler}", flush=True)
            return []
        neue = _elemente_zu_punkten(elemente)
        random.Random(seed).shuffle(neue)
        print(f"  Kachel {kachel[0]:.1f},{kachel[1]:.1f}: {len(elemente)} Objekte "
              f"→ {min(len(neue), pro_kachel)} brauchbar", flush=True)
        return neue[:pro_kachel]

    punkte: list[dict] = []
    pool = ThreadPoolExecutor(max_workers=2)  # 2 reichen: mehr führt zu Sperren
    try:
        aufgaben = [pool.submit(kachel_holen, kachel) for kachel in kacheln]
        for aufgabe in as_completed(aufgaben):
            punkte.extend(aufgabe.result())
            if len(punkte) >= ziel:
                # Restliche Kacheln nicht abwarten, sonst dauert eine Klasse so
                # lange wie die vollständige Abfrage aller Kacheln.
                pool.shutdown(wait=False, cancel_futures=True)
                break
    finally:
        pool.shutdown(wait=False)
    return punkte[:ziel]


def pbf_positionen(pfad: str, tags: dict, limit: int, seed: int = 42,
                   klassen_min_km: float = 0.0) -> list[dict]:
    """Liest Positionen direkt aus einem OSM-Extrakt (Geofabrik .osm.pbf).

    Robuster als Overpass: keine Ratenbegrenzung, kein fremder Server. Dafuer
    muss die Extraktdatei vorher heruntergeladen werden (z. B. Brandenburg,
    ~200 MB): https://download.geofabrik.de/europe/germany/
    """
    import re

    import osmium

    muster = {k: re.compile(v) if "|" in v else v for k, v in tags.items()}
    treffer: list[dict] = []

    def passt(osm_tags) -> bool:
        for schluessel, wert in muster.items():
            vorhanden = osm_tags.get(schluessel)
            if vorhanden is None:
                return False
            if isinstance(wert, re.Pattern):
                if not wert.search(vorhanden):
                    return False
            elif vorhanden != wert:
                return False
        return True

    min_km = float(klassen_min_km)

    def ausdehnung_km(punkte) -> float:
        lats = [p.lat for p in punkte]
        lons = [p.lon for p in punkte]
        breite = (max(lats) - min(lats)) * 111.0
        laenge = (max(lons) - min(lons)) * 111.0 * math.cos(math.radians(sum(lats) / len(lats)))
        return min(breite, laenge)

    class Sammler(osmium.SimpleHandler):
        def _mitte(self, punkte, osm_id):
            gueltig = [p for p in punkte if p is not None and p.valid()]
            if not gueltig:
                return
            if min_km and ausdehnung_km(gueltig) < min_km:
                return  # Objekt zu klein: Kachel zeigt überwiegend die Umgebung
            lats = [p.lat for p in gueltig]
            lons = [p.lon for p in gueltig]
            treffer.append({
                "osm_id": osm_id,
                "lat": (max(lats) + min(lats)) / 2,   # Bbox-Mitte statt Knotenmittel
                "lon": (max(lons) + min(lons)) / 2,
            })

        def node(self, n):
            if passt(n.tags):
                self._mitte([n.location], f"node/{n.id}")

        def way(self, w):
            if passt(w.tags):
                self._mitte([k.location for k in w.nodes], f"way/{w.id}")

    print(f"Lese {pfad} …")
    Sammler().apply_file(pfad, locations=True)
    print(f"  {len(treffer)} passende Objekte.")
    random.Random(seed).shuffle(treffer)
    return treffer  # Ausduennung nach Mindestabstand passiert in kandidaten_waehlen()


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


# ---------------------------------------------------------------------------
# Sentinel-2: Szene finden und Fenster lesen
# ---------------------------------------------------------------------------

def szene_finden(lon: float, lat: float, max_wolken: float) -> dict | None:
    schluessel = (round(lon, 2), round(lat, 2), max_wolken)
    with _stac_lock:
        if schluessel in _stac_cache:
            return _stac_cache[schluessel]

    delta = 0.05
    payload = {
        "collections": ["sentinel-2-l2a"],
        "bbox": [lon - delta, lat - delta, lon + delta, lat + delta],
        "limit": 20,
        "query": {"eo:cloud_cover": {"lt": max_wolken}},
        "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
    }
    try:
        merkmale = json.loads(http_post(STAC_URL, payload)).get("features", [])
    except (urllib.error.URLError, TimeoutError):
        merkmale = []
    # Nur Szenen aus dem frei zugaenglichen Bucket. Aeltere Szenen zeigen teils
    # auf s3://sentinel-s2-l2a (requester pays): anonyme Leseversuche liefern
    # dort keine Fehlermeldung, sondern komplett schwarze Bilder.
    treffer = next(
        (m for m in merkmale
         if str(m.get("assets", {}).get("visual", {}).get("href", "")).startswith("https://")),
        None,
    )
    with _stac_lock:
        _stac_cache[schluessel] = treffer
    return treffer


def _datensatz(url: str):
    """Pro Thread eine offene Verbindung pro Szene.

    Ein COG zu oeffnen kostet ~1,6 s, der erste Fenster-Lesevorgang ~3,8 s;
    danach liegen die Kacheln im Zwischenspeicher. Deshalb wird der Datensatz
    offen gehalten statt pro Bild neu geoeffnet.
    """
    cache = getattr(_thread_local, "cache", None)
    if cache is None:
        cache = {}
        _thread_local.cache = cache
    if url not in cache:
        env = rasterio.Env(
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
            CPL_VSIL_CURL_USE_HEAD="NO",
            GDAL_HTTP_TIMEOUT="60",
            # Ohne diese Zeile versucht GDAL, die S3-Anfragen zu signieren und
            # scheitert mit "No valid AWS credentials found" – der Bucket ist frei.
            AWS_NO_SIGN_REQUEST="YES",
            VSI_CACHE="TRUE",
            VSI_CACHE_SIZE=100_000_000,
        )
        env.__enter__()
        datensatz = rasterio.open(url)
        cache[url] = (datensatz, env)
    return cache[url][0]


def plausibel(bild: Image.Image, klasse: str) -> tuple[bool, str]:
    """Einfache Sichtprüfung der Kachel, bevor sie als Trainingsbild gilt.

    Ohne diese Prüfung landen Bilder im Datensatz, die die Klasse nicht zeigen:
    Schneeflächen im Winter, oder eine Kachel, deren Mitte außerhalb eines
    konkaven Waldpolygons liegt.
    """
    array = np.asarray(bild.convert("RGB"), dtype=np.float32)
    rot, gruen, blau = array[..., 0], array[..., 1], array[..., 2]

    # Schnee: sehr hell und fast farblos
    hell = (rot > 165) & (gruen > 165) & (blau > 165)
    farblos = (array.max(axis=2) - array.min(axis=2)) < 25
    schnee_anteil = float((hell & farblos).mean())
    if schnee_anteil > 0.12:
        return False, f"Schnee ({schnee_anteil:.0%} Fläche)"

    if klasse == "Wald":
        gruenheit = float(gruen.mean() - rot.mean())
        if gruenheit < 4:
            return False, f"zu wenig Vegetation (Grün minus Rot = {gruenheit:.1f})"

    if klasse == "Wasser":
        # Wasser ist dunkel und im Verhältnis zum Grün leicht blaulastig. Ein See
        # muss ausserdem einen nennenswerten Teil der Kachel fuellen, sonst zeigt
        # das Bild Felder mit einem Tümpel am Rand.
        dunkel = array.mean(axis=2) < 95
        blaulastig = blau > rot * 0.95
        wasser_anteil = float((dunkel & blaulastig).mean())
        if wasser_anteil < 0.30:
            return False, f"zu wenig Wasser ({wasser_anteil:.0%} Fläche)"

    if klasse == "Ackerland":
        # Äcker sind überwiegend braun/beige oder hellgrün, nicht dunkelgrün
        if float(gruen.mean() - rot.mean()) > 28:
            return False, "sieht nach Wald aus"

    return True, ""


def kachel_lesen(szene: dict, lon: float, lat: float, fenster: int) -> tuple[Image.Image, float]:
    url = szene["assets"]["visual"]["href"]
    daten = _datensatz(url)
    xs, ys = warp_transform({"init": "EPSG:4326"}, daten.crs, [lon], [lat])
    spalte, zeile = ~daten.transform * (xs[0], ys[0])
    halb = fenster / 2
    ausschnitt = Window(spalte - halb, zeile - halb, fenster, fenster)
    daten_array = daten.read([1, 2, 3], window=ausschnitt)
    meter_pro_pixel = abs(daten.transform.a)
    if daten_array.shape[1] != fenster or daten_array.shape[2] != fenster:
        raise ValueError("Fenster liegt ausserhalb der Szene")
    if int(daten_array.max()) == 0:
        # Schutz gegen stilles Scheitern: leere Szene oder nicht lesbarer Bucket
        raise ValueError("Szene liefert keine Bilddaten (schwarz)")
    bild = Image.fromarray(np.transpose(daten_array, (1, 2, 0))).convert("RGB")
    return bild, meter_pro_pixel


# ---------------------------------------------------------------------------
# Ablauf
# ---------------------------------------------------------------------------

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


def kandidaten_waehlen(punkte: list[dict], anzahl: int, fenster: int) -> list[dict]:
    """Greedy: keine zwei Bilder naeher als 1,5 Fensterbreiten (sonst fast identisch)."""
    mindestabstand_km = max(0.8, fenster * 10 / 1000 * 1.5)
    gewaehlt: list[dict] = []
    for punkt in punkte:
        if len(gewaehlt) >= anzahl:
            break
        position = (punkt["lat"], punkt["lon"])
        if any(entfernung_km(position, (alt["lat"], alt["lon"])) < mindestabstand_km
               for alt in gewaehlt):
            continue
        gewaehlt.append(punkt)
    return gewaehlt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--klasse", required=True, choices=sorted(KLASSEN))
    parser.add_argument("--anzahl", type=int, default=50, help="gewuenschte Bilder")
    parser.add_argument("--ausgabe", default="dataset")
    parser.add_argument("--wolken", type=float, default=5.0, help="max. Wolkenanteil in Prozent")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tag", default=None, help="Overpass-Filter ueberschreiben")
    parser.add_argument("--pbf", default=None, nargs="+",
                        help="Ein oder mehrere OSM-Extrakte (.osm.pbf) statt Overpass")
    parser.add_argument("--pixel", type=int, default=None, help="Kantenlaenge in Pixeln")
    parser.add_argument("--bbox", default=",".join(str(v) for v in DEFAULT_BBOX),
                        help="sued,west,nord,ost")
    args = parser.parse_args()

    bbox = tuple(float(v) for v in args.bbox.split(","))
    fenster = args.pixel or KLASSEN[args.klasse]["fenster"]
    tag_filter = args.tag or overpass_filter(KLASSEN[args.klasse]["tags"])
    ziel_ordner = Path(args.ausgabe) / args.klasse
    ziel_ordner.mkdir(parents=True, exist_ok=True)

    if args.pbf:
        if args.tag:
            raise SystemExit("--tag funktioniert nur mit Overpass, nicht mit --pbf.")
        positionen = []
        for datei in args.pbf:
            positionen.extend(pbf_positionen(
                datei, KLASSEN[args.klasse]["tags"], args.anzahl, args.seed,
                KLASSEN[args.klasse].get("min_km", 0.0)))
        random.Random(args.seed).shuffle(positionen)
    else:
        print(f"Suche Positionen fuer {args.klasse} mit Filter {tag_filter} …")
        positionen = overpass_positionen(tag_filter, bbox, args.anzahl, args.seed)
    if not positionen:
        raise SystemExit("Keine Positionen gefunden – Filter oder Bounding-Box pruefen.")
    random.Random(args.seed).shuffle(positionen)
    print(f"{len(positionen)} Positionen gefunden.")

    kandidaten = kandidaten_waehlen(positionen, args.anzahl * 2, fenster)
    print(f"{len(kandidaten)} Kandidaten nach Mindestabstand "
          f"({max(0.8, fenster * 10 / 1000 * 1.5):.1f} km).")

    zwischenstand = {"gespeichert": 0, "nummer": 1_000_000}

    def holen(punkt: dict):
        szene = szene_finden(punkt["lon"], punkt["lat"], args.wolken)
        if szene is None:
            return punkt, None, None
        try:
            bild, meter = kachel_lesen(szene, punkt["lon"], punkt["lat"], fenster)
        except Exception as fehler:
            return punkt, None, fehler
        return punkt, (bild, meter, szene), None

    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        aufgaben = {pool.submit(holen, punkt): punkt for punkt in kandidaten}
        for aufgabe in as_completed(aufgaben):
            if zwischenstand["gespeichert"] >= args.anzahl:
                continue
            punkt, ergebnis, fehler = aufgabe.result()
            if ergebnis is None:
                if fehler is not None:
                    print(f"  übersprungen ({punkt['osm_id']}): {fehler}")
                continue
            bild, meter_pro_pixel, szene = ergebnis
            ok, grund = plausibel(bild, args.klasse)
            if not ok:
                print(f"  verworfen ({punkt['osm_id']}): {grund}")
                continue
            zwischenstand["nummer"] += 1
            dateiname = f"{args.klasse}_{zwischenstand['nummer']:04d}.jpg"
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
            zwischenstand["gespeichert"] += 1
            print(f"  [{zwischenstand['gespeichert']}/{args.anzahl}] {dateiname}  {szene['id']}")

    print(f"\nFertig: {zwischenstand['gespeichert']} Bilder in {ziel_ordner}")
    print(f"Quellen: {SOURCES_CSV}")


if __name__ == "__main__":
    main()
