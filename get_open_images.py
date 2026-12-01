"""Download a set of openly licensed test pictures (public domain or CC0 only)
into out/open_images/ and write docs/OPEN_IMAGES.json with every picture's
source page and licence.

Sources:
  scikit-image sample data   files the project lists as public domain / CC0
  NASA Image Library         NASA media (generally not copyrighted, see nasa.gov/nasa-brand-center)
  Wikimedia Commons          Featured pictures whose licence is Public domain or CC0
usage: python get_open_images.py [--nasa 20] [--commons 30]"""
import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parent
DST = ROOT / "out" / "open_images"
MANIFEST = ROOT / "docs" / "OPEN_IMAGES.json"
UA = {"User-Agent": "gsq-image-codec-research/1.0 (open test images)"}
SKIMAGE = "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/"
SKIMAGE_FILES = {   # licence as given in skimage/data/__init__.py
    "astronaut.png": "Public domain (NASA)",
    "chelsea.png": "CC0 (Stefan van der Walt)",
    "coffee.png": "CC0 (Rachel Michetti)",
    "rocket.jpg": "Public domain (SpaceX/NASA, via Wikimedia)",
    "hubble_deep_field.jpg": "Public domain (NASA/ESA)",
    "ihc.png": "Public domain",
}
NASA_QUERIES = ("earth from orbit", "nebula", "mars surface", "aircraft", "rocket launch", "astronaut spacewalk",
                "aurora", "hurricane", "galaxy", "moon surface")


def get(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def save(name, data):
    DST.mkdir(parents=True, exist_ok=True)
    p = DST / name
    p.write_bytes(data)
    return p


def skimage():
    out = []
    for f, lic in SKIMAGE_FILES.items():
        try:
            p = save(f"skimage_{f}", get(SKIMAGE + f))
            out.append(dict(file=p.name, source=SKIMAGE + f, licence=lic))
        except Exception as e:
            print("skip", f, e)
    return out


def nasa(n):
    out, seen = [], set()
    per = max(1, n // len(NASA_QUERIES))
    for q in NASA_QUERIES:
        url = "https://images-api.nasa.gov/search?" + urllib.parse.urlencode(dict(q=q, media_type="image", page_size=20))
        items = json.loads(get(url))["collection"]["items"]
        took = 0
        for it in items:
            d = it["data"][0]
            nid = d["nasa_id"]
            if nid in seen or took >= per:
                continue
            asset = f"https://images-assets.nasa.gov/image/{urllib.parse.quote(nid)}/{urllib.parse.quote(nid)}~medium.jpg"
            try:
                p = save(f"nasa_{len(out):02d}.jpg", get(asset))
            except Exception:
                continue
            seen.add(nid)
            took += 1
            out.append(dict(file=p.name, source=f"https://images.nasa.gov/details/{nid}", title=d.get("title", ""),
                            licence="NASA media, not copyrighted in the US (NASA media usage guidelines)"))
            time.sleep(0.2)
    return out


def commons(n):
    out = []
    params = dict(action="query", format="json", generator="categorymembers",
                  gcmtitle="Category:Featured_pictures_on_Wikimedia_Commons", gcmtype="file", gcmlimit=200,
                  prop="imageinfo", iiprop="url|extmetadata|mime", iiurlwidth=1024)
    cont = {}
    while len(out) < n:
        url = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({**params, **cont})
        js = json.loads(get(url))
        for page in js.get("query", {}).get("pages", {}).values():
            ii = (page.get("imageinfo") or [{}])[0]
            meta = ii.get("extmetadata", {})
            lic = meta.get("LicenseShortName", {}).get("value", "")
            if ii.get("mime") not in ("image/jpeg", "image/png"):
                continue
            if not (lic.lower().startswith("public domain") or lic.upper().startswith("CC0")):
                continue
            try:
                p = save(f"commons_{len(out):02d}.jpg", get(ii["thumburl"]))
            except Exception:
                continue
            out.append(dict(file=p.name, source=ii.get("descriptionurl", ""), title=page.get("title", ""), licence=lic))
            time.sleep(0.2)
            if len(out) >= n:
                break
        if "continue" not in js:
            break
        cont = js["continue"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nasa", type=int, default=20)
    ap.add_argument("--commons", type=int, default=30)
    a = ap.parse_args()
    rows = skimage()
    print(len(rows), "scikit-image")
    rows += nasa(a.nasa)
    print(len(rows), "with NASA")
    rows += commons(a.commons)
    print(len(rows), "with Wikimedia Commons")
    MANIFEST.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
