#!/usr/bin/env python3
"""Find a runner's photos in Malnad Ultra 2026 SmugMug galleries, by bib number or face.

  python find_me.py fetch analyze            # once: list + download every gallery, run OCR + face detection
  python find_me.py report --bib 1234 --ref ref --out results/me   # per person, ~1 min, no downloads

fetch    lists each gallery via the SmugMug API v2 and downloads a ~800-1000px copy into data/<gallery>/
analyze  EasyOCR text and InsightFace face embeddings per image, cached in data/ (incremental)
report   matches one person: bib tag/OCR read + face similarity to the photos in --ref
"""
import argparse
import csv
import hashlib
import html
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urljoin

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ANALYSIS = DATA / "analysis.jsonl"   # per image: OCR text
EMB = DATA / "emb"                   # per image: <key>.face.npy (float16, L2-normalised)

API = "https://api.smugmug.com"
NICK = "malnadultra"
GALLERIES = {
    "RacePhotos1": "/2026/RacePhotos1",
    "RacePhotos2": "/2026/RacePhotos2",
    "Finishers": "/2026/Finishers",
    "Start-Area": "/2026/Start-Area",
    "Intheframe": "/2026/Intheframe",
}
UA = {"User-Agent": "racephoto-finder/1.0"}


# --------------------------------------------------------------------------- SmugMug API
class SmugMug:
    def __init__(self, key):
        self.key = key
        self.s = requests.Session()
        self.s.headers.update({"Accept": "application/json", **UA})

    def get(self, uri, **params):
        url = uri if uri.startswith("http") else urljoin(API, uri)
        params["APIKey"] = self.key
        for attempt in range(8):
            try:
                r = self.s.get(url, params=params, timeout=60)
            except requests.RequestException as e:
                tqdm.write(f"  network error {e!r}; retrying")
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 429:  # rate limited: wait for the window to reset
                time.sleep(int(r.headers.get("Retry-After", 2 ** attempt)) + 1)
                continue
            if r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"{r.status_code} for {r.url.replace(self.key, '***')}: {r.text[:300]}")
            rem = r.headers.get("X-RateLimit-Remaining")
            if rem is not None and int(rem) < 5:
                time.sleep(max(1, int(r.headers.get("X-RateLimit-Reset", time.time() + 10)) - time.time()))
            return r.json()
        raise RuntimeError(f"giving up on {url}")

    def pages(self, uri, locator, **params):
        """Yield (item, expansions) across pages, following Response.Pages.NextPage."""
        params.setdefault("count", 100)
        params.setdefault("start", 1)
        extra = {k: v for k, v in params.items() if k not in ("start", "count")}
        data = self.get(uri, **params)
        while True:
            resp = data.get("Response", {})
            exps = data.get("Expansions") or {}
            for item in resp.get(locator) or []:
                yield item, exps
            nxt = (resp.get("Pages") or {}).get("NextPage")
            if not nxt:
                break
            data = self.get(nxt, **extra)  # NextPage drops _expand, so re-send it


def api():
    key = os.environ.get("SMUGMUG_API_KEY")
    key_file = ROOT / ".smugmug_key"
    if not key and key_file.exists():
        key = key_file.read_text().strip()
    if not key:
        sys.exit("Set SMUGMUG_API_KEY or put the key in .smugmug_key "
                 "(get one at https://www.smugmug.com/app/developer)")
    return SmugMug(key)


def size_url(sm, img, exps):
    """Smallest rendition with long side >= 800px (portraits need a bigger size), else the largest offered."""
    det_uri = (img.get("Uris", {}).get("ImageSizeDetails") or {}).get("Uri")
    if det_uri:
        d = (exps.get(det_uri) or {}).get("ImageSizeDetails")
        if d is None:
            d = sm.get(det_uri)["Response"].get("ImageSizeDetails", {})
        best = None
        for k in ("ImageSizeLarge", "ImageSizeXLarge", "ImageSizeX2Large", "ImageSizeX3Large"):
            v = d.get(k)
            if isinstance(v, dict) and v.get("Url"):
                best = v["Url"]
                if max(v.get("Width") or 0, v.get("Height") or 0) >= 800:
                    return best
        if best:
            return best
    thumb = img.get("ThumbnailUrl")
    return re.sub(r"/Th/(.*)-Th\.", r"/L/\1-L.", thumb) if thumb else None


# --------------------------------------------------------------------------- fetch
def list_gallery(sm, name, path):
    gdir = DATA / name
    gdir.mkdir(parents=True, exist_ok=True)
    manifest = gdir / "manifest.jsonl"
    recs = {}
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                recs[rec["key"]] = rec
    album = sm.get(f"/api/v2/user/{NICK}!urlpathlookup", urlpath=path)["Response"].get("Album")
    if not album:
        raise RuntimeError(f"{path} is not an album")
    total = album.get("ImageCount")
    print(f"{name}: '{album.get('Name')}' ({total} images, {len(recs)} listed already)")
    if total and len(recs) >= total:
        return list(recs.values())
    with open(manifest, "a") as out:
        for img, exps in tqdm(sm.pages(album["Uris"]["AlbumImages"]["Uri"], "AlbumImage",
                                       _expand="ImageSizeDetails"), total=total, desc=f"list {name}"):
            key = img.get("ImageKey")
            if key in recs or img.get("IsVideo"):
                continue
            url = size_url(sm, img, exps)
            if not url:
                continue
            fn = img.get("FileName") or f"{key}.jpg"
            rec = {"key": key, "gallery": name, "file": f"{key}_{Path(fn).stem}.jpg", "url": url,
                   "web": img.get("WebUri"), "keywords": img.get("Keywords", ""), "filename": fn}
            recs[key] = rec
            out.write(json.dumps(rec) + "\n")
            out.flush()
    return list(recs.values())


def download(sess, rec):
    dst = DATA / rec["gallery"] / rec["file"]
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return "cached"
    for attempt in range(6):
        try:
            r = sess.get(rec["url"], timeout=60)
            if r.status_code == 429:
                time.sleep(int(r.headers.get("Retry-After", 2 ** attempt)) + 1)
                continue
            r.raise_for_status()
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.rename(dst)
            return "ok"
        except requests.RequestException:
            time.sleep(2 ** attempt)
    return "failed"


def stage_fetch(args):
    sm = api()
    recs = [r for name, path in GALLERIES.items() for r in list_gallery(sm, name, path)]
    sess = requests.Session()
    sess.headers.update(UA)
    stats = {}
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(download, sess, r) for r in recs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="download"):
            s = fut.result()
            stats[s] = stats.get(s, 0) + 1
    print("download:", stats)


# --------------------------------------------------------------------------- analyze
def load_manifest():
    recs = []
    for name in GALLERIES:
        m = DATA / name / "manifest.jsonl"
        if m.exists():
            recs += [json.loads(line) for line in m.read_text().splitlines() if line.strip()]
    return recs


def load_analysis():
    res = {}
    if ANALYSIS.exists():
        for line in ANALYSIS.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                res[r["key"]] = r
    return res


def read_bgr(path, max_side=None):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def face_app():
    import onnxruntime as ort
    from insightface.app import FaceAnalysis
    avail = ort.get_available_providers()
    prov = [p for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider") if p in avail] + ["CPUExecutionProvider"]
    app = FaceAnalysis(name="buffalo_l", providers=prov, allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=0 if prov[0] != "CPUExecutionProvider" else -1, det_size=(640, 640))
    return app


def stage_analyze(args):
    import easyocr
    import numpy as np
    EMB.mkdir(parents=True, exist_ok=True)
    done = load_analysis()
    todo = [r for r in load_manifest() if (DATA / r["gallery"] / r["file"]).exists()
            and (r["key"] not in done or not (EMB / f"{r['key']}.face.npy").exists())]
    print(f"analyze: {len(todo)} images to process")
    if not todo:
        return
    reader = easyocr.Reader(["en"], gpu=True, verbose=False)  # CUDA, else Apple MPS, else CPU
    app = face_app()
    t0 = time.time()
    with open(ANALYSIS, "a") as out:
        for r in tqdm(todo, desc="analyze"):
            path = DATA / r["gallery"] / r["file"]
            try:
                img = read_bgr(path)
            except Exception as e:
                tqdm.write(f"  unreadable {path}: {e}")
                continue
            texts = [t for _, t, c in reader.readtext(img) if c >= 0.2]
            faces = app.get(img)
            E = np.stack([f.normed_embedding for f in faces]) if faces else np.zeros((0, 512), np.float32)
            np.save(EMB / f"{r['key']}.face.npy", E.astype(np.float16))
            out.write(json.dumps({"key": r["key"], "ocr": texts, "nfaces": len(faces)}) + "\n")
            out.flush()
    print(f"{(time.time() - t0) / len(todo):.2f}s per image")


# --------------------------------------------------------------------------- report
def reference_faces(app, ref_dir):
    """Face embeddings of the person from ref_dir. Photos with one usable face define who the person is;
    in group photos the face most similar to those is used, not simply the largest."""
    import numpy as np
    seen, per_file = set(), []
    for p in sorted(ref_dir.iterdir()):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        good = [f for f in app.get(read_bgr(p, max_side=1600))
                if f.det_score >= 0.6 and f.bbox[2] - f.bbox[0] >= 32]
        if good:
            per_file.append((p, good))
        else:
            print(f"  ref: skip {p.name} (no clear face)")
    if not per_file:
        sys.exit(f"no usable reference faces in {ref_dir}")
    singles = [g[0].normed_embedding for _, g in per_file if len(g) == 1]
    anchor = None
    if singles:
        anchor = np.mean(singles, 0)
        anchor /= np.linalg.norm(anchor)
    else:
        print("  ref: WARNING every ref photo has several faces; using the largest. Add a photo of them alone.")
    embs = []
    for p, good in per_file:
        if len(good) == 1:
            f = good[0]
        elif anchor is not None:
            f = max(good, key=lambda g: float(g.normed_embedding @ anchor))
            if float(f.normed_embedding @ anchor) < 0.3:
                print(f"  ref: skip {p.name} (no face matches the single-face refs)")
                continue
        else:
            f = max(good, key=lambda g: (g.bbox[2] - g.bbox[0]) * (g.bbox[3] - g.bbox[1]))
        embs.append(f.normed_embedding)
    print(f"  using {len(embs)} reference face(s) from {ref_dir}")
    embs = np.stack(embs)
    mean = embs.mean(0)
    return mean / np.linalg.norm(mean), embs


def stage_report(args):
    import numpy as np
    if not args.bib:
        sys.exit("report needs --bib")
    bib_re = re.compile(rf"(?<!\d){re.escape(args.bib)}(?!\d)")
    ref_dir, out_dir = Path(args.ref).resolve(), Path(args.out).resolve()
    recs = {r["key"]: r for r in load_manifest()}
    ana = load_analysis()
    ref_mean, ref_all = reference_faces(face_app(), ref_dir)

    rows = []
    for key, a in ana.items():
        r = recs.get(key)
        fpath = EMB / f"{key}.face.npy"
        if not r or not fpath.exists():
            continue
        tagged = bool(bib_re.search(r.get("keywords") or ""))
        read = any(bib_re.search(re.sub(r"\s+", "", t)) for t in a["ocr"])
        E = np.load(fpath).astype(np.float32)
        face = float(max((E @ ref_mean).max(), (E @ ref_all.T).max())) if len(E) else 0.0
        bib = "tagged" if tagged else "read" if read else ""
        rows.append({"gallery": r["gallery"], "file": r["filename"], "smugmug": r["web"],
                     "local_path": str(DATA / r["gallery"] / r["file"]), "bib": bib,
                     "face_score": round(face, 3), "match": bool(bib) or face >= args.face_threshold})
    rows.sort(key=lambda x: (not x["match"], not x["bib"], -x["face_score"]))

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["gallery"])
        w.writeheader()
        w.writerows(rows)
    hits = [x for x in rows if x["match"]]
    photos = out_dir / "photos"
    shutil.rmtree(photos, ignore_errors=True)
    photos.mkdir()
    for i, x in enumerate(hits, 1):
        unsure = "" if x["bib"] or x["face_score"] >= 0.6 else "CHECK_"
        x["copy"] = f"{i:02d}_{unsure}{x['gallery']}_{x['file']}"
        shutil.copy2(x["local_path"], photos / x["copy"])
    cards = "\n".join(
        f'<a href="{html.escape(x["smugmug"] or "")}" target="_blank"><img loading="lazy" '
        f'src="photos/{html.escape(x["copy"])}"><span>{x["bib"] or "face"} · {x["face_score"]:.2f} · '
        f'{html.escape(x["file"])}</span></a>' for x in hits)
    (out_dir / "contact_sheet.html").write_text(f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Bib {html.escape(args.bib)}</title><style>
body{{font:14px system-ui;margin:20px;background:#111;color:#eee}}
div{{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:10px}}
a{{color:#ccc;text-decoration:none;border:2px solid #444;border-radius:6px;overflow:hidden}}
img{{width:100%;display:block}} span{{display:block;padding:4px 6px;font-size:12px}}
</style></head><body><h1>Bib {html.escape(args.bib)}: {len(hits)} photos</h1>
<p>bib = tagged by the photographer or read on the bib; face = face score ≥ {args.face_threshold}.
Click a photo to open it on SmugMug.</p><div>{cards}</div></body></html>""")

    s = np.array([x["face_score"] for x in rows] or [0.0])
    edges = [0, .1, .2, .3, .35, .4, .45, .5, .6, .7, 1.01]
    print("\nface score distribution (best face per image):")
    for lo, hi, n in zip(edges, edges[1:], np.histogram(s, bins=edges)[0]):
        print(f"  [{lo:.2f},{min(hi, 1):.2f})  {n:6d}")
    nb = sum(1 for x in hits if x["bib"])
    print(f"\n{len(rows)} images | {len(hits)} matches: {nb} by bib, {len(hits) - nb} by face only | -> {out_dir}")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stages", nargs="+", choices=["fetch", "analyze", "report"])
    ap.add_argument("--bib", help="bib number to look for (report)")
    ap.add_argument("--ref", default="ref", help="folder of photos of the person (report)")
    ap.add_argument("--out", default="results", help="output folder (report)")
    ap.add_argument("--face-threshold", type=float, default=0.40)
    ap.add_argument("--workers", type=int, default=6, help="parallel downloads (fetch)")
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    for st in ("fetch", "analyze", "report"):
        if st in args.stages:
            print(f"\n=== {st} ===")
            globals()[f"stage_{st}"](args)


if __name__ == "__main__":
    main()
