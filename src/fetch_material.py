"""Download outside key material, one file per own directory under downloads/, with visible progress.
Prints a progress line while each file runs, and writes dashboard/downloads.json for the progress
page.  After each file: size check against the server's figure, SHA-256, and for .gz a full
decompression test.  Files are data only; nothing here is executed.
Usage: fetch_material.py [name ...]      (no name = all)"""
import sys, os, json, time, hashlib, gzip, urllib.request
sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DL = os.path.join(ROOT, "downloads"); STATE = os.path.join(ROOT, "dashboard", "downloads.json")
FILES = [
    ("oeis_stripped", "stripped.gz", "https://oeis.org/stripped.gz", "OEIS: the first terms of every sequence"),
    ("oeis_names", "names.gz", "https://oeis.org/names.gz", "OEIS: the names of the sequences"),
    ("mabinogion", "pg5160.txt", "https://www.gutenberg.org/cache/epub/5160/pg5160.txt", "The Mabinogion (Project Gutenberg)"),
    ("blake_marriage", "pg45315.txt", "https://www.gutenberg.org/cache/epub/45315/pg45315.txt", "Blake, The Marriage of Heaven and Hell (Project Gutenberg)"),
    ("blake_songs", "pg1934.txt", "https://www.gutenberg.org/cache/epub/1934/pg1934.txt", "Blake, Songs of Innocence and of Experience (Project Gutenberg)"),
    ("liber_al", "engccxx.htm", "https://www.sacred-texts.com/oto/engccxx.htm", "Liber AL vel Legis (sacred-texts.com)"),
    ("kjv_bible", "pg10.txt", "https://www.gutenberg.org/cache/epub/10/pg10.txt", "King James Bible (Project Gutenberg 10)"),
    ("wordfreq", "count_1w.txt", "https://norvig.com/ngrams/count_1w.txt", "English word frequency list, 333,333 words (norvig.com)"),
    ("lang_latin_caesar", "pg218.txt", "https://www.gutenberg.org/cache/epub/218/pg218.txt", "Latin sample text (Project Gutenberg 218)"),
    ("lang_latin_vergil", "pg227.txt", "https://www.gutenberg.org/cache/epub/227/pg227.txt", "Latin sample text (Project Gutenberg 227)"),
    ("lang_oldenglish_beowulf", "pg9700.txt", "https://www.gutenberg.org/cache/epub/9700/pg9700.txt", "Old English sample text (Project Gutenberg 9700)"),
    ("lang_german_faust", "pg2229.txt", "https://www.gutenberg.org/cache/epub/2229/pg2229.txt", "German sample text (Project Gutenberg 2229)"),
    ("lang_italian_dante", "pg1000.txt", "https://www.gutenberg.org/cache/epub/1000/pg1000.txt", "Italian sample text (Project Gutenberg 1000)"),
    ("lang_spanish_quijote", "pg2000.txt", "https://www.gutenberg.org/cache/epub/2000/pg2000.txt", "Spanish sample text (Project Gutenberg 2000)"),
    ("lang_finnish_kalevala", "pg7000.txt", "https://www.gutenberg.org/cache/epub/7000/pg7000.txt", "Finnish sample text (Project Gutenberg 7000)"),
]
UA = {"User-Agent": "Mozilla/5.0 (compatible; text-research-script)"}


def load():
    try:
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"files": {}}


def save(st):
    tmp = STATE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    os.replace(tmp, STATE)


def mb(x):
    return f"{x / 1e6:.2f}"


def fetch(key, fname, url, label, st):
    d = os.path.join(DL, key); os.makedirs(d, exist_ok=True); path = os.path.join(d, fname)
    rec = {"name": fname, "label": label, "url": url, "done": 0, "total": None, "status": "connecting", "started": time.time(), "t": time.time()}
    st["files"][key] = rec; save(st)
    print(f"{fname}: connecting to {url.split('/')[2]} ..."); sys.stdout.flush()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
            total = r.headers.get("Content-Length"); total = int(total) if total and total.isdigit() else None
            rec["total"] = total; rec["status"] = "downloading"; h = hashlib.sha256(); done = 0; last = 0
            with open(path + ".part", "wb") as f:
                while True:
                    chunk = r.read(65536)
                    if not chunk:
                        break
                    f.write(chunk); h.update(chunk); done += len(chunk)
                    if time.time() - last > 1.0:
                        last = time.time(); rec["done"] = done; rec["t"] = last; save(st)
                        pct = f"{100 * done / total:5.1f} %" if total else "size unknown"
                        print(f"{fname}: {mb(done)} MB / {mb(total) if total else '?'} MB  {pct}"); sys.stdout.flush()
        os.replace(path + ".part", path)
        rec["done"] = done
        if total is not None and done != total:
            raise IOError(f"size mismatch: got {done} bytes, server announced {total}")
        check = "size matches the server's figure" if total is not None else "server gave no size"
        if fname.endswith(".gz"):
            n = 0
            with gzip.open(path, "rb") as g:
                while True:
                    b = g.read(1 << 20)
                    if not b:
                        break
                    n += len(b)
            check += f", decompresses cleanly to {mb(n)} MB"
        rec.update(status="verified", sha256=h.hexdigest(), check=check, t=time.time()); save(st)
        print(f"{fname}: finished and verified - {mb(done)} MB, {check}, SHA-256 {h.hexdigest()[:16]}..."); sys.stdout.flush()
    except Exception as e:
        rec.update(status="failed", error=str(e)[:200], t=time.time()); save(st)
        print(f"{fname}: FAILED - {e}"); sys.stdout.flush()


if __name__ == "__main__":
    want = sys.argv[1:]; st = load()
    for key, fname, url, label in FILES:
        if want and key not in want:
            continue
        if not want and st["files"].get(key, {}).get("status") == "verified" and os.path.exists(os.path.join(DL, key, fname)):
            print(f"{fname}: already downloaded and verified, skipped"); continue
        fetch(key, fname, url, label, st)
    print("all downloads done:", ", ".join(f"{v['name']} {v['status']}" for v in st["files"].values()))
