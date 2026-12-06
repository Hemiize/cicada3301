"""Download Liber Primus page images (and the matching page-group transcriptions) from the public
relikd/LiberPrayground repository, one directory per file group under downloads/, with visible
progress per file and a verification line (size against Content-Length, SHA-256).
Adapted from fetch_material.py; writes no dashboard state.  Files are data only, never executed.
Usage: audit_fetch_pages.py name [name ...]   e.g. p32.jpg p33.jpg p27-32.txt"""
import sys, os, time, hashlib, urllib.request
sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BASE = "https://raw.githubusercontent.com/relikd/LiberPrayground/main/pages/"
UA = {"User-Agent": "Mozilla/5.0 (compatible; text-research-script)"}


def mb(x):
    return f"{x / 1e6:.2f}"


def fetch(fname):
    sub = "lp_pages" if fname.endswith(".jpg") else "lp_page_texts"
    d = os.path.join(ROOT, "downloads", sub); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, fname)
    if os.path.exists(path):
        print(f"{fname}: already present, skipped"); return
    url = BASE + fname
    print(f"{fname}: connecting to {url.split('/')[2]} ..."); sys.stdout.flush()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
            total = r.headers.get("Content-Length"); total = int(total) if total and total.isdigit() else None
            h = hashlib.sha256(); done = 0; last = 0
            with open(path + ".part", "wb") as f:
                while True:
                    chunk = r.read(65536)
                    if not chunk:
                        break
                    f.write(chunk); h.update(chunk); done += len(chunk)
                    if time.time() - last > 0.5 or done == total:
                        last = time.time()
                        pct = f"{100 * done / total:5.1f} %" if total else "size unknown"
                        print(f"{fname}: {mb(done)} MB / {mb(total) if total else '?'} MB  {pct}"); sys.stdout.flush()
        if total is not None and done != total:
            os.remove(path + ".part")
            raise IOError(f"size mismatch: got {done} bytes, server announced {total}")
        os.replace(path + ".part", path)
        check = "size matches Content-Length" if total is not None else "server gave no size"
        print(f"{fname}: finished and verified - {mb(done)} MB, {check}, SHA-256 {h.hexdigest()}"); sys.stdout.flush()
    except Exception as e:
        print(f"{fname}: FAILED - {e}"); sys.stdout.flush()


if __name__ == "__main__":
    for n in sys.argv[1:]:
        fetch(n)
