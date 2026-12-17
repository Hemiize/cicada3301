"""Local progress dashboard for the Liber Primus work.  Serves index.html and a small JSON API.
/api/state     progress.json (maintained with src/track.py) + board.json (the evaluation: graded
               evidence, hypotheses, plan, sources) + live facts read from the machine:
               running analysis processes (grouped), result files grouped into runs with progress,
               downloads, the latest commits.
/api/notebook  the analysis note of the vault, split into sections and bullets (the full write-up
               of every attack round).
/api/file      the last lines of one result file (?name=expr3_0.txt).
Binds to 127.0.0.1 only.  Usage: python -I dashboard/server.py [port]"""
import sys, os, json, re, time, glob, subprocess, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
# The live analysis note (env CICADA_NOTE or a local Obsidian vault), else the public copy in docs/.
NOTE = next((p for p in (os.environ.get("CICADA_NOTE"),
                         r"C:\Claude\vault\Projects\cicada3301\cicada3301 Liber Primus Analysis.md")
             if p and os.path.exists(p)), os.path.join(ROOT, "docs", "ANALYSIS.md"))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8377
_cache = {"t": 0.0, "live": None, "note_mt": None, "note": None}
_lock = threading.Lock()
ROUND_TITLES = {"Attacks tried, all negative": [1], "Cipher-family fingerprint": [2], "Attack on the fitted family": [3]}


def run(cmd, timeout=8):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace").stdout
    except Exception:
        return ""


def jobs():
    out = run(["wmic", "process", "where", "name='python.exe'", "get", "CommandLine,CreationDate,ProcessId", "/format:csv"])
    scripts = {os.path.basename(p) for p in glob.glob(os.path.join(SRC, "*.py"))}
    groups = {}
    for line in out.splitlines():
        parts = line.strip().rsplit(",", 2)
        if len(parts) != 3 or not parts[2].isdigit():
            continue
        cmd = parts[0].split(",", 1)[1] if "," in parts[0] else parts[0]
        toks = cmd.replace('"', " ").split()
        hit = next((i for i, t in enumerate(toks) if os.path.basename(t) in scripts), None)
        if hit is None:
            continue
        m = re.match(r"(\d{14})", parts[1])
        started = time.mktime(time.strptime(m.group(1), "%Y%m%d%H%M%S")) if m else None
        args = " ".join(toks[hit + 1:])[:80]
        pm = re.match(r"^(.*?)\s*(\d+) (\d+)$", args)
        mode = pm.group(1) if pm else args
        g = groups.setdefault((os.path.basename(toks[hit]), mode), {"script": os.path.basename(toks[hit]), "mode": mode, "n": 0, "started": started})
        g["n"] += 1
        if started and (g["started"] is None or started < g["started"]):
            g["started"] = started
    return sorted(groups.values(), key=lambda j: j["started"] or 0)


def read_tail(path, nbytes):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); size = f.tell(); f.seek(max(0, size - nbytes))
            return [l.rstrip() for l in f.read().decode("utf-8", "replace").splitlines() if l.strip()]
    except Exception:
        return []


SCORE = re.compile(r"^\s*(-?\d+\.\d+)\s+section\s+\d+\s+law\s+\S+.*$")


def file_info(path, now):
    lines = read_tail(path, 9000); mt = os.path.getmtime(path)
    last = lines[-1].strip() if lines else ""
    done = bool(re.fullmatch(r"\[\d+s\]", last))
    info = {"name": os.path.basename(path), "mtime": mt, "done": done, "active": (now - mt < 700) and not done,
            "last": (lines[-2].strip() if done and len(lines) > 1 else last)[:200], "tested": None, "skipped": None, "elapsed": None, "top": None, "tests": None, "frac": None}
    for l in reversed(lines):
        m = re.search(r"\[(\d+)s\]", l)
        if m and info["elapsed"] is None:
            info["elapsed"] = int(m.group(1))
        m = re.search(r"(\d+) sequences tested, (\d+) skipped", l)
        if m and info["tested"] is None:
            info["tested"] = int(m.group(1)); info["skipped"] = int(m.group(2))
        m = re.search(r"(\d+)\s*/\s*(\d+)\s+streams", l)
        if m and info["frac"] is None:
            info["frac"] = int(m.group(1)) / max(1, int(m.group(2)))
    if done:
        for l in lines:
            m = re.search(r"([\d,]{4,}) tests", l)
            if m and info["tests"] is None:
                info["tests"] = int(m.group(1).replace(",", ""))
            m = re.search(r": (\d+) sequences \((\d+) skipped", l)
            if m:
                info["tested"] = int(m.group(1)); info["skipped"] = int(m.group(2))
            m = SCORE.match(l)
            if m and (info["top"] is None or float(m.group(1)) > info["top"][0]):
                info["top"] = [float(m.group(1)), re.sub(r"\s+", " ", l.strip())[:170]]
    if info["active"] and info["tested"] is None and info["frac"] is None and now - mt > 120:
        info["active"] = False      # a plain result file without progress lines: only 'writing' while it is fresh
    return info


def runs(now, meta):
    groups = {}
    for p in glob.glob(os.path.join(ROOT, "*.txt")):
        try:
            if now - os.path.getmtime(p) > 30 * 3600:
                continue
        except OSError:
            continue
        base = os.path.basename(p); m = re.match(r"^(.*?)_(\d+)\.txt$", base)
        groups.setdefault(m.group(1) if m else base[:-4], []).append(p)
    res = []
    for stem, paths in groups.items():
        fs = sorted((file_info(p, now) for p in paths), key=lambda f: f["name"])
        md = meta.get(stem, {})
        g = {"stem": stem, "title": md.get("title"), "what": md.get("what"), "control": md.get("control"), "parts": len(fs), "done": sum(f["done"] for f in fs),
             "active": any(f["active"] for f in fs), "mtime": max(f["mtime"] for f in fs), "files": [{k: f[k] for k in ("name", "done", "active", "last", "mtime")} for f in fs],
             "elapsed": max((f["elapsed"] or 0) for f in fs) or None, "tests": sum(f["tests"] or 0 for f in fs) or None, "top": None, "frac": None, "seq": None}
        tops = [f["top"] for f in fs if f["top"]]
        if tops:
            g["top"] = max(tops, key=lambda t: t[0])
        if any(f["tested"] is not None for f in fs):
            seen = sum((f["tested"] or 0) + (f["skipped"] or 0) for f in fs); g["seq"] = sum(f["tested"] or 0 for f in fs)
            if md.get("total"):
                g["frac"] = min(1.0, seen / md["total"])
        elif any(f["frac"] is not None for f in fs):
            g["frac"] = sum((1.0 if f["done"] else (f["frac"] or 0.0)) for f in fs) / len(fs)
        if g["done"] == g["parts"]:
            g["frac"] = 1.0
        res.append(g)
    res.sort(key=lambda g: (-int(g["active"]), -int(g["frac"] is not None and g["active"]), -g["mtime"]))
    return res[:70]


def downloads():
    try:
        with open(os.path.join(HERE, "downloads.json"), encoding="utf-8") as f:
            return list(json.load(f)["files"].values())
    except Exception:
        return []


def commits():
    out = run(["git", "-C", ROOT, "log", "-8", "--format=%h%x09%ct%x09%s"])
    res = []
    for l in out.splitlines():
        p = l.split("\t", 2)
        if len(p) == 3:
            res.append({"hash": p[0], "time": int(p[1]), "subject": p[2][:160]})
    n = run(["git", "-C", ROOT, "rev-list", "--count", "HEAD"]).strip()
    return res, int(n) if n.isdigit() else None


def live(meta):
    now = time.time()
    with _lock:
        if _cache["live"] is not None and now - _cache["t"] < 3:
            return _cache["live"]
        cm, ncommit = commits()
        try:
            note_mt = os.path.getmtime(NOTE)
        except OSError:
            note_mt = None
        data = {"server_time": now, "jobs": jobs(), "runs": runs(now, meta), "downloads": downloads(), "commits": cm, "note_mtime": note_mt,
                "counts": {"scripts": len(glob.glob(os.path.join(SRC, "*.py"))), "results": len(glob.glob(os.path.join(ROOT, "*.txt"))), "commits": ncommit}}
        _cache["t"] = now; _cache["live"] = data
        return data


def notebook():
    try:
        mt = os.path.getmtime(NOTE)
    except OSError:
        return {"sections": [], "error": "analysis note not found"}
    if _cache["note_mt"] == mt:
        return _cache["note"]
    with open(NOTE, encoding="utf-8") as f:
        lines = f.read().splitlines()
    if lines and lines[0].strip() == "---":
        end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), 0); lines = lines[end + 1:]
    secs = []; cur = None
    for line in lines:
        m = re.match(r"^(#{1,3})\s+(.*)", line)
        if m:
            if len(m.group(1)) == 1:
                continue
            title = m.group(2).strip(); rounds = [int(x) for x in re.findall(r"Round (\d+)", title)]
            for k, v in ROUND_TITLES.items():
                if title.startswith(k):
                    rounds = v
            if rounds == [10]:
                rounds = [10, 11]
            cur = {"title": title, "level": len(m.group(1)), "rounds": rounds, "items": []}; secs.append(cur); continue
        if cur is None or not line.strip():
            continue
        if line.startswith("- "):
            cur["items"].append({"t": line[2:].strip(), "sub": []})
        elif re.match(r"^\s+- ", line) and cur["items"] and "sub" in cur["items"][-1]:
            cur["items"][-1]["sub"].append(line.strip()[2:])
        elif line.lstrip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells):
                continue
            if cur["items"] and "rows" in cur["items"][-1]:
                cur["items"][-1]["rows"].append(cells)
            else:
                cur["items"].append({"rows": [cells]})
        else:
            cur["items"].append({"p": line.strip()})
    data = {"mtime": mt, "sections": secs}
    _cache["note_mt"] = mt; _cache["note"] = data
    return data


class H(BaseHTTPRequestHandler):
    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def js(self, obj):
        self.send(200, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        u = urlparse(self.path); path = u.path
        if path == "/api/state":
            try:
                with open(os.path.join(HERE, "progress.json"), encoding="utf-8") as f:
                    state = json.load(f)
            except Exception as e:
                state = {"error": "progress.json unreadable: " + str(e)}
            state["live"] = live(state.get("runs", {}) if isinstance(state.get("runs"), dict) else {})
            try:
                with open(os.path.join(HERE, "board.json"), encoding="utf-8") as f:
                    state["board"] = json.load(f)
            except Exception as e:
                state["board"] = {"error": "board.json unreadable: " + str(e)}
            self.js(state)
        elif path == "/api/notebook":
            self.js(notebook())
        elif path == "/api/file":
            name = (parse_qs(u.query).get("name") or [""])[0]
            if not re.fullmatch(r"[A-Za-z0-9_.-]+\.txt", name) or not os.path.isfile(os.path.join(ROOT, name)):
                self.send(404, b"not found", "text/plain"); return
            p = os.path.join(ROOT, name)
            self.js({"name": name, "size": os.path.getsize(p), "mtime": os.path.getmtime(p), "lines": [l[:420] for l in read_tail(p, 14000)[-70:]]})
        elif path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                self.send(200, f.read(), "text/html; charset=utf-8")
        else:
            self.send(404, b"not found", "text/plain")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"Liber Primus dashboard on http://127.0.0.1:{PORT}")
    srv.serve_forever()
