"""Local progress dashboard for the Liber Primus work.  Serves index.html and /api/state.
/api/state = progress.json (maintained with src/track.py) + live facts read from the machine:
running analysis jobs, the newest result files with their last line, the latest commits.
Binds to 127.0.0.1 only.  Usage: python -I dashboard/server.py [port]"""
import sys, os, json, re, time, glob, subprocess, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "src")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8377
_cache = {"t": 0.0, "live": None}
_lock = threading.Lock()


def run(cmd, timeout=8):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace").stdout
    except Exception:
        return ""


def jobs():
    out = run(["wmic", "process", "where", "name='python.exe'", "get", "CommandLine,CreationDate,ProcessId", "/format:csv"])
    scripts = {os.path.basename(p) for p in glob.glob(os.path.join(SRC, "*.py"))}
    res = []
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
        res.append({"pid": int(parts[2]), "script": os.path.basename(toks[hit]), "args": " ".join(toks[hit + 1:])[:80], "started": started})
    res.sort(key=lambda j: j["started"] or 0)
    return res


def tail(path, nbytes=3000):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); size = f.tell(); f.seek(max(0, size - nbytes))
            lines = [l.strip() for l in f.read().decode("utf-8", "replace").splitlines() if l.strip()]
        return lines
    except Exception:
        return []


def outputs(now):
    files = [(os.path.getmtime(p), p) for p in glob.glob(os.path.join(ROOT, "*.txt"))]
    files = sorted((f for f in files if now - f[0] < 12 * 3600), reverse=True)[:8]
    res = []
    for mt, p in files:
        lines = tail(p)
        last = lines[-1] if lines else ""
        done = bool(re.fullmatch(r"\[\d+s\]", last))
        prog = None
        for l in reversed(lines):
            m = re.search(r"(\d+)\s*/\s*(\d+)\s+streams", l)
            if m:
                prog = [int(m.group(1)), int(m.group(2))]; break
        shown = lines[-2] if done and len(lines) > 1 else last
        res.append({"name": os.path.basename(p), "mtime": mt, "last": shown[:170], "done": done,
                    "active": (now - mt < 150) and not done, "progress": None if done else prog})
    return res


def commits():
    out = run(["git", "-C", ROOT, "log", "-6", "--format=%h%x09%ct%x09%s"])
    res = []
    for l in out.splitlines():
        p = l.split("\t", 2)
        if len(p) == 3:
            res.append({"hash": p[0], "time": int(p[1]), "subject": p[2][:140]})
    n = run(["git", "-C", ROOT, "rev-list", "--count", "HEAD"]).strip()
    return res, int(n) if n.isdigit() else None


def live():
    now = time.time()
    with _lock:
        if _cache["live"] is not None and now - _cache["t"] < 3:
            return _cache["live"]
        cm, ncommit = commits()
        data = {"server_time": now, "jobs": jobs(), "outputs": outputs(now), "commits": cm,
                "counts": {"scripts": len(glob.glob(os.path.join(SRC, "*.py"))), "results": len(glob.glob(os.path.join(ROOT, "*.txt"))), "commits": ncommit}}
        _cache["t"] = now; _cache["live"] = data
        return data


class H(BaseHTTPRequestHandler):
    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/state":
            try:
                with open(os.path.join(HERE, "progress.json"), encoding="utf-8") as f:
                    state = json.load(f)
            except Exception as e:
                state = {"error": "progress.json unreadable: " + str(e)}
            state["live"] = live()
            self.send(200, json.dumps(state).encode("utf-8"), "application/json; charset=utf-8")
        elif path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                self.send(200, f.read(), "text/html; charset=utf-8")
        else:
            self.send(404, b"not found", "text/plain")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"dashboard on http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
