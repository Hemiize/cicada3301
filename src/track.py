"""Update the dashboard's progress.json.
  track.py now "what is being done"
  track.py event neg|clue|info "text"        (neg = ruled out, clue = finding, info = note)
  track.py round N "title" "outcome"
  track.py set key value                      (top-level text field, e.g. status_text)"""
import sys, os, json, time
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dashboard", "progress.json")


def load():
    with open(P, encoding="utf-8") as f:
        return json.load(f)


def save(d):
    d["updated"] = time.time()
    tmp = P + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline=chr(10)) as f:
        json.dump(d, f, ensure_ascii=False, indent=1)
    os.replace(tmp, P)


if __name__ == "__main__":
    cmd = sys.argv[1]; d = load()
    if cmd == "now":
        d["now"] = {"text": sys.argv[2], "since": time.time()}
    elif cmd == "event":
        d.setdefault("events", []).append({"t": time.time(), "kind": sys.argv[2], "text": sys.argv[3]})
        d["events"] = d["events"][-80:]
    elif cmd == "round":
        n = int(sys.argv[2]); rs = [r for r in d["rounds"] if r["n"] != n]
        rs.append({"n": n, "title": sys.argv[3], "outcome": sys.argv[4]}); rs.sort(key=lambda r: r["n"]); d["rounds"] = rs
    elif cmd == "set":
        d[sys.argv[2]] = sys.argv[3]
    save(d)
    print("ok")
