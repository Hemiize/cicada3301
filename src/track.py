"""Update the dashboard's progress.json.
  track.py now "what is being done"
  track.py event neg|clue|info "text"        (neg = ruled out, clue = finding, info = note)
  track.py round N "title" "outcome"
  track.py track ID running|finished|waiting "note" ["name" main|subagent]     (parallel work tracks)
  track.py test N "what" TESTS "largest score" "planted control" negative|running|open|positive ["detail"]
                                              (ledger row of round N; TESTS = number or -; a row with the same 'what' is replaced)
  track.py run STEM TOTAL "title" "what" ["control"]       (describe result files STEM_*.txt; TOTAL = items for the progress bar or -)
  track.py ask "text" | track.py ask clear    (question waiting for the owner)
  track.py set key value                      (top-level text field, e.g. status_text)
  track.py plan ID queued|running|done|negative|positive|blocked ["result"]     (plan step in board.json)
  track.py grade ID firm|lead|weak|dropped ["note"]                             (evidence item in board.json)"""
import sys, os, json, time
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dashboard", "progress.json")
B = os.path.join(os.path.dirname(P), "board.json")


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
    cmd = sys.argv[1]; d = load(); a = sys.argv
    if cmd == "now":
        d["now"] = {"text": a[2], "since": time.time()}
    elif cmd == "event":
        d.setdefault("events", []).append({"t": time.time(), "kind": a[2], "text": a[3]})
        d["events"] = d["events"][-400:]
    elif cmd == "round":
        n = int(a[2]); rs = [r for r in d["rounds"] if r["n"] != n]
        rs.append({"n": n, "title": a[3], "outcome": a[4]}); rs.sort(key=lambda r: r["n"]); d["rounds"] = rs
    elif cmd == "track":
        ts = d.setdefault("tracks", []); old = next((t for t in ts if t["id"] == a[2]), None)
        if old is None:
            old = {"id": a[2], "name": a[5] if len(a) > 5 else a[2], "who": a[6] if len(a) > 6 else "main"}; ts.append(old)
        old.update(status=a[3], note=a[4], t=time.time())
        if len(a) > 5:
            old["name"] = a[5]
        if len(a) > 6:
            old["who"] = a[6]
    elif cmd == "test":
        ts = d.setdefault("tests", []); row = {"round": int(a[2]), "what": a[3], "tests": None if a[4] == "-" else int(a[4].replace(",", "")), "top": a[5], "control": a[6],
                                               "verdict": a[7], "detail": a[8] if len(a) > 8 else ""}
        i = next((i for i, t in enumerate(ts) if t["what"] == a[3] and t["round"] == row["round"]), None)
        if i is None:
            ts.append(row)
        else:
            if not row["detail"]:
                row["detail"] = ts[i].get("detail", "")
            ts[i] = row
    elif cmd == "run":
        d.setdefault("runs", {})[a[2]] = {"total": None if a[3] == "-" else int(a[3]), "title": a[4], "what": a[5], "control": a[6] if len(a) > 6 else None}
    elif cmd == "ask":
        d["asks"] = [] if a[2] == "clear" else d.get("asks", []) + [{"text": a[2], "t": time.time()}]
    elif cmd == "set":
        d[a[2]] = a[3]
    elif cmd in ("plan", "grade"):
        with open(B, encoding="utf-8") as f:
            b = json.load(f)
        if cmd == "plan":
            st = next(x for x in b["plan"] if x["id"] == a[2]); st["status"] = a[3]
            if len(a) > 4:
                st["result"] = a[4]
        else:
            ev = next(x for x in b["evidence"] if x["id"] == a[2]); ev["grade"] = a[3]
            if len(a) > 4:
                ev["note"] = a[4]
        b["updated"] = time.time()
        with open(B + ".tmp", "w", encoding="utf-8", newline=chr(10)) as f:
            json.dump(b, f, ensure_ascii=False, indent=1)
        os.replace(B + ".tmp", B)
    save(d)
    print("ok")
