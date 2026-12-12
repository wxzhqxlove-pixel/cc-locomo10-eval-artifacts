#!/usr/bin/env python3
"""Independent zero-dependency verifier for CC Full-Body v1.6.1 vs Raw Full-Context on LoCoMo-10.
Run: python verify_scores.py
"""
import collections, json, math, pathlib

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data"
JUDG = ROOT / "judging"
CN = {1: "Multi-Hop", 2: "Temporal", 3: "Open-Domain", 4: "Single-Hop", 5: "Adversarial"}

verd = {x["id"]: x for x in json.loads((JUDG / "hydrogen_blind_verdicts_3972.json").read_text(encoding="utf-8"))}
keymap = {tuple(v): k for k, v in json.loads((JUDG / "keymap.json").read_text(encoding="utf-8")).items()}
sysmap = json.loads((JUDG / "sysmap.json").read_text(encoding="utf-8"))

rows = {"fullcc": {}, "raw": {}}
for ci in range(10):
    for sn in ("fullcc", "raw"):
        for ln in (DATA / f"conv{ci}_{sn}.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            uid = f"{ci}:{r['qa_idx']}"
            iid = keymap[tuple(sysmap[sn][uid])]
            r["ok"] = (verd[iid]["label"] == "CORRECT")
            r["judge_reason"] = verd[iid]["reason"]
            rows[sn][uid] = r

def pct(vals, p):
    s = sorted(vals)
    return round(float(s[min(len(s)-1, max(0, int(math.ceil(p/100*len(s)))-1))]), 2) if s else 0.0

for title, convs in [
    ("UNSEEN HELD-OUT TEST SET (conv-1..9)", range(1, 10)),
    ("DEV / CALIBRATION SET (conv-0)", [0]),
    ("OFFICIAL ALL-10 DATASET (conv-0..9)", range(10)),
]:
    uids = [u for u in rows["fullcc"] if int(u.split(":")[0]) in convs]
    print(f"\n=== {title} (N={len(uids)}) ===")
    for sn in ("fullcc", "raw"):
        sub = [rows[sn][u] for u in uids]
        c14 = [r for r in sub if int(r["category"]) <= 4]
        ok_all = sum(r["ok"] for r in sub)
        ok_14 = sum(r["ok"] for r in c14)
        lats = [float(r.get("elapsed_s") or 0) for r in sub]
        hops = sum(int(r.get("hops") or 0) for r in sub) / len(sub)
        print(f"  {sn:6s} | All5: {ok_all:4d}/{len(sub)} ({ok_all/len(sub):.2%}) | Cat1-4: {ok_14:4d}/{len(c14)} ({ok_14/len(c14):.2%}) | hops={hops:.2f} | P50={pct(lats,50)}s P95={pct(lats,95)}s")
        cats = []
        for c in (1, 2, 3, 4, 5):
            sc = [r for r in sub if int(r["category"]) == c]
            cats.append(f"{CN[c]}={sum(r['ok'] for r in sc)}/{len(sc)}({sum(r['ok'] for r in sc)/len(sc):.1%})")
        print("         " + " | ".join(cats))
    cc_only = sum(1 for u in uids if rows["fullcc"][u]["ok"] and not rows["raw"][u]["ok"])
    raw_only = sum(1 for u in uids if (not rows["fullcc"][u]["ok"]) and rows["raw"][u]["ok"])
    both_ok = sum(1 for u in uids if rows["fullcc"][u]["ok"] and rows["raw"][u]["ok"])
    both_no = len(uids) - cc_only - raw_only - both_ok
    print(f"  2x2: BothOK={both_ok} | CC_Only={cc_only} | Raw_Only={raw_only} | BothWrong={both_no} | Net={cc_only-raw_only:+d}")

print("\n=== PER-CONVERSATION (conv-0..9) ===")
wins = 0
for ci in range(10):
    uids = [u for u in rows["fullcc"] if int(u.split(":")[0]) == ci]
    ca = sum(rows["fullcc"][u]["ok"] for u in uids)
    ra = sum(rows["raw"][u]["ok"] for u in uids)
    if ca > ra:
        wins += 1
    print(f"  conv-{ci}: CC={ca:3d}/{len(uids)} ({ca/len(uids):5.1%}) vs Raw={ra:3d}/{len(uids)} ({ra/len(uids):5.1%}) | Diff={(ca-ra)/len(uids)*100:+5.1f}%")
print(f"Sweep check: CC won {wins}/10 conversations.")
