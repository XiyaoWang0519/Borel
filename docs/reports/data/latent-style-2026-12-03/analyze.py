"""Per-arm strength and how the play changed, from steer_probe.py records."""
import json, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "../habit-reading-2026-12-03")
from lib import BOMBS, walk, our_team

def rk(kind, cards, level):
    wild = level * 4 + 1
    return (kind, tuple(sorted(100 if c == wild else (c if c >= 52 else c // 4) for c in cards)))

def stats(recs):
    c = Counter()
    for r in recs:
        lv = r["level"]; c["rounds"] += 1; c["net"] += r["rewards"][our_team(r)]
        for row in walk(r):
            if not row["mine"]: continue
            k = row["kind"]
            if not row["forced"] and row["m"]:
                c["dec"] += 1
                top = row["m"]["top"][0]
                c["differ"] += rk(top[0], top[1], lv) != rk(k, row["cards"], lv)
            if k in BOMBS:
                c["bombs"] += 1; c["bombs_early"] += len(row["hand"]) >= 20
            if row["lead"]:
                c["leads"] += 1; c["lead_" + ("Bomb" if k in BOMBS else k)] += 1; c["lead_cards"] += len(row["cards"])
            elif not row["forced"] and row["top"] is not None:
                if row["top"][0] % 2 != row["seat"] % 2:
                    c["fo"] += 1; c["fo_pass"] += k == "Pass"; c["fo_bomb"] += k in BOMBS
                else:
                    c["fp"] += 1; c["fp_over"] += k != "Pass"
            if k == "Single" and row["cards"][0] == 53:
                c["bj"] += 1; c["bj_early"] += len(row["hand"]) >= 20
    n = c["rounds"]
    return dict(rounds=n, net=c["net"] / n, differ=c["differ"] / max(c["dec"], 1) * 100,
                bombs=c["bombs"] / n, bomb_early=c["bombs_early"] / max(c["bombs"], 1) * 100,
                lead_single=c["lead_Single"] / max(c["leads"], 1) * 100, lead_pair=c["lead_Pair"] / max(c["leads"], 1) * 100,
                lead_straight=c["lead_Straight"] / max(c["leads"], 1) * 100, lead_fh=c["lead_FullHouse"] / max(c["leads"], 1) * 100,
                lead_cards=c["lead_cards"] / max(c["leads"], 1),
                pass_opp=c["fo_pass"] / max(c["fo"], 1) * 100, bomb_opp=c["fo_bomb"] / max(c["fo"], 1) * 100,
                over_partner=c["fp_over"] / max(c["fp"], 1) * 100, bj_early=c["bj_early"] / max(c["bj"], 1) * 100)

KEYS = ("differ", "bombs", "bomb_early", "lead_single", "lead_pair", "lead_straight", "lead_fh", "lead_cards", "pass_opp", "bomb_opp", "over_partner", "bj_early")

if __name__ == "__main__":
    by = defaultdict(list)
    for line in open(sys.argv[1]):
        r = json.loads(line)
        if r["status"] == "ok": by[r["arm"]].append(r)
    base = {(r["deal"], r["seating"]): r["rewards"][our_team(r)] for r in by.get("base", [])}
    rng = np.random.default_rng(0)
    print(f"{'arm':22s} {'net':>7s} {'vs base (paired)':>24s} " + " ".join(f"{k[:9]:>9s}" for k in KEYS))
    for arm, recs in by.items():
        s = stats(recs)
        line = f"{arm:22s} {s['net']:+7.3f} "
        if base and arm != "base":
            d = defaultdict(float)
            for r in recs: d[r["deal"]] += r["rewards"][our_team(r)] - base[(r["deal"], r["seating"])]
            x = np.array(list(d.values())); n = len(recs)
            boots = x[rng.integers(0, len(x), size=(3000, len(x)))].sum(1) / n
            line += f"{x.sum() / n:+.3f} [{np.percentile(boots, 2.5):+.2f},{np.percentile(boots, 97.5):+.2f}] "
        else:
            line += " " * 25
        print(line + " ".join(f"{s[k]:9.2f}" for k in KEYS))
