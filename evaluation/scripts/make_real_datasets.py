"""Convert real benchmarks into this repo's evaluation dataset format (see run_eval.py docstring).

  python evaluation/scripts/make_real_datasets.py --locomo path/to/locomo10.json --convs 3
  python evaluation/scripts/make_real_datasets.py --sequential          # chains: multi-topic long session, 3 distances

LoCoMo  -> evaluation/datasets/locomo_conv<N>.json       one session per conversation; gold = evidence turns (cat 1-4)
Chains  -> evaluation/datasets/sequential_filler<F>.json  six dependent-question chains in ONE long session, F unrelated
           turns between the constraints and the questions. The flight chain carries `supersedes` (ORACLE label: it
           shows the mechanism, not that updates can be detected automatically).
Timestamps are synthetic (one minute apart); LoCoMo's own dates are free text. Gold IDs are LoCoMo dia_ids ("D1:3").
"""
import argparse, json, pathlib, re
from datetime import datetime, timedelta, timezone

OUT = pathlib.Path(__file__).resolve().parents[1] / "datasets"
T0 = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)
ts = lambda i: (T0 + timedelta(minutes=i)).strftime("%Y-%m-%dT%H:%M:%SZ")

CHAINS = [  # (id, turns, question, gold idx, stale idx, supersedes: {turn_idx: [earlier_turn_idx]})
    ("japan_trip", ["I am planning a trip to Japan for 7 days.", "I prefer places with fewer crowds.", "My budget is about two thousand dollars."],
     "Can you suggest an itinerary?", [0, 1, 2], [], {}),
    ("allergy", ["I am allergic to peanuts.", "We are eating at a Thai restaurant tonight."], "Is the pad thai safe for me?", [0, 1], [], {}),
    ("flight_update", ["My flight is on Monday morning.", "Actually the airline moved my flight to Wednesday."], "When is my flight?", [1], [0], {1: [0]}),
    ("multi_hop_birthday", ["Mia's birthday is in March.", "I ordered a cake for her party."], "Which month is the cake needed for?", [0, 1], [], {}),
    ("diet_osaka", ["I only eat vegetarian food.", "I want to try the famous local restaurants in Osaka."], "Recommend a place for dinner.", [0, 1], [], {}),
    ("meeting", ["The meeting must be on Thursday.", "Priya cannot attend before noon.", "The weather has been nice this week."], "Schedule the meeting.", [0, 1], [], {}),
]
FILLER = ["Did you see the match yesterday", "The coffee machine at the office is broken again", "I need to water the plants tonight",
          "Traffic was terrible this morning", "My laptop battery drains very quickly", "We should repaint the living room",
          "That new series everyone talks about is overrated", "I forgot my umbrella at home", "The gym was crowded after work",
          "Remind me to call the plumber"]


def locomo(path, n):
    data = json.load(open(path))
    for ci, item in enumerate(data[:n]):
        conv, msgs, i = item["conversation"], [], 0
        for sk in sorted((k for k in conv if re.fullmatch(r"session_\d+", k)), key=lambda k: int(k.split("_")[1])):
            for t in conv[sk]:
                text = t["text"] + (f" [image: {t['blip_caption']}]" if t.get("blip_caption") else "")
                msgs.append({"message_id": t["dia_id"], "speaker": t["speaker"], "content": text, "timestamp": ts(i), "metadata": {}}); i += 1
        known, qs = {m["message_id"] for m in msgs}, []
        for k, q in enumerate(item["qa"]):
            if q.get("category") == 5 or not q.get("evidence"):
                continue
            gold = sorted({p for e in q["evidence"] for p in re.split(r"[;,\s]+", e) if re.fullmatch(r"D\d+:\d+", p)} & known)
            if gold:
                qs.append({"query_id": f"q{k}", "query": q["question"], "relevant_message_ids": gold, "note": f"locomo category {q['category']}"})
        p = OUT / f"locomo_conv{ci}.json"
        p.write_text(json.dumps({"description": f"LoCoMo conversation {ci} (gold = evidence turns, categories 1-4)", "session_id": f"locomo{ci}",
                                 "messages": msgs, "queries": qs}, indent=1))
        print("wrote", p.name, len(msgs), "messages", len(qs), "queries")


def sequential():
    for nf in (0, 10, 40):
        msgs, ids, i = [], {}, 0
        for cid, turns, *_ in CHAINS:
            for j, t in enumerate(turns):
                mid = f"{cid}_{j}"; ids[(cid, j)] = mid
                sup = []
                msgs.append({"message_id": mid, "speaker": "user", "content": t, "timestamp": ts(i), "metadata": {}, "_c": (cid, j)}); i += 1
        for k in range(nf):
            msgs.append({"message_id": f"filler_{k}", "speaker": "user", "content": FILLER[k % len(FILLER)], "timestamp": ts(i), "metadata": {}}); i += 1
        for m in msgs:                                      # oracle supersession labels
            c = m.pop("_c", None)
            if c:
                for cid, _, _, _, _, sup in CHAINS:
                    if cid == c[0] and c[1] in sup:
                        m["supersedes"] = [ids[(cid, e)] for e in sup[c[1]]]
        qs = [{"query_id": cid, "query": q, "relevant_message_ids": [ids[(cid, g)] for g in gold],
               "stale_message_ids": [ids[(cid, s)] for s in stale], "note": "sequential / dependent question"}
              for cid, _, q, gold, stale, _ in CHAINS]
        p = OUT / f"sequential_filler{nf}.json"
        p.write_text(json.dumps({"description": f"6 dependent-question chains in one long session, {nf} unrelated turns before the questions "
                                 "(STARTER SET: author >=50 chains with two labellers for the paper)", "session_id": f"seq{nf}",
                                 "messages": msgs, "queries": qs}, indent=1))
        print("wrote", p.name, len(msgs), "messages", len(qs), "queries")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--locomo"); ap.add_argument("--convs", type=int, default=3); ap.add_argument("--sequential", action="store_true")
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    if a.locomo: locomo(a.locomo, a.convs)
    if a.sequential: sequential()
