#!/usr/bin/env bash
# Second Gemma-4-26B-A4B warm start: teacher's mix A on teacher-v6 (teacher's "teacher-v6 DONE" note). On this host,
# from the checkout root (CPU, a few minutes; no images move here, the VM copies them from the buckets):
#
#   MAXTOK=32768 bash abc-halo/experiments/gemma-v6/build.sh       # -> abc-halo/data/gemma-v6/train.jsonl + report
#   UPLOAD=1 ...                                                      # also to gs://abc-gwarm-data-c3-0/v6mix/ (MAXTOK 40960 keeps every row; the VM's prep cuts at max_length)
#
# Mix A (seed 0, infra/sft/mix_rows.py): every teacher-v6 row (scratch, goal, bottle, student, traj) with exact Gemma
# tokens <= MAXTOK (teacher's tokens.json, per row id), plus 7,384 of the first Gemma run's 12,000 perception rows
# (4,900 target/grippers at check states, 2,484 held/absent/moved/object/half). No teacher-v4/v5 episode rows.
# Image paths are rewritten to /MIX/images/<source>/... : v6-<stage> for v6 rows (the VM copies
# gs://abc-teacher-v6-0/teacher-v6/<stage>/sft-c3/images there), gwarm for perception rows (the first run's data bucket).
set -euo pipefail
[ -f abc-halo/run.py ] || { echo "run from the checkout root"; exit 2; }
D=abc-halo/data
MAXTOK="${MAXTOK:-32768}"
OUT="${OUT:-$D/gemma-v6}"
V6="$D/teacher-v6-rows"
mkdir -p "$OUT" "$V6"
for s in scratch goal bottle student traj; do
    [ -s "$V6/$s.jsonl" ] || gcloud storage cp -q "gs://abc-teacher-v6-0/teacher-v6/$s/sft-c3/train.jsonl" "$V6/$s.jsonl"
done
python3 abc-halo/infra/sft/mix_rows.py --out "$OUT/raw.jsonl" --seed "${SEED:-0}" \
    --source "$V6/scratch.jsonl" --source "$V6/goal.jsonl" --source "$V6/bottle.jsonl" \
    --source "$V6/student.jsonl" --source "$V6/traj.jsonl" \
    --source "$D/gemma-warm/train.jsonl|question=target/grippers|4900" \
    --source "$D/gemma-warm/train.jsonl|question=held/absent/moved/object/half|2484" | tail -1
python3 - "$OUT/raw.jsonl" "$D/teacher-v6/tokens.json" "$MAXTOK" "$OUT" <<'PY'
import collections, json, sys
from pathlib import Path
raw, tok_path, maxtok, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
tokens = {(Path(r["file"]).parent.name, r["id"]): r["tokens"] for r in json.load(open(tok_path))["per_row"]}
kept, dropped, lengths = 0, collections.Counter(), collections.defaultdict(list)
turns_dropped = collections.Counter()
with open(out / "train.jsonl", "w") as f:
    for line in open(raw):
        r = json.loads(line)
        src = r["mix_source"].split("|")[0]
        if "teacher-v6-rows" in src:
            tag = "v6-" + Path(src).stem
            n = tokens[(Path(src).stem, r["id"])]
        else:
            tag, n = "gwarm", r["tokens_exact"]
        if n > maxtok:
            dropped[tag] += 1
            turns_dropped[r["n_assistant"]] += 1
            continue
        m = json.loads(r["messages"])
        for x in m:
            if isinstance(x["content"], list):
                for p in x["content"]:
                    if p.get("type") == "image":
                        rel = p["image"][p["image"].index("/images/") + len("/images/"):]
                        p["image"] = f"/MIX/images/{tag}/{rel}"
        r["messages"], r["tokens_exact"], r["mix_tag"] = json.dumps(m), n, tag
        f.write(json.dumps(r) + "\n")
        kept += 1
        lengths[tag].append(n)
def stats(xs):
    xs = sorted(xs); return {"rows": len(xs), "median": xs[len(xs)//2], "p95": xs[int(.95*len(xs))], "max": xs[-1],
                             "tokens": sum(xs)}
allx = [n for v in lengths.values() for n in v]
rep = {"maxtok": maxtok, "kept": kept, "dropped_by_source": dict(dropped), "dropped_by_turns": dict(sorted(turns_dropped.items())),
       "all": stats(allx), "by_source": {k: stats(v) for k, v in sorted(lengths.items())}}
(out / "tokens.json").write_text(json.dumps(rep, indent=1))
print("build " + json.dumps(rep))
PY
if [ "${UPLOAD:-0}" = 1 ]; then
    gcloud storage cp -q "$OUT/train.jsonl" "$OUT/tokens.json" "$OUT/raw.jsonl.json" "gs://abc-gwarm-data-c3-0/v6mix/"
    echo "uploaded to gs://abc-gwarm-data-c3-0/v6mix/"
fi
