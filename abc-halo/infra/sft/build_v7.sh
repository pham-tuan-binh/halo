#!/usr/bin/env bash
# Mix v7: mix v6c with its grasp_lift / carry_to / full teacher-v6 rows (scratch, student, bottle) replaced by
# teacher-v7's wrist-view rows, selected exactly as for v6c (`make_teacher_dataset.py select-rows`: successes, give-ups
# after a real attempt and at most GIVE_UP_SHARE per rung, no 6+ correction checks before closing, no row over
# MAX_TOKENS exact Gemma tokens, no trained reading of an image past contract v3's 24-image cap). Everything else in v6c (reach, touch, goal, traj, perception rows) is kept as is.
# Run after teacher_v7.sh on the same host:
#
#   BUCKET=gs://abc-teacher-v6-0/teacher-v7 MIX=gs://abc-gwarm-data-c3-0/v7mix bash abc-halo/infra/sft/build_v7.sh
#
# v7 images are served under /MIX/images/v7-<stage>/ from $BUCKET/<stage>/sft-c3/images (a training job adds those
# three links to the v6c ones). Writes $OUT/{train.jsonl,tokens.json,stats.json}.
set -euo pipefail
ROOT=${ROOT:-$HOME/abc-runs/teacher-v7}
OUT=${OUT:-$ROOT/mix}
V6C=${V6C:-gs://abc-gwarm-data-c3-0/v6cmix}
MAX_TOKENS=${MAX_TOKENS:-24576}
MODEL=${MODEL:-google/gemma-4-26B-A4B-it}
REVISION=${REVISION:-4d7ae4984b7db7de8f8457170b3f1a419ee76d52}
TEMPLATE=${TEMPLATE:-abc-halo/templates/gemma4-image-nothink.jinja}
SIM=${ABC_PY:-abc-halo/.venv/bin/python}
HALO=${HALO_PY:-abc-halo/.venv-halo/bin/python}
T=abc-halo/scripts/make_teacher_dataset.py
STAGES="scratch student bottle"
mkdir -p "$OUT/rows"
[ -s "$OUT/v6c.jsonl" ] || gcloud storage cp -q "$V6C/train.jsonl" "$OUT/v6c.jsonl"
files=()
for s in $STAGES; do  # select-rows finds a row's tokens by the name of the directory of its file
    mkdir -p "$OUT/rows/v7-$s"
    cp "$ROOT/$s/sft-c3/train.jsonl" "$OUT/rows/v7-$s/train.jsonl"
    files+=("$OUT/rows/v7-$s/train.jsonl")
done
$HALO abc-halo/infra/sft/count_tokens.py --rows "${files[@]}" --out "$OUT/tokens-v7.json" --per-row \
    --model "$MODEL" --revision "$REVISION" --template "$TEMPLATE" --image-size "${IMAGE_SIZE:-640x480}" \
    > "$OUT/tokens.log" 2>&1  # every frame (top and wrist) is 640x480; rows name sft/, renamed sft-c3/
tail -1 "$OUT/tokens.log" | cut -c1-400
for s in $STAGES; do
    $SIM $T select-rows --records "$ROOT/$s/episodes.jsonl" --stage "v7-$s" --tokens "$OUT/tokens-v7.json" \
        --ids "$OUT/ids-v7-$s.txt" --give-up-share "${GIVE_UP_SHARE:-0.10}" --max-checks "${MAX_CHECKS:-6}" \
        --max-tokens "$MAX_TOKENS" | cut -c1-300
done
python3 - "$OUT" "$ROOT" "$MAX_TOKENS" <<'PY'
import collections, json, sys
from pathlib import Path
out, root, maxtok = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
GRASP = {"grasp_lift", "carry_to", "full"}
REPLACED = {"v6-scratch", "v6-student", "v6-bottle"}
tokens = {(Path(r["file"]).parent.name, r["id"]): r["tokens"]
          for r in json.loads((out / "tokens-v7.json").read_text())["per_row"]}
stats = collections.Counter()
lengths, fam = collections.defaultdict(list), collections.Counter()
def wrist(m):
    return any(isinstance(x["content"], list) and any("_wrist" in p.get("text", "") for p in x["content"]
               if p.get("type") == "text") for x in m)
with open(out / "train.jsonl", "w") as f:
    for line in open(out / "v6c.jsonl"):
        r = json.loads(line)
        if r.get("mix_tag") in REPLACED and r.get("rung") in GRASP:
            stats["v6c_rows_replaced"] += 1
            continue
        f.write(line if line.endswith("\n") else line + "\n")
        lengths[r["mix_tag"]].append(r["tokens_exact"])
        stats["rows_with_wrist"] += wrist(json.loads(r["messages"]))
        if r.get("row_kind") == "episode":
            fam[r["family"]] += 1
    for s in ("scratch", "student", "bottle"):
        tag = f"v7-{s}"
        keep = set((out / f"ids-{tag}.txt").read_text().split())
        for line in open(out / "rows" / tag / "train.jsonl"):
            r = json.loads(line)
            if r["episode"] not in keep:
                continue
            if r.get("unseen_image_readings"):  # a trained reading of an image past the 24-image cap
                stats[f"dropped_unseen_{tag}"] += 1
                continue
            n = tokens[(tag, r["id"])]
            if n > maxtok:
                raise SystemExit(f"row {r['id']} has {n} tokens > {maxtok}")
            m = json.loads(r["messages"])
            for x in m:
                if isinstance(x["content"], list):
                    for p in x["content"]:
                        if p.get("type") == "image":
                            rel = p["image"][p["image"].index("/images/") + len("/images/"):]
                            p["image"] = f"/MIX/images/{tag}/{rel}"
            r.update(messages=json.dumps(m), tokens_exact=n, mix_tag=tag, mix_source=f"{tag}|episode@ids-{tag}.txt")
            f.write(json.dumps(r) + "\n")
            lengths[tag].append(n)
            stats["rows_with_wrist"] += wrist(m)
            fam[r["family"]] += 1
def st(xs):
    xs = sorted(xs); return {"rows": len(xs), "median": xs[len(xs)//2], "p95": xs[int(.95*len(xs))], "max": xs[-1], "tokens": sum(xs)}
allx = [n for v in lengths.values() for n in v]
# Teacher success per family (settled), over every played v7 episode of each stage.
succ = collections.defaultdict(lambda: [0, 0])
for s in ("scratch", "student", "bottle"):
    for line in open(root / s / "episodes.jsonl"):
        e = json.loads(line); sm = e.get("summary") or {}
        if not sm or sm.get("terminal_reason") == "infrastructure_failure":
            continue
        v = sm.get("settled_success"); ok = bool(sm.get("success") if v is None else v)
        succ[(s, e["family"])][0] += ok; succ[(s, e["family"])][1] += 1
rep = {"max_tokens": maxtok, "all": st(allx), "by_source": {k: st(v) for k, v in sorted(lengths.items())},
       "rows_with_wrist_frame": stats["rows_with_wrist"], "share_rows_with_wrist_frame": round(stats["rows_with_wrist"] / len(allx), 4),
       "v6c_rows_replaced": stats["v6c_rows_replaced"],
       "v7_rows_dropped_unseen_images": {k: v for k, v in stats.items() if k.startswith("dropped_unseen_")}, "episode_rows_by_family": dict(fam),
       "teacher_v7_settled_success": {f"{s}/{fm}": {"success": a, "played": b, "rate": round(a / b, 3)} for (s, fm), (a, b) in sorted(succ.items())}}
(out / "tokens.json").write_text(json.dumps(rep, indent=1))
print("build " + json.dumps(rep))
PY
if [ -n "${MIX:-}" ]; then
    gcloud storage cp -q "$OUT/train.jsonl" "$OUT/tokens.json" "$OUT/tokens-v7.json" "$MIX/"
    gcloud storage cp -q "$OUT"/ids-*.txt "$OUT"/ids-*.txt.json "$MIX/select/"
    echo "uploaded to $MIX/"
fi
