#!/usr/bin/env bash
# Mix v6b (teacher's "v6b" Board notes): teacher-v6 rows filtered for the full-task regression of mix A, plus the first
# Gemma run's perception rows. From the checkout root, CPU, a few minutes; no images move here:
#
#   bash abc-halo/infra/sft/build_v6b.sh             # -> abc-halo/data/gemma-v6b/{train.jsonl,tokens.json,raw.jsonl.json}
#   UPLOAD=1 bash abc-halo/infra/sft/build_v6b.sh    # also to gs://abc-gwarm-data-c3-0/v6bmix/
#   OUT=abc-halo/data/gemma-v6c MIX=v6cmix EXTRA="v6b-reach:teacher-v6b/scratch v6b-v5:teacher-v6b-v5/traj" \
#       SEL_scratch="--drop-rungs reach,reach_above" SEL_student="--drop-carried-rungs reach,reach_above" \
#       EXTRA_TOKENS=abc-halo/data/teacher-v6b/tokens.json UPLOAD=1 bash abc-halo/infra/sft/build_v6b.sh   # v6c
#
# EXTRA adds row sets of other runs (tag:bucket path under gs://abc-teacher-v6-0/), selected the same way with their
# exact counts in EXTRA_TOKENS (count_tokens.py --per-row over files in directories named by the tags); their images
# are served under /MIX/images/<tag>/. SEL_<stage> passes extra select-rows options for one stage.
#
# Per stage, `make_teacher_dataset.py select-rows` keeps successes; give-ups only after a real attempt (a slip, or the
# object resting off the goal after a release) and at most GIVE_UP_SHARE of each rung's successes; no touch /
# grasp_lift / carry_to / full row with MAX_CHECKS+ correction checks before the first close; no row over MAX_TOKENS
# exact Gemma tokens (teacher-v6 tokens.json). Image paths become /MIX/images/<tag>/... as in experiments/gemma-v6
# (v6-<stage> for teacher-v6 rows, gwarm for perception rows), so gemma-v6.sky.yaml's image mounts serve it unchanged.
set -euo pipefail
[ -f abc-halo/run.py ] || { echo "run from the checkout root"; exit 2; }
D=abc-halo/data
OUT="${OUT:-$D/gemma-v6b}"
V6="$D/teacher-v6-rows"                      # each stage's sft-c3/train.jsonl from gs://abc-teacher-v6-0/teacher-v6/
REC="${REC:-$D/teacher-v6b/records}"         # each stage's episodes.jsonl from the same bucket
MAX_TOKENS="${MAX_TOKENS:-24576}"
PERC_A="${PERC_A:-6600}"                     # perception: target / grasp-point questions
PERC_B="${PERC_B:-3400}"                     # perception: held / absent / moved / object / half
T=abc-halo/scripts/make_teacher_dataset.py
SIM=${ABC_PY:-abc-halo/.venv/bin/python}     # select-rows imports abc_rl
MIX="${MIX:-v6bmix}"
mkdir -p "$OUT" "$V6" "$REC"
srcs=()
for s in scratch goal bottle student traj; do
    [ -s "$V6/$s.jsonl" ] || gcloud storage cp -q "gs://abc-teacher-v6-0/teacher-v6/$s/sft-c3/train.jsonl" "$V6/$s.jsonl"
    [ -s "$REC/$s.jsonl" ] || gcloud storage cp -q "gs://abc-teacher-v6-0/teacher-v6/$s/episodes.jsonl" "$REC/$s.jsonl"
    sel="SEL_$s"
    read -ra extra <<< "${!sel:-}"
    "$SIM" "$T" select-rows --records "$REC/$s.jsonl" --stage "$s" --tokens "$D/teacher-v6/tokens.json" \
        --ids "$OUT/ids-$s.txt" --give-up-share "${GIVE_UP_SHARE:-0.10}" --max-checks "${MAX_CHECKS:-6}" \
        --max-tokens "$MAX_TOKENS" "${extra[@]}" | cut -c1-200
    srcs+=(--source "$V6/$s.jsonl|episode@$OUT/ids-$s.txt")
done
for e in ${EXTRA:-}; do
    tag="${e%%:*}" path="${e#*:}"
    [ -s "$V6/$tag.jsonl" ] || gcloud storage cp -q "gs://abc-teacher-v6-0/$path/sft-c3/train.jsonl" "$V6/$tag.jsonl"
    [ -s "$REC/$tag.jsonl" ] || gcloud storage cp -q "gs://abc-teacher-v6-0/$path/episodes.jsonl" "$REC/$tag.jsonl"
    "$SIM" "$T" select-rows --records "$REC/$tag.jsonl" --stage "$tag" --tokens "$EXTRA_TOKENS" \
        --ids "$OUT/ids-$tag.txt" --give-up-share "${GIVE_UP_SHARE:-0.10}" --max-checks "${MAX_CHECKS:-6}" \
        --max-tokens "$MAX_TOKENS" | cut -c1-200
    srcs+=(--source "$V6/$tag.jsonl|episode@$OUT/ids-$tag.txt")
done
python3 abc-halo/infra/sft/mix_rows.py --out "$OUT/raw.jsonl" --seed "${SEED:-0}" "${srcs[@]}" \
    --source "$D/gemma-warm/train.jsonl|question=target/grippers|$PERC_A" \
    --source "$D/gemma-warm/train.jsonl|question=held/absent/moved/object/half|$PERC_B" | cut -c1-200
python3 - "$OUT/raw.jsonl" "$D/teacher-v6/tokens.json,${EXTRA_TOKENS:-}" "$MAX_TOKENS" "$OUT" <<'PY'
import collections, json, sys
from pathlib import Path
raw, tok_paths, maxtok, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])
tokens = {(Path(r["file"]).parent.name, r["id"]): r["tokens"]
          for p in tok_paths.split(",") if p for r in json.load(open(p))["per_row"]}
lengths, fam = collections.defaultdict(list), collections.Counter()
with open(out / "train.jsonl", "w") as f:
    for line in open(raw):
        r = json.loads(line)
        src = r["mix_source"].split("|")[0]
        if "teacher-v6-rows" in src:
            stem = Path(src).stem
            tag = stem if stem.startswith("v6b-") else "v6-" + stem
            n = tokens[(stem, r["id"])]
        else:
            tag, n = "gwarm", r["tokens_exact"]
        if n > maxtok:
            raise SystemExit(f"row {r['id']} has {n} tokens > {maxtok}")
        m = json.loads(r["messages"])
        for x in m:
            if isinstance(x["content"], list):
                for p in x["content"]:
                    if p.get("type") == "image":
                        rel = p["image"][p["image"].index("/images/") + len("/images/"):]
                        p["image"] = f"/MIX/images/{tag}/{rel}"
        r["messages"], r["tokens_exact"], r["mix_tag"] = json.dumps(m), n, tag
        f.write(json.dumps(r) + "\n")
        lengths[tag].append(n)
        if r.get("row_kind") == "episode":
            fam[r["family"]] += 1
def stats(xs):
    xs = sorted(xs); return {"rows": len(xs), "median": xs[len(xs)//2], "p95": xs[int(.95*len(xs))], "max": xs[-1], "tokens": sum(xs)}
allx = [n for v in lengths.values() for n in v]
rep = {"max_tokens": maxtok, "all": stats(allx), "by_source": {k: stats(v) for k, v in sorted(lengths.items())},
       "episode_rows_by_family": dict(fam)}  # success / give-up counts: teacher-v6b/ids-*.txt.json
(out / "tokens.json").write_text(json.dumps(rep, indent=1))
print("build " + json.dumps(rep))
PY
if [ "${UPLOAD:-0}" = 1 ]; then
    gcloud storage cp -q "$OUT/train.jsonl" "$OUT/tokens.json" "$OUT/raw.jsonl.json" "gs://abc-gwarm-data-c3-0/$MIX/"
    gcloud storage cp -q "$OUT"/ids-*.txt "$OUT"/ids-*.txt.json "gs://abc-gwarm-data-c3-0/$MIX/select/"
    echo "uploaded to gs://abc-gwarm-data-c3-0/$MIX/"
fi
