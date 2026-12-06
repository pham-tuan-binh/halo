#!/usr/bin/env bash
# teacher-v7 kinematics study (SDK profile minimal_v3_unaided, robot.ik & co.): paired reruns of teacher-v6
# from-scratch episodes, and a small sample of v3 rows. Nothing is trained. From the checkout root of a CPU
# host set up by abc-halo/infra/sky/host_setup.sh cpu:
#
#   sky launch -c abc-teacher-kin abc-halo/infra/sky/cpu.sky.yaml --infra gcp --cpus 32+ --memory 64+ --use-spot \
#       -i 20 --down -y --env TARGET=setup
#   sky exec abc-teacher-kin --name kin 'cd ~/sky_workdir && BUCKET=gs://abc-teacher-v6-0/teacher-v7-kin \
#       bash abc-halo/infra/sft/teacher_v7_kin.sh'
#
# Stages (STAGES, each under $ROOT/<stage>/):
#   select   the paired ids: every played unaided teacher-v6 scratch / teacher-v6b reach episode that hit an
#            unreachable move, plus N_CONTROL random others (seeded)
#   v2fix    those specs again under minimal_v2_unaided with today's backend (an offset target out of reach is
#            planned as commanded): the backend fix alone
#   v3       the same specs under minimal_v3_unaided (robot.ik in every move): the fix plus the kinematics calls
#   compare  v6 as recorded vs v2fix vs v3, per group (unreachable / control): settled success, turns, stops,
#            refusals left, ik substitutions -> compare.json
#   sample   N_SAMPLE v3 episodes as contract-v3 rows -> sample/sft-c3/: first ids where v3 acted on the
#            planner's answer, then ids v6 had a move refused in, a fifth controls
set -euo pipefail
ROOT=${ROOT:-$HOME/abc-runs/teacher-v7-kin}
STAGES=${STAGES:-select v2fix v3 compare sample}
SRC=${SRC:-gs://abc-teacher-v6-0}
N_CONTROL=${N_CONTROL:-300}
N_SAMPLE=${N_SAMPLE:-50}
MAX_TURNS=${MAX_TURNS:-20}
CONTRACT=${CONTRACT:-abc-halo/baseline-sample/signal/configs/signal-v3.yaml}
W=${W:-$(( $(nproc --all) - 2 ))}
SIM=${ABC_PY:-abc-halo/.venv/bin/python}
HALO=${HALO_PY:-abc-halo/.venv-halo/bin/python}
T=abc-halo/scripts/make_teacher_dataset.py
ABC_ROOT=${ABC_ROOT:-$($SIM -c "import sys; sys.path.insert(0, 'abc-halo'); from pipeline.stages import abc_root; print(abc_root())")}
export ABC_ROOT LP_NUM_THREADS=1
if [ -z "${MUJOCO_GL:-}" ]; then
    MUJOCO_GL=$($SIM -c "from abc_halo.runtime import select_gl_backend as s; print(s())")
    export MUJOCO_GL PYOPENGL_PLATFORM=$MUJOCO_GL
fi
REC="$ROOT/records"
RECS="$REC/scratch.jsonl,$REC/v6b-reach.jsonl"
mkdir -p "$REC"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$ROOT/stages.log"; }
log "start stages='$STAGES' root=$ROOT w=$W rev=$(git rev-parse --short HEAD 2>/dev/null || echo none)"
[ -s "$REC/scratch.jsonl" ] || gcloud storage cp -q "$SRC/teacher-v6/scratch/episodes.jsonl" "$REC/scratch.jsonl"
[ -s "$REC/v6b-reach.jsonl" ] || gcloud storage cp -q "$SRC/teacher-v6b/scratch/episodes.jsonl" "$REC/v6b-reach.jsonl"

for stage in $STAGES; do
    case "$stage" in
    select)
        python3 - "$RECS" "$N_CONTROL" "$ROOT/ids-paired.txt" <<'PY' | tee -a "$ROOT/stages.log"
import json, random, sys
paths, n_control, out = sys.argv[1].split(","), int(sys.argv[2]), sys.argv[3]
event, other = [], []
for path in paths:
    for line in open(path):
        r = json.loads(line)
        s = r.get("summary")
        if not s or s["terminal_reason"] == "infrastructure_failure" or "state_bin" in r or r.get("aided"):
            continue
        (event if "unreachable" in r["events"] else other).append(r["id"])
control = sorted(random.Random(0).sample(sorted(other), n_control))
open(out, "w").write("\n".join(sorted(event) + control) + "\n")
open(out + ".json", "w").write(json.dumps({"unreachable": sorted(event), "control": control}))
print(f"select unreachable={len(event)} control={len(control)} of {len(other)}")
PY
        ;;
    v2fix|v3)
        iface=$([ "$stage" = v3 ] && echo minimal_v3_unaided || echo minimal_v2_unaided)
        $SIM $T generate --out "$ROOT/$stage" --respec "$RECS" --respec-ids "$ROOT/ids-paired.txt" \
            --interface "$iface" --max-turns "$MAX_TURNS" --workers "$W" > "$ROOT/$stage.generate.log" 2>&1
        log "$stage $(tail -1 "$ROOT/$stage.generate.log" | cut -c1-200)" ;;
    compare)
        python3 - "$RECS" "$ROOT" <<'PY' | tee -a "$ROOT/stages.log"
import json, sys
from pathlib import Path
paths, root = sys.argv[1].split(","), Path(sys.argv[2])
groups = json.loads((root / "ids-paired.txt.json").read_text())
group_of = {i: g for g, ids in groups.items() for i in ids}
def load(files):
    out = {}
    for f in files:
        for line in open(f):
            r = json.loads(line)
            if r["id"] in group_of:
                out[r["id"]] = r
    return out
arms = {"v6": load(paths), "v2fix": load([root / "v2fix/episodes.jsonl"]), "v3": load([root / "v3/episodes.jsonl"])}
def ok(r):
    s = r.get("summary") or {}
    v = s.get("settled_success")
    return bool(s.get("success") if v is None else v)
def stats(recs):
    played = [r for r in recs if (r.get("summary") or {}).get("terminal_reason") not in (None, "infrastructure_failure")]
    n = len(played) or 1
    return {
        "played": len(played),
        "settled_success": round(sum(ok(r) for r in played) / n, 4),
        "mean_turns": round(sum(r["summary"]["turns"] for r in played) / n, 2),
        "out_of_reach_stop": sum("out of reach" in (r.get("done_message") or "") for r in played),
        "unreachable_event": sum("unreachable" in r["events"] for r in played),
        "ik_nearest": sum("ik_nearest" in r["events"] for r in played),
        "offset_fallbacks": sum(r.get("execution_offset_fallbacks") or 0 for r in played),
    }
rep = {}
for g in groups:
    ids = [i for i in groups[g] if all(i in a for a in arms.values())]
    rep[g] = {"paired": len(ids), **{name: stats([a[i] for i in ids]) for name, a in arms.items()}}
    for x, y in (("v6", "v2fix"), ("v6", "v3"), ("v2fix", "v3")):
        flips = [(ok(arms[x][i]), ok(arms[y][i])) for i in ids]
        rep[g][f"{x}->{y}"] = {"fail->success": sum(a < b for a, b in flips), "success->fail": sum(a > b for a, b in flips)}
(root / "compare.json").write_text(json.dumps(rep, indent=1))
print("compare " + json.dumps(rep))
PY
        ;;
    sample)
        python3 - "$ROOT" "$N_SAMPLE" <<'PY' | tee -a "$ROOT/stages.log"
import json, random, sys
from pathlib import Path
root, n = Path(sys.argv[1]), int(sys.argv[2])
groups = json.loads((root / "ids-paired.txt.json").read_text())
recs = [json.loads(line) for line in open(root / "v3/episodes.jsonl")]
# First the episodes where v3 acted on the planner's answer, then ones v6 had a move refused in, then controls.
used = sorted(r["id"] for r in recs if {"ik_nearest", "unreachable"} & set(r.get("events") or []))
rng = random.Random(0)
pick = rng.sample(used, min(len(used), n - n // 5))
rest = sorted(set(groups["unreachable"]) - set(pick))
pick += rng.sample(rest, min(len(rest), n - n // 5 - len(pick)))
pick += rng.sample(sorted(groups["control"]), min(len(groups["control"]), n - len(pick)))
(root / "ids-sample.txt").write_text("\n".join(pick) + "\n")
print(f"sample planner-used={len(used)} picked={len(pick)}")
PY
        out="$ROOT/sample"
        $SIM $T generate --out "$out" --respec "$RECS" --respec-ids "$ROOT/ids-sample.txt" \
            --interface minimal_v3_unaided --max-turns "$MAX_TURNS" --workers "$W" > "$out.generate.log" 2>&1
        $SIM $T report --out "$out" > "$out/report.md"
        rm -rf "$out/sft"
        $HALO $T rows --out "$out" --grpo-config "$CONTRACT" --history-redaction 0 --workers "$W" \
            --full-episode-rows --require-seen-images --failure-share 1.0 > "$out/rows-c3.log" 2>&1
        rm -rf "$out/sft-c3" && mv "$out/sft" "$out/sft-c3"
        log "sample $(tail -1 "$out/rows-c3.log" | cut -c1-300)" ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
    esac
    if [ -n "${BUCKET:-}" ]; then  # a spot VM can go at any time: keep each finished stage
        gsutil -m -q rsync -r -x '.*/episodes/.*' "$ROOT" "$BUCKET" 2>/dev/null && log "$stage uploaded to $BUCKET"
    fi
done
log "done"
