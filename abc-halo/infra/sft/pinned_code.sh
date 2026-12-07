# Sourced by the teacher stage scripts: run a stage on the code of the commit that published it.
#
#   source abc-halo/infra/sft/pinned_code.sh
#   pin_code <commit>        # sets PIN_ROOT (cd there before running the stage) and the Python to use
#
# When this checkout's generation code (packages, make_teacher_dataset.py, teacher_v6.sh, count_tokens.py, the
# template, pipeline/) equals <commit>'s, the stage runs in place. Otherwise a detached git worktree of <commit> is
# added under $PIN_DIR (default ~/abc-pins; nothing in this checkout moves) and its packages go first on PYTHONPATH,
# ahead of the venvs' editable installs (plain .pth paths), so every import is <commit>'s.
PIN_PATHS="abc-halo/packages abc-halo/scripts/make_teacher_dataset.py abc-halo/infra/sft/teacher_v6.sh
abc-halo/infra/sft/count_tokens.py abc-halo/templates/gemma4-image-nothink.jinja abc-halo/pipeline/stages.py"

pin_code() {
    local commit="$1" here
    here=$(pwd)
    export ABC_PY="${ABC_PY:-$here/abc-halo/.venv/bin/python}" HALO_PY="${HALO_PY:-$here/abc-halo/.venv-halo/bin/python}"
    # shellcheck disable=SC2086
    if git diff --quiet "$commit" -- $PIN_PATHS; then
        PIN_ROOT="$here"
        echo "pin $commit: this checkout's generation code is $commit's; running in place"
        return
    fi
    PIN_ROOT="${PIN_DIR:-$HOME/abc-pins}/$commit"
    [ -d "$PIN_ROOT" ] || git worktree add --detach "$PIN_ROOT" "$commit" >/dev/null
    local src="$PIN_ROOT/abc-halo/packages"
    export PYTHONPATH="$src/abc-rl/src:$src/abc-harness/src:$src/abc-halo-env/src${PYTHONPATH:+:$PYTHONPATH}"
    local got
    got=$(cd "$PIN_ROOT" && "$ABC_PY" -c "import abc_rl, os; print(os.path.realpath(abc_rl.__file__))")
    case "$got" in
        "$(realpath "$PIN_ROOT")"/*) echo "pin $commit: worktree $PIN_ROOT (abc_rl from $got)" ;;
        *) echo "pin $commit: abc_rl resolves to $got, not the worktree" >&2; return 1 ;;
    esac
}
