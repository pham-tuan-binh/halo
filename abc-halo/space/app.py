"""ABC code-as-policy demo: browse the teacher sets turn by turn, and watch a model (or the teacher,
or a saved model episode) act live in ABC-Sim through the Halo ``abc_code`` environment.

Settings come from the environment (``abc_space/config.py``). Run locally with
``python app.py``; on a Space the Dockerfile starts it.
"""

from __future__ import annotations

import logging
import random
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import gradio as gr
from abc_space import dataset as ds
from abc_space.config import SpaceConfig, fetch_file
from abc_space.render import CSS, LiveTranscript, episode_html, esc, final_markdown

logger = logging.getLogger("abc_space")
CONFIG = SpaceConfig.from_env()
MAX_LISTED = 1000
_sets: dict[str, ds.DatasetIndex] = {}
_sets_lock = threading.Lock()
_saved: list[dict[str, Any]] | None = None
SET_SPECS = ds.parse_sets(CONFIG.datasets)


# --------------------------------------------------------------------------- dataset tab
def get_set(name: str) -> ds.DatasetIndex:
    with _sets_lock:
        if name not in _sets:
            spec = next(s for s in SET_SPECS if s.name == name)
            _sets[name] = ds.open_set(spec)
        return _sets[name]


def on_set(name: str) -> list[Any]:
    """New set: index it (first use only), refresh every filter's choices."""
    if not name:
        return [gr.update(), "No dataset configured (ABC_SPACE_DATASETS)."] + [
            gr.update(visible=False) for _ in ds.FILTER_COLUMNS
        ]
    t0 = time.perf_counter()
    ix = get_set(name)
    cols = ix.filter_columns()
    updates = [
        gr.update(choices=ix.values(c), value=[], visible=c in cols)
        if c in cols
        else gr.update(visible=False, value=[])
        for c in ds.FILTER_COLUMNS
    ]
    note = f"{ix.n_rows:,} rows, {len(ix.episodes):,} episodes (indexed in {time.perf_counter() - t0:.2f} s)"
    return [None, note, *updates]


def on_filter(name: str, *values: list[str]) -> list[Any]:
    if not name:
        return [gr.update(choices=[], value=None), ""]
    ix = get_set(name)
    eps = ix.select(dict(zip(ds.FILTER_COLUMNS, values, strict=True)))
    ids = [e.episode for e in eps]
    shown = ids[:MAX_LISTED]
    note = f"{len(ids):,} episodes match" + (
        f" (first {MAX_LISTED} listed; use Random)" if len(ids) > MAX_LISTED else ""
    )
    return [gr.update(choices=shown, value=shown[0] if shown else None), note]


def on_random(name: str, *values: list[str]) -> Any:
    ix = get_set(name)
    eps = ix.select(dict(zip(ds.FILTER_COLUMNS, values, strict=True)))
    if not eps:
        return gr.update()
    pick = random.choice(eps).episode
    return gr.update(choices=sorted({pick, *[e.episode for e in eps[:MAX_LISTED]]}), value=pick)


def on_episode(name: str, episode: str | None) -> str:
    if not name or not episode:
        return ""
    ix = get_set(name)
    if episode not in ix.episodes:
        return f"<p>No episode {esc(episode)} in {esc(name)}.</p>"
    return episode_html(ix.episode_view(episode), episode)


# --------------------------------------------------------------------------- live tab
def saved_records() -> list[dict[str, Any]]:
    global _saved
    if _saved is None:
        from abc_space.saved import load_records  # noqa: PLC0415

        _saved = load_records(fetch_file(CONFIG.saved)) if CONFIG.saved else []
    return _saved


def _run_dir() -> Path:
    CONFIG.workdir.mkdir(parents=True, exist_ok=True)
    runs = sorted(
        (p for p in CONFIG.workdir.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime
    )
    for old in runs[: max(0, len(runs) - CONFIG.keep_runs + 1)]:
        shutil.rmtree(old, ignore_errors=True)
    path = CONFIG.workdir / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    path.mkdir()
    return path


MODES = {
    "model": "Fine-tuned model (endpoint)",
    "teacher": "Teacher controller (no GPU)",
    "saved": "Saved model episode, re-executed (no GPU)",
}


def run_live(
    mode_label: str,
    task: str,
    seed: float,
    perturbation: str,
    contract: str,
    saved_id: str | None,
    with_video: bool = True,
):
    """Stream one episode: (transcript HTML, status, video, replay page, run button)."""
    from abc_space import live  # noqa: PLC0415
    from abc_space.saved import contract_file  # noqa: PLC0415

    mode = next(k for k, v in MODES.items() if v == mode_label)
    out_dir = _run_dir()
    video_fps = CONFIG.video_fps if with_video else 0.0
    recorded = None
    if mode == "saved":
        record = next((r for r in saved_records() if r["id"] == saved_id), None)
        if record is None:
            yield "", "Pick a saved episode.", None, None, gr.update(interactive=True)
            return
        recorded = record["recorded"]
        req = live.EpisodeRequest(
            contract=str(contract_file(record, out_dir)),
            task=record["task"],
            seed=record["seed"],
            perturbation=record["perturbation"],
            sdk_profile=record.get("sdk_profile") or live.DEPLOY_PROFILE,
            max_wall_s=CONFIG.max_episode_s,
            video_fps=video_fps,
        )
        controller = live.RecordedController("recorded", replies=record["replies"])
        title = f"Saved: {record['label']} · {record['task']} seed {record['seed']} ({record['perturbation']})"
    else:
        contract_path = CONFIG.contracts[contract]
        req = live.EpisodeRequest(
            contract=contract_path,
            task=task,
            seed=int(seed),
            perturbation=perturbation,
            max_wall_s=CONFIG.max_episode_s,
            video_fps=video_fps,
            request_timeout_s=CONFIG.request_timeout_s,
        )
        if mode == "model":
            if not CONFIG.model_enabled:
                yield (
                    "",
                    "No model endpoint is configured on this Space (ABC_SPACE_BASE_URL, ABC_SPACE_MODEL).",
                    None,
                    None,
                    gr.update(interactive=True),
                )
                return
            controller = live.ModelController(
                "model", base_url=CONFIG.base_url, model=CONFIG.model, api_key=CONFIG.api_key
            )
        else:
            _, env_config = live.load_contract(contract_path)
            controller = live.TeacherController(
                "teacher",
                show_turn_budget=bool(env_config.get("show_turn_budget", True)),
                seed=int(seed),
            )
        title = f"{MODES[mode]} · {task} seed {int(seed)} ({perturbation}) · contract {contract}"
    page = LiveTranscript(title)
    yield (
        page.html(),
        "Queued and starting the simulator…",
        None,
        None,
        gr.update(interactive=False),
    )
    final: dict[str, Any] | None = None
    for event in live.stream_episode(req, controller, out_dir):
        page.add(event)
        if event["kind"] in ("final", "error"):
            final = event
            break
        yield page.html(), f"**{esc(page.status)}**", None, None, gr.update(interactive=False)
    status = final_markdown(final, recorded) if final else "Episode ended without a result."
    video = final.get("video") if final else None
    replay = final.get("replay_html") if final else None
    yield page.html(), status, video, replay, gr.update(interactive=True)


def on_mode(mode_label: str) -> list[Any]:
    saved = mode_label == MODES["saved"]
    note = ""
    if mode_label == MODES["model"]:
        note = (
            f"Model `{CONFIG.model}` at the configured endpoint."
            if CONFIG.model_enabled
            else "No model endpoint configured on this Space: use the teacher or a saved episode."
        )
    return [gr.update(visible=not saved)] * 4 + [gr.update(visible=saved), note]


# --------------------------------------------------------------------------- page
ABOUT = """
**What this is.** A code-as-policy robot agent: each turn the model writes one Python cell that
drives two robot arms in ABC-Sim (MuJoCo), sees the cell's output and the overhead camera, and
writes the next cell. Episodes run in the Halo `abc_code` environment exactly as in evaluation
(prompts, image history and sampling from the chosen training contract, the unaided deployment
profile `minimal_v2_unaided`). Model-written code runs only inside the episode's sandboxed
interpreter process.

**Teacher dataset.** The supervised warm-start data: a privileged scripted teacher's episodes,
rendered as the exact requests the model sees. Chips mark which images were in the request at
each turn (struck = dropped by the image-history limit).

**Live.** One episode at a time for the whole Space (others wait in the queue), with a wall-clock
cap per episode. "Teacher" and "saved model episode" need no GPU: a saved episode re-executes the
model's recorded replies in the simulator, which reproduces the recorded score.
"""


def build_app() -> gr.Blocks:
    set_names = [s.name for s in SET_SPECS]
    with gr.Blocks(title="ABC code-as-policy", delete_cache=(1800, 3600)) as app:
        gr.Markdown("# ABC code-as-policy: teacher data and live episodes")
        with gr.Tab("Teacher dataset"):
            with gr.Row():
                set_dd = gr.Dropdown(
                    set_names, value=set_names[0] if set_names else None, label="Dataset", scale=2
                )
                set_note = gr.Markdown()
            with gr.Accordion("Filters", open=False):
                filters = [
                    gr.Dropdown([], multiselect=True, label=c, visible=False, min_width=180)
                    for c in ds.FILTER_COLUMNS
                ]
            with gr.Row():
                episode_dd = gr.Dropdown([], label="Episode", scale=4, allow_custom_value=True)
                random_btn = gr.Button("Random", scale=1, min_width=90)
            match_note = gr.Markdown()
            episode_view = gr.HTML()
        with gr.Tab("Live episode"):
            from abc_space import live  # noqa: PLC0415  (light: halo loads at the first episode)

            with gr.Row():
                mode = gr.Radio(
                    list(MODES.values()),
                    value=MODES["model"] if CONFIG.model_enabled else MODES["teacher"],
                    label="Who acts",
                )
            mode_note = gr.Markdown()
            with gr.Row():
                task = gr.Dropdown(
                    _tasks(), value="spell.reach_above", label="Task / rung", min_width=200
                )
                seed = gr.Number(value=10_001, precision=0, label="Seed", min_width=120)
                pert = gr.Dropdown(
                    list(live.PERTURBATIONS), value="mild", label="Perturbation", min_width=140
                )
                contract = gr.Dropdown(
                    list(CONFIG.contracts),
                    value=next(iter(CONFIG.contracts), None),
                    label="Rollout contract",
                    min_width=160,
                )
            saved_dd = gr.Dropdown(
                [
                    (
                        f"{r['label']} · {r['task']} s{r['seed']} · recorded {r['recorded']['objective']:.2f}",
                        r["id"],
                    )
                    for r in saved_records()
                ],
                label="Saved model episode",
                visible=False,
            )
            with_video = gr.Checkbox(
                True,
                label="Record the third-person video (on a CPU Space this adds seconds per turn)",
            )
            run_btn = gr.Button("Run episode", variant="primary")
            status = gr.Markdown()
            with gr.Row():
                video = gr.Video(label="Third-person video", height=300, min_width=260)
                replay = gr.File(label="Replay page (self-contained HTML)", min_width=200)
            transcript = gr.HTML()
        with gr.Tab("About"):
            gr.Markdown(ABOUT)

        set_dd.change(on_set, set_dd, [episode_dd, set_note, *filters]).then(
            on_filter, [set_dd, *filters], [episode_dd, match_note]
        )
        for f in filters:
            f.change(on_filter, [set_dd, *filters], [episode_dd, match_note])
        random_btn.click(on_random, [set_dd, *filters], episode_dd)
        episode_dd.change(on_episode, [set_dd, episode_dd], episode_view)
        app.load(on_set, set_dd, [episode_dd, set_note, *filters]).then(
            on_filter, [set_dd, *filters], [episode_dd, match_note]
        ).then(on_mode, mode, [task, seed, pert, contract, saved_dd, mode_note])
        mode.change(on_mode, mode, [task, seed, pert, contract, saved_dd, mode_note])
        run_btn.click(
            run_live,
            [mode, task, seed, pert, contract, saved_dd, with_video],
            [transcript, status, video, replay, run_btn],
            concurrency_limit=1,
            concurrency_id="simulator",
        )
    return app


def _tasks() -> list[str]:
    from abc_space.live import demo_tasks  # noqa: PLC0415

    return demo_tasks()


def main() -> None:
    import os  # noqa: PLC0415

    logging.basicConfig(level=logging.INFO)
    app = build_app()
    app.queue(max_size=int(os.environ.get("ABC_SPACE_QUEUE", 16)), default_concurrency_limit=4)
    CONFIG.workdir.mkdir(parents=True, exist_ok=True)
    app.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("PORT", 7860)),
        allowed_paths=[str(CONFIG.workdir)],
        css=CSS,
        footer_links=["gradio"],
    )


if __name__ == "__main__":
    main()
