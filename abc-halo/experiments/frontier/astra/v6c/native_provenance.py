"""Verify new wrist rows against archived simulator input, raw replies, and observations."""

import hashlib
import io
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import PurePosixPath
from urllib.parse import quote
from urllib.request import Request, urlopen

from abc_halo import prompts
from abc_harness.contract import RobotState
from abc_rl.policies.text import format_robot_state
from native_displacement import fetch
from PIL import Image

MAX_IMAGES = 3  # signal-v3.yaml max_images_per_observation


def rgb_digest(url, token):
    request = Request(url, headers={"Authorization": "Bearer " + token})
    with urlopen(request, timeout=45) as response, Image.open(io.BytesIO(response.read())) as image:
        rgb = image.convert("RGB")
        return rgb.size, hashlib.sha256(rgb.tobytes()).digest()


def compare(row, token, pieces, require_settled_stop=False):
    stage = row["mix_tag"].removesuffix("-scratch")
    episode = row["source_episode"]
    store = f"https://storage.googleapis.com/abc-teacher-v6-0/teacher-{stage}/scratch/"
    archive = store + "traces/" + quote(episode, safe="") + "/"
    native, digest = fetch(archive + "episode.json", token)
    messages = json.loads(row["messages"])
    assert (native["run_id"], native["seed"], native["task"]) == (episode, row["seed"], row["task"])
    turns = native["turns"]
    assert len(messages) == 2 * len(turns) + 1
    expected_system = prompts.system_prompt(
        native["sdk_description"],
        profile=native["env_config"]["sdk_profile"],
        observation="image",
        max_images=MAX_IMAGES,
        show_turn_budget=False,
    )
    assert messages[0] == {"role": "system", "content": expected_system}
    counts = Counter(complete_native_episodes=1, native_system_prompts=1)
    if require_settled_stop:
        stop = turns[-1]["cell"]
        if not (
            native["final"]["settled_success"] is True
            and native["terminal_reason"] == "agent_done"
            and stop["done_requested"]
            and stop["done_message"]
            and not stop["done_message"].startswith("Not completed")
        ):
            raise ValueError(
                f"Stage 2b native run lacks a settled pass and executed success stop: {episode}"
            )
        counts["native_settled_pass_and_executed_success_stop"] += 1
    obs = native["reset"]["observation"]
    dt = native["scene_config"]["physics_dt_s"]
    prefix = PurePosixPath("/MIX/images") / row["mix_tag"] / episode
    for i, turn in enumerate(turns):
        user, assistant = messages[2 * i + 1 : 2 * i + 3]
        assert turn["turn"] == i + 1 and user["role"] == "user" and assistant["role"] == "assistant"
        assert turn["policy_output"]["raw_text"] == assistant["content"], f"raw reply {i + 1}"
        cell = pieces(assistant["content"])[1]
        source_cell = turn["input_cell"].encode()
        assert cell.strip() == source_cell.strip(), f"native input_cell {i + 1}"
        counts["matched_native_input_cells_exporter_strip"] += 1
        counts["byte_identical_native_input_cells"] += int(cell == source_cell)
        counts["byte_identical_native_raw_assistant"] += 1
        state = format_robot_state(RobotState.from_dict(obs["robot_state"]))
        budget = prompts.budget_text(None, obs["physics_steps_remaining"], dt)
        expected = (
            prompts.first_turn_text(obs["instruction"], state, budget)
            if i == 0
            else prompts.observation_text(
                i, obs["feedback"], state, budget, last=False, show_turn_budget=False
            )
        )
        parts = user["content"]
        assert parts[0] == {"type": "text", "text": expected}, f"native user text {i + 1}"
        counts["exact_native_reset_text" if i == 0 else "exact_native_action_feedback_text"] += 1
        images = obs["images"][:MAX_IMAGES]
        assert len(parts) == 1 + 2 * len(images)
        for j, image in enumerate(images):
            label = ", " + image["label"] if image.get("label") else ""
            assert parts[2 * j + 1] == {
                "type": "text",
                "text": f"[image: camera {image['camera']}{label}]",
            }
            ref = parts[2 * j + 2]
            assert ref["type"] == "image"
            delivered = str(PurePosixPath(ref["image"]).relative_to(prefix))
            counts["native_image_camera_labels"] += 1
            if delivered == image["path"]:
                counts["same_native_image_path"] += 1
            else:
                # The source exporter looks up image filenames by decoded RGB content and
                # may choose another capture of identical pixels within the same episode.
                original = rgb_digest(archive + quote(image["path"]), token)
                exported = rgb_digest(
                    store + "sft-c3/images/" + quote(episode + "/" + delivered), token
                )
                if original != exported:
                    raise ValueError(
                        f"Native image pixels differ at cell {i + 1}: {image['path']} / {delivered}"
                    )
                counts["identical_decoded_image_aliases"] += 1
        obs = turn["observation_after"]
    return digest, counts


def audit_native(out, new_rows, workers, pieces):
    token = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
    hashes = {}
    totals = {"train": Counter(), "validation": Counter()}
    with ThreadPoolExecutor(workers) as pool:
        jobs = {
            pool.submit(compare, row, token, pieces, out.name == "stage2b"): (split, row["id"])
            for split, row in new_rows
        }
        for i, job in enumerate(as_completed(jobs), 1):
            split, row_id = jobs[job]
            try:
                digest, counts = job.result()
            except Exception as exc:
                raise ValueError(f"Native trace verification failed for {row_id}: {exc}") from exc
            hashes[row_id] = digest
            totals[split].update(counts)
            if i % 100 == 0:
                print(f"Verified {i}/{len(jobs)} native wrist episodes", flush=True)
    ledger = out / "native-episode-sha256.json"
    ledger.write_text(json.dumps(hashes, sort_keys=True, indent=2) + "\n")
    return {
        "by_split": totals,
        "native_episode_hashes_sha256": hashlib.sha256(ledger.read_bytes()).hexdigest(),
    }
