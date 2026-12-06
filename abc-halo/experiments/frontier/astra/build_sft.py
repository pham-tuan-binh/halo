"""Export one multi-turn Halo SFT row per successful, verified bridge demonstration."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

from PIL import Image


def build(runs, output, image_root):
    rows = []
    for summary in sorted(runs.glob("*/summary.json")):
        score = json.loads(summary.read_text())
        if not score["settled_success"] or score["terminal_reason"] != "agent_done":
            continue
        episode = summary.parent
        trace = json.loads((episode / "record/episode.json").read_text())
        assert trace["env_config"]["sdk_profile"] == "minimal_v2_unaided"
        assert 0 <= score["seed"] < 10000
        requests = sorted((episode / "bridge").glob("req_*"))
        assert len(requests) == len(trace["turns"]) == score["turns"]
        # The final request carries every previous image and every prior reply once.
        final = requests[-1]
        messages = json.loads((final / "request.json").read_text())["messages"]
        messages.append({"role": "assistant", "content": (final / "response.md").read_text()})
        replies = [m["content"] for m in messages if m["role"] == "assistant"]
        assert replies == [t["policy_output"]["raw_text"] for t in trace["turns"]]
        count = 0
        for message in messages:
            if message["role"] != "user":
                continue
            for i, part in enumerate(message["content"]):
                if part["type"] != "image_url":
                    continue
                name = part["image_url"]["url"]
                assert Path(name).name == name
                rel = Path("images") / episode.name / name
                dst = output / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                copyfile(final / name, dst)
                with Image.open(dst) as img:
                    img.verify()
                message["content"][i] = {"type": "image", "image": str(image_root / rel)}
                count += 1
        assert count and len(messages) == 1 + 2 * len(replies)
        rows.append(dict(id=f"astra-{episode.name}", episode=episode.name, task=score["task"],
                         seed=score["seed"], row_kind="episode", origin="frontier-astra",
                         sdk_profile="minimal_v2_unaided", n_assistant=len(replies),
                         n_images=count, messages=json.dumps(messages, ensure_ascii=False)))
    if not rows:
        raise ValueError(f"No successful episodes in {runs}")
    path = output / "train.jsonl"
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tmp.replace(path)
    print(f"{len(rows)} episodes, {sum(r['n_assistant'] for r in rows)} assistant cells, "
          f"{sum(r['n_images'] for r in rows)} images")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs/frontier-astra"))
    p.add_argument("--output", type=Path, default=Path("runs/frontier-astra/sft"))
    p.add_argument("--image-root", type=Path, help="Dataset directory on training host")
    args = p.parse_args()
    build(args.runs, args.output, args.image_root or args.output.resolve())
