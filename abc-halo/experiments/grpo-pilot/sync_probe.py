#!/usr/bin/env python
"""How much of a LoRA policy change the served (bf16-folded) weights realise, in log-probs on the same tokens.

Three steps, each writing per-token log-probs under --out (one array per policy):

    # 1. token set: the last assistant turn of N eval trajectories (text parts only, images replaced by a marker)
    python sync_probe.py tokens --trajectories <eval run>/trajectories.jsonl --tokenizer Qwen/Qwen3.5-9B --out P
    # 2. trainer side, one GPU: base, base + adapter (what the trainer scores), and base with the adapter folded into
    #    the bf16 weights by Halo's own lora_folded (what each sync sends the engine)
    python sync_probe.py trainer --base Qwen/Qwen3.5-9B --revision REV --checkpoints <ckpt dirs> --out P
    # 3. engine side: the served model's prompt log-probs (vLLM /v1/completions, prompt_logprobs) under a label
    python sync_probe.py engine --url http://localhost:8000/v1 --model <served name> --label base --out P
    python sync_probe.py report --out P [--json summary.json]

For each checkpoint c, intended change d_i = lp(adapter c) - lp(base) per token; realised change d_r = lp(fold c) -
lp(base) (and engine_c - engine_base where served). Reported: the realised share sum(d_r d_i) / sum(d_i^2) (the
regression slope of realised on intended), their correlation, rms(d_r)/rms(d_i), and the engine-vs-trainer gap
(engine_c - fold c), whose floor is engine numerics. Text-only contexts measure weight precision, not perception.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np


def _text(content: object) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for p in content or []:
        if isinstance(p, dict) and p.get("type") == "text":
            parts.append(p.get("text", ""))
        elif isinstance(p, dict):
            parts.append("[image]")
    return "\n".join(parts)


def cmd_tokens(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)
    template = Path(args.chat_template).read_text() if args.chat_template else None
    seqs = []
    for line in Path(args.trajectories).read_text().splitlines():
        t = json.loads(line)
        msgs = [{"role": m["role"], "content": _text(m["content"])} for m in t["messages"]]
        last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
        prefix = tok.apply_chat_template(msgs[:last], tokenize=False, add_generation_prompt=True, chat_template=template)
        full = prefix + msgs[last]["content"] + "<|im_end|>"
        a = tok(prefix, add_special_tokens=False)["input_ids"]
        ids = tok(full, add_special_tokens=False)["input_ids"]
        if ids[: len(a)] != a or len(ids) > args.max_tokens or len(ids) - len(a) < 8:
            continue
        seqs.append({"ids": ids, "start": len(a), "task": t["task"], "sample": t["sample"]})
        if len(seqs) >= args.n:
            break
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokens.json").write_text(json.dumps(seqs))
    print(f"tokens sequences={len(seqs)} scored={sum(len(s['ids']) - s['start'] for s in seqs)}")


def _load_seqs(out: Path) -> list[dict]:
    return json.loads((out / "tokens.json").read_text())


def cmd_trainer(args: argparse.Namespace) -> None:
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from peft.tuners.lora import LoraLayer  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText  # noqa: PLC0415

    from halo.models.peft_adapters import lora_folded  # noqa: PLC0415

    out = Path(args.out)
    seqs = _load_seqs(out)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base, revision=args.revision, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(args.device).eval()
    torch.set_num_threads(args.threads)

    @torch.no_grad()
    def logprobs(m) -> np.ndarray:
        res = []
        for s in seqs:
            ids = torch.tensor([s["ids"]], device=args.device)
            keep = len(s["ids"]) - s["start"] + 1
            logits = m(input_ids=ids, logits_to_keep=keep).logits[0, :-1].float()
            tgt = ids[0, s["start"]:]
            res.append(torch.log_softmax(logits, -1).gather(1, tgt[:, None])[:, 0].cpu().numpy())
        return np.concatenate(res)

    if not (out / "trainer_base.npy").exists():
        np.save(out / "trainer_base.npy", logprobs(model))
    peft_model = None
    for ckpt in args.checkpoints:
        name = Path(ckpt).name.replace("checkpoint-", "step")
        label = f"{args.prefix}{name}"
        if (out / f"fold_{label}.npy").exists():
            continue
        if peft_model is None:
            peft_model = PeftModel.from_pretrained(model, ckpt, adapter_name=label).eval()
        else:
            peft_model.load_adapter(ckpt, adapter_name=label)
            peft_model.set_adapter(label)
        np.save(out / f"adapter_{label}.npy", logprobs(peft_model))
        layers = [m for m in peft_model.modules() if isinstance(m, LoraLayer)]
        folded = [(lay.get_base_layer().weight, lora_folded(lay.get_base_layer().weight, [lay])) for lay in layers]
        with peft_model.disable_adapter():
            saved = [(w, w.data) for w, _ in folded]
            for w, f in folded:
                w.data = f
            np.save(out / f"fold_{label}.npy", logprobs(peft_model))
            for w, d in saved:
                w.data = d
        peft_model.delete_adapter(label)
        print(f"trainer {label} done", flush=True)


def cmd_engine(args: argparse.Namespace) -> None:
    out = Path(args.out)
    res = []
    for s in _load_seqs(out):
        body = json.dumps({"model": args.model, "prompt": s["ids"], "max_tokens": 1, "prompt_logprobs": 0,
                           "temperature": 1.0}).encode()
        req = urllib.request.Request(args.url.rstrip("/") + "/completions", body, {"Content-Type": "application/json"})
        plp = json.loads(urllib.request.urlopen(req, timeout=600).read())["choices"][0]["prompt_logprobs"]
        res.append(np.array([plp[i][str(s["ids"][i])]["logprob"] for i in range(s["start"], len(s["ids"]))]))
    np.save(out / f"engine_{args.label}.npy", np.concatenate(res))
    print(f"engine {args.label} done")


def _share(d_r: np.ndarray, d_i: np.ndarray) -> dict:
    return {
        "realised_share": float((d_r * d_i).sum() / (d_i * d_i).sum()),
        "corr": float(np.corrcoef(d_r, d_i)[0, 1]),
        "rms_ratio": float(np.sqrt((d_r**2).mean() / (d_i**2).mean())),
    }


def cmd_report(args: argparse.Namespace) -> None:
    out = Path(args.out)
    base = np.load(out / "trainer_base.npy")
    eng_base = np.load(out / "engine_base.npy") if (out / "engine_base.npy").exists() else None
    labels = sorted({p.stem.split("_", 1)[1] for p in out.glob("adapter_*.npy")},
                    key=lambda x: (x.rstrip("0123456789"), int("".join(c for c in x if c.isdigit()) or 0)))
    rows = []
    for lab in labels:
        d_i = np.load(out / f"adapter_{lab}.npy") - base
        row = {"label": lab, "tokens": int(d_i.size), "intended_rms": float(np.sqrt((d_i**2).mean())),
               "intended_mean": float(d_i.mean()), "fold": _share(np.load(out / f"fold_{lab}.npy") - base, d_i)}
        for kind in ("", "-lora"):
            p = out / f"engine_{lab}{kind}.npy"
            if p.exists() and eng_base is not None:
                eng = np.load(p)
                row["engine" + kind] = _share(eng - eng_base, d_i)
                ref = np.load(out / f"fold_{lab}.npy") if not kind else np.load(out / f"adapter_{lab}.npy")
                row["engine" + kind]["gap_rms"] = float(np.sqrt(((eng - ref) ** 2).mean()))
        rows.append(row)
    if eng_base is not None:
        print(f"engine base vs trainer base: rms gap {np.sqrt(((eng_base - base) ** 2).mean()):.4f} nats")
    print("| checkpoint | intended rms (nats) | intended mean | fold share | fold corr | fold rms ratio | engine share | engine-lora share |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        e = r.get("engine", {}).get("realised_share")
        el = r.get("engine-lora", {}).get("realised_share")
        print(f"| {r['label']} | {r['intended_rms']:.4f} | {r['intended_mean']:+.4f} | {r['fold']['realised_share']:.3f} | "
              f"{r['fold']['corr']:.3f} | {r['fold']['rms_ratio']:.3f} | {'-' if e is None else f'{e:.3f}'} | "
              f"{'-' if el is None else f'{el:.3f}'} |")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tokens")
    t.add_argument("--trajectories", required=True)
    t.add_argument("--tokenizer", default="Qwen/Qwen3.5-9B")
    t.add_argument("--revision", default=None)
    t.add_argument("--chat-template", default="jinja-templates/qwen3/qwen3.5-native.jinja")
    t.add_argument("--n", type=int, default=48)
    t.add_argument("--max-tokens", type=int, default=12000)
    tr = sub.add_parser("trainer")
    tr.add_argument("--base", required=True)
    tr.add_argument("--revision", default=None)
    tr.add_argument("--checkpoints", nargs="+", required=True)
    tr.add_argument("--prefix", default="")
    tr.add_argument("--device", default="cuda")
    tr.add_argument("--threads", type=int, default=16)
    e = sub.add_parser("engine")
    e.add_argument("--url", default="http://localhost:8000/v1")
    e.add_argument("--model", required=True)
    e.add_argument("--label", required=True)
    r = sub.add_parser("report")
    r.add_argument("--json")
    for s in (t, tr, e, r):
        s.add_argument("--out", required=True)
    args = p.parse_args()
    {"tokens": cmd_tokens, "trainer": cmd_trainer, "engine": cmd_engine, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
