#!/usr/bin/env python
"""A minimal OpenAI-compatible chat server over transformers generation, for a model no engine serves
(Inkling-2-Mini: the Inkling 2 vLLM build registers Inkling2ForConditionalGeneration but not the looped
Inkling2LoopForConditionalGeneration). Requests that arrive together are generated as one left-padded batch.

    python abc-halo/baseline-sample/bigbase/hf_shim.py --model thinkingmachines/Inkling-2-Mini --revision <sha> \
        --port 8000 --batch 8

Serves /health, /v1/models, /v1/chat/completions (content parts: text and data-URI image_url; temperature, top_p,
max_tokens, chat_template_kwargs; returns content, finish_reason, usage and the sampled token_ids) and /detokenize.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

logger = logging.getLogger("hf_shim")


def _image(url: str) -> Image.Image:
    if not url.startswith("data:"):
        raise ValueError("only data: image URLs are served")
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")


def _hf_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if p.get("type") == "image_url":
                    parts.append({"type": "image", "image": _image(p["image_url"]["url"])})
                elif p.get("type") == "text":
                    parts.append({"type": "text", "text": p["text"]})
            content = parts
        out.append({"role": m["role"], "content": content})
    return out


class Engine:
    def __init__(self, model: str, revision: str, batch: int, wait_s: float) -> None:
        self.name, self.batch, self.wait_s = model, batch, wait_s
        self.processor = AutoProcessor.from_pretrained(model, revision=revision)
        self.processor.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(
            model, revision=revision, dtype=torch.bfloat16, device_map="cuda"
        ).eval()
        self.template = self.processor.chat_template or ""
        vocab = self.processor.tokenizer.get_vocab()
        self.text_marker = vocab.get("<|content_text|>")  # Inkling 2: reasoning, then this marker, then the answer
        self.eos = self.model.generation_config.eos_token_id
        self.eos = set(self.eos if isinstance(self.eos, list) else [self.eos])
        self.jobs: queue.Queue = queue.Queue()
        self.stats = {"batches": 0, "requests": 0, "generated": 0, "gen_s": 0.0}
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, body: dict[str, Any]) -> dict[str, Any]:
        job = {"body": body, "done": threading.Event()}
        self.jobs.put(job)
        job["done"].wait()
        if "error" in job:
            raise job["error"]
        return job["result"]

    def _loop(self) -> None:
        while True:
            jobs = [self.jobs.get()]
            deadline = time.time() + self.wait_s
            while len(jobs) < self.batch and time.time() < deadline:
                try:
                    jobs.append(self.jobs.get(timeout=max(0.0, deadline - time.time())))
                except queue.Empty:
                    break
            try:
                self._run(jobs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                logger.warning("OOM on a batch of %d: generating one at a time", len(jobs))
                for j in jobs:
                    try:
                        self._run([j])
                    except Exception as e:  # noqa: BLE001
                        j["error"] = e
                        j["done"].set()
            except Exception as e:  # noqa: BLE001
                logger.exception("batch failed")
                for j in jobs:
                    j["error"] = e
                    j["done"].set()

    @torch.inference_mode()
    def _run(self, jobs: list[dict[str, Any]]) -> None:
        bodies = [j["body"] for j in jobs]
        kwargs = dict(bodies[0].get("chat_template_kwargs") or {})
        # Inkling 2's template has no enable_thinking: its switch is reasoning_effort ("none" = 0.0, default 0.9)
        if kwargs.pop("enable_thinking", True) is False and "reasoning_effort" in self.template:
            kwargs["reasoning_effort"] = "none"
        inputs = self.processor.apply_chat_template(
            [_hf_messages(b["messages"]) for b in bodies], add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt", padding=True, **kwargs,
        ).to(self.model.device)
        width = inputs["input_ids"].shape[1]
        max_new = max(int(b.get("max_tokens") or 1024) for b in bodies)
        temperature = float(bodies[0].get("temperature", 1.0))
        start = time.perf_counter()
        out = self.model.generate(
            **inputs, max_new_tokens=max_new, do_sample=temperature > 0, temperature=temperature or None,
            top_p=float(bodies[0].get("top_p") or 1.0), pad_token_id=self.processor.tokenizer.pad_token_id,
        )
        self.stats["gen_s"] += time.perf_counter() - start
        self.stats["batches"] += 1
        for i, j in enumerate(jobs):
            ids = out[i, width:].tolist()
            cap = int(bodies[i].get("max_tokens") or 1024)
            stop = next((k for k, t in enumerate(ids) if t in self.eos), None)
            finish = "stop" if stop is not None and stop < cap else "length"
            ids = ids[: min(cap, stop if stop is not None else len(ids))]
            prompt_tokens = int(inputs["attention_mask"][i].sum())
            self.stats["requests"] += 1
            self.stats["generated"] += len(ids)
            j["result"] = {
                "id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
                "model": self.name,
                "choices": [{"index": 0, "finish_reason": finish, "token_ids": ids,
                             "message": {"role": "assistant", **self._split(ids)}}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(ids),
                          "total_tokens": prompt_tokens + len(ids)},
            }
            j["done"].set()


    def _split(self, ids: list[int]) -> dict[str, str]:
        """Content after the last answer marker; anything before it is reasoning, as a reasoning parser returns it."""
        decode = self.processor.tokenizer.decode
        if self.text_marker is not None and self.text_marker in ids:
            cut = len(ids) - ids[::-1].index(self.text_marker)
            return {"content": decode(ids[cut:], skip_special_tokens=True),
                    "reasoning_content": decode(ids[: cut - 1], skip_special_tokens=True)}
        return {"content": decode(ids, skip_special_tokens=True)}


def _handler(engine: Engine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            pass

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send(200, {"ok": True})
            elif self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": engine.name, "object": "model"}]})
            elif self.path == "/stats":
                self._send(200, engine.stats)
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                if self.path == "/v1/chat/completions":
                    self._send(200, engine.submit(body))
                elif self.path == "/detokenize":
                    self._send(200, {"prompt": engine.processor.tokenizer.decode(body["tokens"])})
                else:
                    self._send(404, {"error": "not found"})
            except Exception as e:  # noqa: BLE001
                self._send(500, {"error": {"message": f"{type(e).__name__}: {e}"[:2000]}})

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--wait-s", type=float, default=0.5)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    engine = Engine(args.model, args.revision, args.batch, args.wait_s)
    logger.info("serving %s on port %d, batch %d", args.model, args.port, args.batch)
    ThreadingHTTPServer(("0.0.0.0", args.port), _handler(engine)).serve_forever()


if __name__ == "__main__":
    main()
