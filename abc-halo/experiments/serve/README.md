# Serving our model, and what to send it

Our model is Gemma-4-26B-A4B with a LoRA adapter trained to control a two-arm robot by writing Python. You talk to it
through an OpenAI-compatible chat API: each turn you send what the robot did and saw, it answers with a short plan and
one Python cell, you run the cell on your robot, and send back what happened. This page says how to start the server
and exactly what a request must contain. Everything below is how our evaluations run it.

## 1. Start the server

One command, one H100 on a spot VM (from the checkout root, with SkyPilot set up for our GCP project):

```bash
export VLLM_API_KEY=<a long random string>      # the key clients must send; keep it out of files
sky launch -c abc-serve abc-halo/experiments/serve/serve.sky.yaml -y -d -i 10 --down --secret VLLM_API_KEY
sky logs abc-serve     # when ready it prints:  base URL: http://<ip>:8000/v1   model: abc-one
sky down abc-serve     # when you are done
```

- **Which model:** `--env ADAPTER=...`. Default `gs://abc-one-ckpt-0/checkpoint-3980` (our current best SFT model).
  - An RL checkpoint (the final model is `long12/checkpoint-70`): `--env ADAPTER=gs://abc-ggrpo-ckpt-0/long12/checkpoint-<N> --env BASE_SRC=<gs:// folder of the merged SFT model>`. An RL adapter is trained on top of the merged SFT model (base Gemma + `one-3980`), so its base must be copied too.
    - `gs://abc-ggrpo-ckpt-0/merged/one-3980` is **not** usable as `BASE_SRC`: it holds 2 of its 11 shards (an upload that never finished).
    - Build the merged SFT model first, as `abc-halo/experiments/gemma-rl/results/long12-run.md` ("Final model weights from public pieces") describes, or serve the published full model by its Hugging Face repo (next item).
  - A Hugging Face repo: `--env ADAPTER=<org>/<repo>` (optionally `@<revision>`). A repo holding a full model, not an adapter, is served as it is.
- **What it does:**
  - Copies the adapter and merges it into its base with Halo's streaming merge.
  - Starts Halo's vLLM 0.32.0 image with our chat template (`abc-halo/templates/gemma4-image-nothink.jinja`, reasoning off), a 65,536-token context and at most 24 images per request. These are the judged eval's settings.
  - Checks that a request without the key is refused (HTTP 401); if it is not, it stops instead of staying open.
- **Cost guards:**
  - Spot only, regions tried cheapest first, **price ceiling $4.50/h**.
  - Setup is cut off after 40 minutes.
  - The server stops itself after **30 minutes without a request** (`--env IDLE_MINUTES=...`) or after **12 hours** (`MAX_HOURS`). Then `-i 10 --down` deletes the VM 10 minutes later.
  - A forgotten server costs at most about 40 minutes of idle time.
- **Your own GPU box** (80 GB GPU), after merging the adapter (`scripts/after_training/merge_peft_adapters.py --streaming --adapter_dir <adapter> --output_dir <merged> --base_revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52`):

  ```bash
  vllm serve <merged> --served-model-name abc-one --chat-template abc-halo/templates/gemma4-image-nothink.jinja \
      --max-model-len 65536 --limit-mm-per-prompt.image 24 --gpu-memory-utilization 0.90 --moe-backend triton \
      --enable-prefix-caching --dtype auto --api-key "$VLLM_API_KEY"
  ```

  We run this only inside Halo's image (`halo:vllm-0.32.0`, `docker run ... halo:vllm-0.32.0 <merged> <same flags>`); `--moe-backend triton` is required there.

**Measured times and cost** (from our eval VMs):
- Setup of a fresh VM: about 7 min (one-H100 test VM, Dec 8).
- Merge: 7 min 4 s, with the base model already downloaded. The first download of the 52 GB base comes on top; we have not timed it on its own.
- vLLM load until ready: 210-220 s (three runs).
- Spot price for one H100: $1.09-4.47/h by region. Our one-H100 test VM in europe-west2 cost $5.52 for 1 h 43 min ($3.22/h).

## 2. The conversation

**Messages:** one `system` message, then alternating `user` (from you) and `assistant` (the model's replies, sent
back unchanged). Keep the whole conversation: every earlier turn, with its images, goes into every request.

**Request settings** (what we evaluate with): `temperature: 0.7`, `top_p: 0.95`, `max_tokens: 1536`, and in the body
`top_k: -1`, `min_p: 0.0`, `repetition_penalty: 1.0`. Model name: `abc-one` (the server prints it).

### System prompt

The exact text is `system_prompt.txt` (9,549 characters; sha256 57b88d26…). It is identical for every task: send it as is.
- It is what our environment renders for the SDK profile `minimal_v2_unaided`, image observations, at most 3 images per turn, and no turn count shown.
- It comes from `abc_halo.prompts.system_prompt(abc_harness.description.describe_sdk(info, profile="minimal_v2_unaided"), profile="minimal_v2_unaided", observation="image", max_images=3, show_turn_budget=False)`.
- It also describes the robot: the workspace frame, the arm bases, reach and the start pose. Its numbers are those of our simulated robot. **If your robot differs, the model still assumes these.**

### First user turn

A content list: the turn text, then for each image a text part with its label and the image part. A real first turn
from our eval is in `first_turn.json`:

```
# Task
Touch the orange with a finger of either gripper and leave the finger touching it. ... Call done() when you are finished.

Initial observation (no cell has run yet).

# Robot state
- left arm: tool position [0.203, 0.316, 0.348] m, quat (w,x,y,z) [0.651, -0.158, 0.740, -0.059], gripper opening 1.00 (0=closed, 1=open), fingertip width 95.7 mm
- right arm: tool position [0.155, -0.291, 0.358] m, quat (w,x,y,z) [0.633, 0.111, 0.751, 0.152], gripper opening 0.99 (0=closed, 1=open), fingertip width 94.8 mm
- sim time 0.00 s, physics steps used 0

# Budgets
Motion budget remaining: 20000 physics steps (~40.0 s of simulated motion).

Write your first cell.
```
followed by the part `[image: camera top, auto:reset]` and the top-camera image.

- **Robot state:**
  - Positions are metres in the workspace frame (x forward across the table, y to the robot's left, z up from the table surface).
  - `quat` is the tool orientation (w, x, y, z).
  - `gripper opening` runs from 0 (closed) to 1 (open); `fingertip width` is the measured gap in mm.
  - Write numbers with 3 decimals as shown.
- **Budgets:** our simulator counts physics steps at 500 per simulated second; on a real robot, state the remaining motion time the same way.
- **Images:**
  - 640 x 480 (width x height) RGB, sent as `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`.
  - Each image is preceded by a text part `[image: camera <top|left_wrist|right_wrist>, <label>]`.
  - The model was trained on renders from our simulated cameras: an overhead `top` camera behind the arm bases looking forward and down, and one camera on each wrist looking at the fingers.

### The reply

A short plan (the image coordinates it read, what it concludes, what the cell does), then exactly one fenced
`` ```python `` block, nothing after it. Take the first `` ```python `` block as the cell (`client_example.py`,
`extract_cell`). Replies are 580 tokens (median) and at most 1,536 (the cap).

### What the cell may call (your client must provide these)

In 9,456 cells of our eval (`one-3980`, cap 20) the model used six calls:

| call | what it does |
|---|---|
| `robot.state()` | returns `.left` / `.right`, each with `.pose.position` (x, y, z) m, `.pose.quat` (w, x, y, z), `.gripper` (0 closed .. 1 open), `.gripper_width_m` (m), `.joints` (6 angles, rad); plus `.time_s` and `.physics_steps` |
| `robot.move(left=None, right=None, left_gripper=None, right_gripper=None, duration=None)` | moves the tool (the point between the fingertips) of each named arm to an (x, y, z) position in metres or to `Pose((x, y, z), quat)`. `top_down(yaw)` is the straight-down quaternion `(0, -sin(yaw/2), cos(yaw/2), 0)`. An unreachable target raises `UnreachableError` before anything moves |
| `robot.gripper(left=None, right=None)` | sets the opening, 0 closed .. 1 open |
| `robot.look(camera="top")` | returns an image object with `.rgb` (H x W x 3 uint8), `.width`, `.height`, `.camera`, `.time_s`; cameras `top`, `left_wrist`, `right_wrist` |
| `show(image, label="")` | attaches an image to this turn's result (at most 2 per cell) |
| `done(message="")` | ends the episode after this cell |

- **Also described but never used in our eval:** `robot.move_waypoints`, `robot.reachable`, `robot.wait`, `robot.home`.
- **The cell is plain Python:** `np` and `math` are preloaded; variables persist between cells.
- **Limits stated in the system prompt:** 12,000 characters per cell, 4,000 characters of printed output, 20 s of compute.

### Every later user turn

What the cell did, the robot state and budgets in the same format, then the images. A real one:

```
# Result of cell 1
Cell 1 status: ok
stdout:
poses: [(0.203, 0.3162, 0.3483), (0.2134, 0.2615, 0.1198), ...]
motions (4):
  1. ok | 0.31s | 153 steps | waypoints 1 | tracking err left 0.1mm/0.0deg, right 0.1mm/0.0deg | grippers L 1.00 R 0.99
  ...
physics steps this cell: 1853
budget: physics steps 1853/20000 used (18147 left)
shown images: top (A), top (B)
fresh views after the cell: top

# Robot state
...
# Budgets
Motion budget remaining: 18147 physics steps (~36.3 s of simulated motion).

Write the next cell.
```

- **Images in this turn:**
  - the images the cell passed to `show()`, in order, each labelled `[image: camera top, A]` with the label it gave;
  - then the top view taken after the cell, `[image: camera top, auto:after cell 1]`;
  - at most 3 images per turn.
- **Errors:** status is one of `ok / error / unreachable / timeout / budget_exhausted / rejected`. On an error, include the error text after `stdout`.
- **Stopping:** the episode ends when the cell calls `done(...)`.

### Turn cap and context size

- **Turn cap:** we evaluate with a silent cap of **20 turns** (never mentioned to the model).
- **Prompt size** (measured in our cap-20 eval, tokens):

  | turn | median | max |
  |---|---|---|
  | 1 | 3,469 | 3,515 |
  | 7 | 13,145 | 14,253 |
  | 12 | 20,851 | 23,599 |
  | 20 | 32,156 (p90 36,793) | 40,124 |

  The server's 65,536-token context holds a 20-turn episode.
- **Images per request:** at most 24 count. Our environment keeps every image for the whole episode, but replaces all but the last 24 image parts with the text `(an earlier image, no longer shown)`. Do the same, or the server refuses the request.
- **Time per turn:** a turn took 33 s (median) in our eval, but that was with dozens of episodes sharing one GPU; a single client will be faster, and we have not measured it alone.

## 3. Example client

`client_example.py` (standard `openai` package only) sends the system prompt and the first turn from
`first_turn.json` with your top image, and prints the reply and the extracted cell:

```bash
export ABC_API_KEY=$VLLM_API_KEY
python abc-halo/experiments/serve/client_example.py --base-url http://<ip>:8000/v1 --model abc-one --image top.png
```

- **Tested** against the harness's stub server (`abc-halo/pipeline/stub_server.py`), no GPU. The request had the system message, then a user turn of text, label and PNG data URI, with the sampling fields above, and the cell was extracted.
- **Not yet tested** against a live model server.
