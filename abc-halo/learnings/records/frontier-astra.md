# Frontier Astra robot demonstrations

This page records the original robot-policy episodes. The accepted v6e training dataset is documented in the [Stage 2b report](v6c/STAGE-2B.md).

The settled evaluator passed 10 of 16 episodes across 143 Python cells. Both clutter episodes ended with the requested object in the box. The rolling-pin handover and the grinder handover illustrate why a partially closed receiving gripper is insufficient evidence of transfer. The grinder stayed visible in the receiving wrist after the donor withdrew.

## Episode records

Each link opens a local `abc-rl-episode/1` record. Keep its sibling `images/` directory. The adjacent `../bridge/req_*/request.json` and image files preserve the model inputs. Use the request’s system message for training. The generic VLM recorder stamps its own `vlm-sys-v1` template/version into metadata even when the bridge serves the Halo prompt. The visible observation and action summaries and the fenced cells are in `turns[].policy_output.raw_text` and the bridge replies. Exclude native rewards, scene metadata and diagnostics from policy inputs.

“Score” and “pass” use `settled_reward` and `settled_success` after the harness’s 0.5 s settle. Scores are rounded to four decimal places. The verdict column compares the policy’s final claim with that pass field. A cap ended the episode without a claim.

| Task and local record | Seed | Cells | Score | Pass | Final claim |
|---|---:|---:|---:|:---:|---|
| [bottle_placement](../../../runs/frontier-astra/bottle_placement-7123/record/episode.json) | 7123 | 20 | 0.2000 | No | No claim (cap) |
| [bottle_placement](../../../runs/frontier-astra/bottle_placement-7124/record/episode.json) | 7124 | 18 | 0.0000 | No | Correct failure |
| [bottle_throw](../../../runs/frontier-astra/bottle_throw-7123/record/episode.json) | 7123 | 13 | 1.0000 | Yes | Correct success |
| [bottle_throw](../../../runs/frontier-astra/bottle_throw-7124/record/episode.json) | 7124 | 19 | 0.7500 | No | Correct failure |
| [grab_from_clutter](../../../runs/frontier-astra/grab_from_clutter-7123/record/episode.json) | 7123 | 5 | 1.0000 | Yes | Correct success |
| [grab_from_clutter](../../../runs/frontier-astra/grab_from_clutter-7124/record/episode.json) | 7124 | 6 | 1.0000 | Yes | Correct success |
| [handover](../../../runs/frontier-astra/handover-7123/record/episode.json) | 7123 | 20 | 0.5364 | No | No claim (cap) |
| [handover](../../../runs/frontier-astra/handover-7124/record/episode.json) | 7124 | 15 | 1.0000 | Yes | Correct success |
| [put_relative](../../../runs/frontier-astra/put_relative-7123/record/episode.json) | 7123 | 4 | 0.1837 | No | Incorrect success |
| [put_relative](../../../runs/frontier-astra/put_relative-7124/record/episode.json) | 7124 | 5 | 1.0000 | Yes | Correct success |
| [put_relative.grasp_lift](../../../runs/frontier-astra/put_relative.grasp_lift-7123/record/episode.json) | 7123 | 3 | 1.0000 | Yes | Correct success |
| [put_relative.grasp_lift](../../../runs/frontier-astra/put_relative.grasp_lift-7124/record/episode.json) | 7124 | 3 | 1.0000 | Yes | Correct success |
| [put_relative.reach](../../../runs/frontier-astra/put_relative.reach-7123/record/episode.json) | 7123 | 3 | 0.4148 | No | Incorrect success |
| [put_relative.reach](../../../runs/frontier-astra/put_relative.reach-7124/record/episode.json) | 7124 | 3 | 1.0000 | Yes | Correct success |
| [put_relative.touch](../../../runs/frontier-astra/put_relative.touch-7123/record/episode.json) | 7123 | 3 | 1.0000 | Yes | Correct success |
| [put_relative.touch](../../../runs/frontier-astra/put_relative.touch-7124/record/episode.json) | 7124 | 3 | 1.0000 | Yes | Correct success |

## Conditions and interpretation

Seeds 7123 and 7124 are in the training interval [0, 10000) from `scripts/make_teacher_dataset.py`. Reusing the pair gives matched scenes across the three put-relative rungs and the full family. These are demonstrations from one continuing agent session. I interleaved active episodes and used joint contact sheets of their newly delivered images. Each bridge conversation retained its own full history, but the acting model saw multiple episodes in the same context. Treat these records as demonstrations with that limitation when comparing them to independent, fresh-context rollouts.

The local launcher under `runs/frontier-astra/run.py` used the native ABC episode runner, BridgeChatClient, Halo’s v2 unaided system and observation text functions, subprocess cells, the default unperturbed scenes, every prior observation image, hidden turn budgets and deployment termination. I used the requested silent 20-cell cap. I viewed the reset frames and each new wrist and overhead frame. Historical image prefixes are byte-identical across successive requests. The initial EGL launch of put_relative.reach / 7123 segfaulted before publishing a request. I restarted that seed with CPU OSMesa. Every scored run was a first policy attempt. The runtime artifacts stay in the ignored runs directory on this machine.

## What guided the actions

I picked the arm using the object's side in the overhead view and estimated a first hover from the table edges and bases. The reported tool xyz anchored each correction in metres. I used those state fields from the observation without explicitly calling `robot.state()`. The overhead view was especially helpful after withdrawing the hands to check the side of a placement. The wrist view exposed details hidden by the palm, including a carton barcode, the tomato stem, and which side of a fingertip a bottle occupied.

I usually approached low and used the wrist view to place the object between the pads. In a lift I checked whether the object moved with the wrist and whether the measured opening stayed above fully closed. Seeing an object against both pads during closure could still give a false positive. On the first grinder transfer, the receiver stopped at 62.5 mm but closed to 1.2 mm after the donor moved. On a later attempt I lifted the receiver clear first, verified the wood at the right-side destination, then set it down. For a placement I looked for an empty source site and the object at its destination after the hands cleared.

The recipe’s low final alignment and instruction to recheck after each correction helped. I did not explicitly measure image units per metre or compute a subtraction with a fitted scale. A single image scale was less relevant when I switched to a tilted or side-facing wrist, or when the object rolled between observations. In bottle_throw / 7123 I used a low rotated wrist view for the grey bottle, kept yaw and x/y fixed during descent, then raised in the same orientation. On the bowl reach I accepted apparent alignment and a low measured z. The evaluator rejected that reach while the separate bowl touch passed. The images establish neither the exact final 3D offset nor which term failed in the potato placement.

## Interface observations

- The two wrist cameras were available and frequently useful. What I lacked during a transfer was a stationary side view showing the vertical separation between the receiver pads, donor pads and target. The left wrist could show a handle crossing the fingertips while the gripper closed empty.
- The measured opening, tracking errors and later lift were more informative together than any individual signal. The interface supplied no finger-specific contact identity or object-relative depth. Closing against a base plate could also leave a nonzero opening. In the grey-bottle recovery the opening collapsed on a short test lift.
- The automatic orientation sometimes changed between a low grasp and a high carry. Explicit poses helped preserve a grasp direction, but joint limits and wrist collisions could make a geometrically plausible request unusable. The unreachable error’s pose and joint-limit details helped choose the next candidate.
- The grey and green placement bins moved during approaches and rolled when tipped. Overhead alignment at release did little to recover an opening that had turned sideways. The orange-bin runs included a separate vertical clearance move before travelling laterally. Both initially deposited bottles successfully. These episodes do not isolate bin geometry or approach path as the cause of the difference.
- I never called `robot.move_waypoints()`, `robot.reachable()`, or `robot.state()` directly in a submitted cell. I used individual moves, exceptions from actual motion, and the robot state printed automatically. I used both wrist cameras and the automatic top view without reading RGB arrays numerically.

## Three complete bridge replies

### put_relative.grasp_lift-7123, cell 3

The barcode is still between the pads after lifting, and the measured opening stayed at 34.3 mm. I’ll hold the carton here.
```python
done("Boxed drink held in the air.")
```

### handover-7124, cell 13

The right pads now visibly bracket the grinder at 50.7 mm. I’ll release the donor, lift the receiver first to clear the open fingers, and move to the right half.
```python
robot.gripper(left=1)
robot.move(right=(.287,.03,.29))
robot.move(right=(.28,-.22,.14))
show(robot.look('right_wrist'))
```

### bottle_throw-7123, cell 11

The grey bottle runs between the open pads now. I’ll descend at the same x and y, close, and lift straight up in the same orientation.
```python
mv('right',Pose((.264,-.24,.03),g))
grip('right',0)
mv('right',Pose((.264,-.24,.15),g))
show(robot.look('right_wrist'))
```


## Supervised training shard

From the abc-halo directory, run `.venv/bin/python experiments/frontier/astra/build_sft.py`. This writes [train.jsonl](../../../runs/frontier-astra/sft/train.jsonl) and its images. Pass `--image-root` with the shard directory on the training host when exporting for another machine.

The existing v6c builder selects episodes by stage, outcome, correction count and token length, then mixes in perception questions. I inspected the actual assistant turns and image references in the five locally available v6 source stages, filtering to IDs selected by v6c and the unaided SDK. Of those 10,304 episode rows, 6,374 first replies mention a probe. None contains a wrist-camera image. This count excludes the separate v6b sources and the perception-question rows. In a sampled trajectory teacher handover, the first reply measures the camera and the final reply compares object and goal coordinates. In the successful Astra handover, the receiver closed, the test lift exposed a slip, and the policy changed its approach before transferring the object.

The shard keeps one complete conversation per settled pass with an agent-issued stop. It contains 10 episodes, 59 assistant cells, and 100 images including 41 wrist frames. Full histories preserve missed grasps and their observed consequences inside successful recoveries. Only bridge messages and actual replies enter the conversation. Using the pinned Gemma processor and training template, the longest row is 20,377 tokens against the 24,576-token limit. These rows cover two training seeds and include no successful bottle_placement demonstration. Use separate evaluation scenes to measure whether the learned behavior transfers.
