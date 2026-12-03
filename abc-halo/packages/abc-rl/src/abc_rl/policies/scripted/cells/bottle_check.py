# ruff: noqa: F821
# Count what is still on the table after the drops.
park()
frame = robot.look("top", depth=True)
bin_, bottles, mask = find_bin_and_bottles(frame)
show(
    overlay(frame, mask, bottles, [f"B{i}" for i in range(len(bottles))]),
    "bottles left on the table",
)
print(f"final bottles_on_table={len(bottles)} skipped={len(skipped)}")
