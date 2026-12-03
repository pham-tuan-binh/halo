# ruff: noqa: F821
# Look at the table with both arms raised; mark the bin and each bottle with
# its workspace position so frames and units can be checked by eye.
park()
frame = robot.look("top", depth=True)
bin_, bottles, mask = find_bin_and_bottles(frame)
names = [f"B{i}" for i in range(len(bottles))]
img = overlay(frame, mask, bottles, names)
if bin_ is not None:
    img = annotate(
        img,
        points=[(*bin_["uv"], f"bin {bin_['center'][0]:.2f},{bin_['center'][1]:.2f}")],
        color=(255, 220, 0),
    )
show(img, "top view: bin and bottles, W x,y in m")
print(
    f"bin found={bin_ is not None} center={bin_ and bin_['center']} rim_height_m={bin_ and bin_['height_m']} radius_m={bin_ and bin_['radius_m']}"
)
for name, b in zip(names, bottles, strict=True):
    print(
        f"bottle {name} center={b['center'][0]:.3f},{b['center'][1]:.3f} axis_yaw_rad={b['axis_yaw']:.2f} length_m={b['length_m']:.3f}"
    )
print(f"bottles count={len(bottles)}")

# Deliberately command a point beyond the table edge to see how an
# unreachable target is reported; nothing moves.
try:
    robot.move(left=Pose((0.75, 0.55, 0.05), top_down(0.0)))
except UnreachableError as e:
    print(f"reach_check unreachable=True message={str(e)[:160]!r}")
skipped = []
