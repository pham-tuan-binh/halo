"""Events and handover verdicts from a contact timeline; definitions in ``abc_rl.diagnostics``."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from .timeline import ARMS, HELD_CODES, THRESHOLDS, ContactTimeline, Thresholds


def _hold_series(pinch: Sequence[bool], touch: Sequence[bool]) -> list[bool]:
    out: list[bool] = []
    prev = False
    for p, tch in zip(pinch, touch, strict=True):
        cur = bool(p) or (prev and bool(tch))
        out.append(cur)
        prev = cur
    return out


def _rle(codes: Sequence[Any], t: Sequence[float]) -> list[list[Any]]:
    """Run-length encode: [[t_start, t_end, value], ...]."""
    out: list[list[Any]] = []
    for i, c in enumerate(codes):
        if out and out[-1][2] == c:
            out[-1][1] = t[i]
        else:
            out.append([t[i], t[i], c])
    return out


def _mean_vertical_accel(t: Sequence[float], h: Sequence[float], i: int, j: int) -> float:
    """Mean second derivative of height (m/s^2) over samples ``i..j``; 0 if under three."""
    acc = []
    for k in range(i + 1, j):
        dt0, dt1 = t[k] - t[k - 1], t[k + 1] - t[k]
        if dt0 > 0 and dt1 > 0:
            v0, v1 = (h[k] - h[k - 1]) / dt0, (h[k + 1] - h[k]) / dt1
            acc.append(2.0 * (v1 - v0) / (dt0 + dt1))
    return sum(acc) / len(acc) if acc else 0.0


def _free_flight_start(
    t: Sequence[float],
    height: Sequence[float],
    touch: dict[str, list[bool]],
    support: Sequence[bool],
    i: int,
    j: int,
    dt: float,
    th: Thresholds,
) -> int | None:
    """First sample in ``i..j`` that starts a free flight long and fast enough to be a fall."""
    k = i
    while k <= j:
        if support[k] or touch["left"][k] or touch["right"][k]:
            k += 1
            continue
        m = k
        while m + 1 <= j and not (support[m + 1] or touch["left"][m + 1] or touch["right"][m + 1]):
            m += 1
        long_enough = (t[m] - t[k]) + dt >= th.drop_min_s
        if long_enough and _mean_vertical_accel(t, height, k, m) <= -th.free_fall_accel_m_s2:
            return k
        k = m + 1
    return None


def _ev(
    events: list[dict[str, Any]],
    kind: str,
    i: int,
    t: Sequence[float],
    step: Sequence[int],
    turn: Sequence[int],
    **kw: Any,
) -> None:
    events.append(
        {"type": kind, "t": round(float(t[i]), 4), "step": int(step[i]), "turn": int(turn[i]), **kw}
    )


def analyze_object(tl: ContactTimeline, name: str, th: Thresholds = THRESHOLDS) -> dict[str, Any]:
    """Events and per-step series for one object; definitions in the module docstring."""
    n = len(tl)
    t, step, turn = tl.t, tl.step, tl.turn
    if n == 0:
        return {"object": name, "events": [], "held_by": [], "n_samples": 0}
    hold = {a: _hold_series(tl.pinch(name, a), tl.touch(name, a)) for a in ARMS}
    touch = {a: tl.touch(name, a) for a in ARMS}
    support = tl.support[name]
    height = tl.height[name]
    first_touch_any = next((i for i in range(n) if touch["left"][i] or touch["right"][i]), None)
    h0 = height[max(0, (n if first_touch_any is None else first_touch_any) - 1)]
    held_code = [(1 if hold["left"][i] else 0) | (2 if hold["right"][i] else 0) for i in range(n)]
    dt = (t[-1] - t[0]) / max(n - 1, 1) if n > 1 else 0.0

    events: list[dict[str, Any]] = []
    first_grasp: dict[str, int | None] = {
        a: next((i for i in range(n) if hold[a][i]), None) for a in ARMS
    }
    first_touch: dict[str, int | None] = {
        a: next((i for i in range(n) if touch[a][i]), None) for a in ARMS
    }
    for a in ARMS:
        if first_grasp[a] is not None:
            _ev(events, "first_grasp", first_grasp[a], t, step, turn, arm=a)

    lifted_i = next(
        (
            i
            for i in range(n)
            if held_code[i] and not support[i] and height[i] - h0 >= th.lift_height_m
        ),
        None,
    )
    if lifted_i is not None:
        _ev(events, "lifted", lifted_i, t, step, turn)

    # both_hold segments
    both_total = 0.0
    both_first: int | None = None
    i = 0
    while i < n:
        if held_code[i] == 3:
            j = i
            while j + 1 < n and held_code[j + 1] == 3:
                j += 1
            dur = (t[j] - t[i]) + dt
            if dur >= th.both_hold_min_s:
                both_total += dur
                if both_first is None:
                    both_first = i
                _ev(
                    events,
                    "both_hold",
                    i,
                    t,
                    step,
                    turn,
                    duration_s=round(dur, 4),
                    airborne=not support[i],
                )
            i = j + 1
        else:
            i += 1

    drops: list[int] = []
    if lifted_i is not None:
        i = lifted_i
        while i < n:
            if held_code[i] or support[i] or not held_code[i - 1]:
                i += 1
                continue
            j = i  # [i, j] = stretch with no arm holding, starting airborne right after a hold
            while j + 1 < n and not held_code[j + 1]:
                j += 1
            drop_i = _free_flight_start(t, height, touch, support, i, j, dt, th)
            landed = next((k for k in range(i, j + 1) if support[k]), None)
            if drop_i is None and landed is not None:
                if height[i - 1] - height[landed] >= th.drop_height_m:
                    drop_i = i
            if drop_i is not None:
                drops.append(drop_i)
                _ev(
                    events,
                    "dropped",
                    drop_i,
                    t,
                    step,
                    turn,
                    last_held_by=HELD_CODES[held_code[i - 1]],
                    height_m=round(height[i - 1], 4),
                )
            i = j + 1

    lost_i = next((i for i in range(n) if height[i] > th.lost_height_m or height[i] < -0.2), None)
    if lost_i is not None:
        _ev(events, "object_lost", lost_i, t, step, turn, height_m=round(height[lost_i], 3))

    # placed: at the end, on a support, nobody holds it, after having been lifted
    placed = bool(lifted_i is not None and support[-1] and held_code[-1] == 0)
    if placed:
        last_hold = max((k for k in range(n) if held_code[k]), default=0)
        k = next((k for k in range(last_hold, n) if support[k]), n - 1)
        _ev(events, "placed", k, t, step, turn, pos=[round(v, 4) for v in tl.pos[name][-1]])

    events.sort(key=lambda e: (e["t"], e["type"]))
    return {
        "object": name,
        "n_samples": n,
        "events": events,
        "grasped": {a: first_grasp[a] is not None for a in ARMS},
        "touched": {a: first_touch[a] is not None for a in ARMS},
        "first_grasp_t": {a: (None if first_grasp[a] is None else t[first_grasp[a]]) for a in ARMS},
        "first_touch_t": {a: (None if first_touch[a] is None else t[first_touch[a]]) for a in ARMS},
        "lifted": lifted_i is not None,
        "max_height_m": round(max(height), 4),
        "initial_height_m": round(h0, 4),
        "both_hold_s": round(both_total, 4),
        "both_hold_first_t": None if both_first is None else t[both_first],
        "n_drops": len(drops),
        "object_lost": lost_i is not None,
        "object_lost_at_reset": lost_i is not None
        and turn[lost_i] <= 1
        and not any(held_code[: lost_i + 1]),
        "placed": placed,
        "final_pos": [round(v, 4) for v in tl.pos[name][-1]],
        "final_held_by": HELD_CODES[held_code[-1]],
        "final_support": bool(support[-1]),
        # private helpers for handover_verdict (stripped before serialization)
        "_hold": hold,
        "_touch": touch,
        "_support": support,
        "_held_code": held_code,
        "_drops": drops,
        "_dt": dt,
    }


def handover_verdict(
    tl: ContactTimeline,
    name: str,
    *,
    native_success: bool,
    start_side: str | None = None,
    th: Thresholds = THRESHOLDS,
    analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Handover verdict for one object.

    ``verdict`` is one of:

    * ``completed``                  hand-to-hand transfer with retention and native success.
    * ``transferred_not_placed``     hand-to-hand transfer with retention, native scorer not satisfied
                                     (still held, wrong spot, ...).
    * ``transferred_via_table``      the giver put the object down and the receiver picked it
                                     up (relay); the native scorer is reported separately.
    * ``pushed_or_thrown``           native success without any transfer between grippers.
    * ``dropped_during_transfer``    object fell (free flight) after the giver's grasp, no retention.
    * ``receiver_touched_only``      receiving gripper touched (or even held together with the
                                     giver) but did not retain the object after release.
    * ``grasped_no_transfer``        an arm grasped, the other arm never touched the object.
    * ``never_grasped``              no gripper ever held the object.
    """
    a = analysis or analyze_object(tl, name, th)
    t, step, turn = tl.t, tl.step, tl.turn
    n = len(tl)
    events: list[dict[str, Any]] = []
    out: dict[str, Any] = {
        "object": name,
        "start_side": start_side,
        "native_success": bool(native_success),
    }
    if n == 0:
        out.update(verdict="pushed_or_thrown" if native_success else "never_grasped", events=[])
        return out
    hold, touch, support = a["_hold"], a["_touch"], a["_support"]
    fg = {arm: next((i for i in range(n) if hold[arm][i]), None) for arm in ARMS}
    grasped_arms = [arm for arm in ARMS if fg[arm] is not None]
    if not grasped_arms:
        out.update(
            verdict="pushed_or_thrown" if native_success else "never_grasped",
            giver=None,
            receiver=None,
            events=events,
        )
        return out
    giver = min(grasped_arms, key=lambda arm: fg[arm])  # type: ignore[arg-type,return-value]
    receiver = "right" if giver == "left" else "left"
    out["giver"], out["receiver"] = giver, receiver
    out["giver_matches_start_side"] = None if start_side is None else (giver == start_side)
    g0 = fg[giver]
    assert g0 is not None

    recv_touch_i = next((i for i in range(g0, n) if touch[receiver][i]), None)
    if recv_touch_i is not None:
        _ev(events, "receiver_touched", recv_touch_i, t, step, turn, arm=receiver)

    # Release moments: the giver stops touching while the receiver touches the object.
    retained_i: int | None = None
    release_i: int | None = None
    dt = a["_dt"]
    retain_n = max(1, math.ceil(th.retain_s / dt)) if dt > 0 else 1
    grace_n = max(0, math.ceil(th.pinch_grace_s / dt)) if dt > 0 else 0
    for i in range(max(g0, 1), n):
        if not (touch[giver][i - 1] and not touch[giver][i] and touch[receiver][i]):
            continue
        if release_i is None:
            release_i = i
        # The receiver may close its second finger just after the giver lets go; until
        # then the object rests in its gripper, which keeps touching it.
        k = i
        while k < n and k - i < grace_n and touch[receiver][k] and not hold[receiver][k]:
            k += 1
        if k >= n or not hold[receiver][k]:
            continue
        # Retained: held for retain_n samples (or set down while held) without the giver,
        # and carried clear of every support by the receiver alone at some point. A long
        # object may drag one end on the table during the exchange itself.
        j, ok = k, False
        while j < n and hold[receiver][j]:
            if j - k + 1 >= retain_n or (support[j] and j > k):
                ok = True
                break
            j += 1
        end = j
        while end + 1 < n and hold[receiver][end + 1]:
            end += 1
        carried = any(not support[m] and not touch[giver][m] for m in range(i, end + 1))
        if ok and carried and not any(touch[giver][i : j + 1]):
            retained_i = release_i = i
            break
    if release_i is not None:
        _ev(
            events,
            "giver_released",
            release_i,
            t,
            step,
            turn,
            arm=giver,
            airborne=not support[release_i],
        )
    if retained_i is not None:
        _ev(
            events,
            "receiver_retained",
            retained_i,
            t,
            step,
            turn,
            arm=receiver,
            retain_s=th.retain_s,
        )

    drops_after_grasp = [
        d for d in a["_drops"] if d >= g0 and (retained_i is None or d < retained_i)
    ]

    relay_i = None if retained_i is not None else _relay_index(tl, name, a, giver, receiver, th)
    if relay_i is not None:
        _ev(events, "receiver_relay_lift", relay_i, t, step, turn, arm=receiver)

    if retained_i is not None:
        verdict = "completed" if native_success else "transferred_not_placed"
    elif relay_i is not None:
        verdict = "transferred_via_table"
    elif native_success:
        verdict = "pushed_or_thrown"
    elif drops_after_grasp and recv_touch_i is not None:
        verdict = "dropped_during_transfer"
    elif recv_touch_i is not None:
        verdict = "receiver_touched_only"
    elif drops_after_grasp:
        verdict = "dropped_during_transfer"
    else:
        verdict = "grasped_no_transfer"
    events.sort(key=lambda e: e["t"])
    out.update(verdict=verdict, events=events, both_hold_s=a["both_hold_s"], placed=a["placed"])
    return out


def _relay_index(
    tl: ContactTimeline, name: str, a: dict[str, Any], giver: str, receiver: str, th: Thresholds
) -> int | None:
    """First step where the receiver lifts the object after the giver set it down, else None."""
    hold, touch, support = a["_hold"], a["_touch"], a["_support"]
    height, pos, h0 = tl.height[name], tl.pos[name], a["initial_height_m"]
    giver_last = max(i for i in range(len(tl)) if hold[giver][i])
    rest_pos: tuple[float, float, float] | None = None  # where it lay with neither arm holding it
    for i in range(giver_last + 1, len(tl)):
        if support[i] and not hold[receiver][i] and not hold[giver][i]:
            rest_pos = pos[i]
        if rest_pos is None or not hold[receiver][i] or touch[giver][i]:
            continue
        lifted = not support[i] and height[i] - h0 >= th.lift_height_m
        if lifted or math.dist(pos[i], rest_pos) >= th.relay_move_m:
            return i
    return None


def public_analysis(a: dict[str, Any]) -> dict[str, Any]:
    """``analyze_object`` output without the private series used by ``handover_verdict``."""
    return {k: v for k, v in a.items() if not k.startswith("_")}


def held_by_rle(tl: ContactTimeline, name: str, a: dict[str, Any]) -> list[list[Any]]:
    """``[[t_start_s, t_end_s, "none"|"left"|"right"|"both"], ...]`` for the replay strip."""
    return _rle([HELD_CODES[c] for c in a["_held_code"]], tl.t)


def height_series(tl: ContactTimeline, name: str, hz: float = 10.0) -> list[list[float]]:
    """Downsampled [[t, height_m], ...] for plotting."""
    out: list[list[float]] = []
    last = -1e9
    for ti, h in zip(tl.t, tl.height[name], strict=True):
        if ti - last >= 1.0 / hz - 1e-9:
            out.append([round(ti, 3), round(h, 4)])
            last = ti
    return out
