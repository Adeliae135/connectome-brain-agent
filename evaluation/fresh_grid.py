"""Across-layout local transition transfer in a deliberately small robot world."""

import random
from collections import deque
from itertools import product

if __package__:
    from .fresh_panel import Affine, classify, consensus
else:
    from fresh_panel import Affine, classify, consensus

TRAIN = (
    (6, 5, 2, 1, (0, 0), (1, 3)),
    (7, 5, 3, 2, (0, 4), (2, 0)),
)
HELD = (
    (6, 5, 2, 2, (1, 0), (0, 3)),
    (7, 5, 3, 1, (0, 2), (2, 4)),
    (7, 6, 3, 3, (1, 5), (0, 0)),
    (8, 6, 4, 4, (3, 2), (1, 4)),
)
NAMES = ("A", "not_B", "and", "or", "nand", "A_and_not_B", "layout_parity")
ACTIONS = ((0, -1), (0, 1), (-1, 0), (1, 0), "toggle")


def ground_truth(name, board, mask):
    a, b = bool(mask & 1), bool(mask & 2)
    if name == "A":
        return a
    if name == "not_B":
        return not b
    if name == "and":
        return a and b
    if name == "or":
        return a or b
    if name == "nand":
        return not (a and b)
    if name == "A_and_not_B":
        return a and not b
    if name == "layout_parity":
        return not a if board[3] % 2 else a
    raise ValueError(name)


def step(board, state, action, gate):
    w, h, wx, dy, pad_a, pad_b = board
    x, y, mask = state
    if action == "toggle":
        flag = 1 if (x, y) == pad_a else 2 if (x, y) == pad_b else 0
        return (x, y, mask ^ flag)
    nx, ny = x + action[0], y + action[1]
    if not (0 <= nx < w and 0 <= ny < h) or (nx == wx and ny != dy):
        return state
    if (nx, ny) == (wx, dy):
        opened = gate(board, mask)
        if opened is None:
            return None
        if not opened:
            return state
    return nx, ny, mask


def enter_observation(board, mask, gate):
    wx, dy = board[2:4]
    s = (wx - 1, dy, mask)
    end = step(board, s, (1, 0), gate)
    return None if end is None else int(end != s)


def learners(observations):
    # The input contains only a lamp mask and a TRAIN outcome. No world labels,
    # held labels, or gate truth functions are available to any learner.
    unary = [tuple(f(m) for m in range(4)) for f in (
        lambda m: 0, lambda m: 1, lambda m: int(bool(m & 1)),
        lambda m: int(bool(m & 2)), lambda m: int(not (m & 1)),
        lambda m: int(not (m & 2)))]
    consistent = [t for t in unary if all(t[m] == y for m, y in observations)]
    local = {}
    for m, y in observations:
        local.setdefault(m, set()).add(y)
    def table(board, m):
        known = local.get(m, set())
        return next(iter(known)) if len(known) == 1 else None
    aff = Affine(2, observations)
    return {"unary": lambda b, m: consensus(consistent, m),
            "affine": lambda b, m: aff(m), "table": table}


def tasks(index, board):
    w, h = board[:2]
    ys = random.Random(64200 + index).sample(list(product(range(h), repeat=2)), 4)
    return [((0, sy, m), (w - 1, gy)) for m, (sy, gy) in enumerate(ys)]


def plan(board, start, goal, gate):
    # Failure to find a fully predicted path means abstention, not success in
    # an unobserved environment. Predictions, never test feedback, drive BFS.
    queue, prev = deque([start]), {start: None}
    while queue:
        s = queue.popleft()
        if s[:2] == goal:
            p = []
            while prev[s] is not None:
                s, a = prev[s]
                p.append(a)
            return p[::-1]
        for a in ACTIONS:
            nxt = step(board, s, a, gate)
            if nxt is not None and nxt not in prev:
                queue.append(nxt)
                prev[nxt] = (s, a)
    return None


def assess_plan(board, start, goal, predicted_gate, truth):
    p = plan(board, start, goal, predicted_gate)
    if p is None:
        return "abstain", None
    s = start
    for a in p:
        s = step(board, s, a, truth)
        assert s is not None
    return ("success" if s[:2] == goal else "failure"), len(p)


def grid_suite():
    assert len(set(TRAIN + HELD)) == 6
    out = {"training_layouts": TRAIN, "held_layouts": HELD,
           "held_tasks": [tasks(i, b) for i, b in enumerate(HELD)], "worlds": []}
    for name in NAMES:
        true = lambda b, m: ground_truth(name, b, m)
        world = {"id": name, "budgets": []}
        for count in (3, 4):
            obs = [(m, enter_observation(b, m, true)) for b in TRAIN for m in range(count)]
            arms = learners(obs)
            arms["oracle"] = true
            row = {"unique_masks": count, "train_actions": len(obs),
                   "training": obs, "arms": {}}
            for arm_name, pred in arms.items():
                navigation = dict(success=0, failure=0, abstain=0, n=0)
                layout_rows, all_out, all_true = [], [], []
                for i, b in enumerate(HELD):
                    guess = [enter_observation(b, m, pred) for m in range(4)]
                    target = [enter_observation(b, m, true) for m in range(4)]
                    all_out.extend(guess)
                    all_true.extend(target)
                    episodes = []
                    for start, goal in out["held_tasks"][i]:
                        verdict, n = assess_plan(b, start, goal, pred, true)
                        navigation[verdict] += 1
                        navigation["n"] += 1
                        episodes.append([verdict, n])
                        if arm_name == "oracle":
                            assert verdict == "success" and n >= 5
                    layout_rows.append({"layout": i, "guesses": guess, "truth": target,
                                        "navigation": episodes})
                row["arms"][arm_name] = {"transition": classify(all_out, all_true),
                    "navigation": navigation, "layouts": layout_rows}
            world["budgets"].append(row)
        out["worlds"].append(world)
    return out
