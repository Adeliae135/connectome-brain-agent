"""A small, deterministic synthetic transfer screen; not a runtime component."""
from collections import deque
from dataclasses import dataclass
from itertools import permutations
import json


@dataclass(frozen=True)
class Layout:
    nodes: tuple
    links: tuple


def held_layouts():
    return {
        "cycle": Layout(tuple("ABCD"), ("AB", "BC", "CD", "DA")),
        "star": Layout(tuple("PQRST"), ("PQ", "PR", "PS", "PT")),
        "path": Layout(tuple("vwxyz"), ("vw", "wx", "xy", "yz")),
    }


def features(layout, state, action):
    cart, dest = action
    src = state[cart]
    adjacent = any({src, dest} == {a, b} for a, b in layout.links)
    return adjacent, dest != state[1 - cart]


def relocate(state, action):
    cart, dest = action
    new = list(state)
    new[cart] = dest
    return tuple(new)


def train(examples):
    table = {}
    for layout, state, action, observation in examples:
        if observation not in (state, relocate(state, action)):
            raise ValueError("transition outside supplied single-cart effect")
        key = features(layout, state, action)
        outcome = observation != state
        if key in table and table[key] != outcome:
            raise ValueError("inconsistent transition observations")
        table[key] = outcome
    return tuple(sorted(table.items()))


def demonstrations():
    # Literal examples, not labels drawn from the held oracle.
    line = Layout(tuple("1234"), ("12", "23", "34"))
    s = ("1", "2")
    # Nonadjacent occupied needs a different start or map: moving cart 0 to
    # cart 1's source cannot be both adjacent and nonadjacent at one placement.
    return (
        (line, s, (0, "2"), s),
        (line, s, (0, "4"), s),
        (line, ("1", "3"), (0, "3"), ("1", "3")),
        (line, s, (1, "3"), ("1", "3")),
    )


def proposed_edges(layout, state, mode, table, examples):
    for cart in range(len(state)):
        for dest in layout.nodes:
            if dest == state[cart]:
                continue
            action = (cart, dest)
            feature = features(layout, state, action)
            if mode == "adjacency_only":
                accept = feature[0]
            elif mode == "vacancy_only":
                accept = feature[1]
            elif mode == "exact_replay":
                accept = any(
                    old == layout and s == state and a == action and new != s
                    for old, s, a, new in examples
                )
            elif mode in ("trained", "three_demo"):
                accept = table.get(feature, False)
            else:
                raise ValueError("unknown control")
            if accept:
                yield action, relocate(state, action)


def predicted_paths(layout, start, mode, table, examples):
    # One BFS covers every goal from this start. A colliding hypothetical
    # state is allowed for the adjacency-only ablation, not repaired for it.
    q = deque([start])
    parent = {start: None}
    while q:
        state = q.popleft()
        for action, new in proposed_edges(layout, state, mode, table, examples):
            if new not in parent:
                parent[new] = state, action
                q.append(new)
    return parent


def plan_to(parent, goal):
    if goal not in parent:
        return None
    state, reverse = goal, []
    while parent[state] is not None:
        state, action = parent[state]
        reverse.append(action)
    return tuple(reversed(reverse))


def oracle_moves(layout, state, closed=()):
    # Independent enumeration: traverse actual links from a cart to the far end.
    for left, right in layout.links:
        if (left, right) in closed or (right, left) in closed:
            continue
        for i, occupied in enumerate(state):
            if occupied == left:
                end = right
            elif occupied == right:
                end = left
            else:
                continue
            if end in state:
                continue
            nxt = (end, state[1]) if i == 0 else (state[0], end)
            yield (i, end), nxt


def true_distances(layout, start, closed=()):
    dist = {start: 0}
    layer = {start}
    depth = 0
    while layer:
        depth += 1
        following = {
            new for state in layer for _, new in oracle_moves(layout, state, closed)
            if new not in dist
        }
        dist.update({new: depth for new in following})
        layer = following
    return dist


def execute(layout, state, actions, closed=()):
    for action in actions:
        allowed = dict(oracle_moves(layout, state, closed))
        if action not in allowed:
            return None
        state = allowed[action]
    return state


def score(layout, mode, frozen, examples, closed=()):
    totals = dict(reachable=0, solved=0, shortest=0, unreachable=0,
                  declined_unreachable=0, illegal_plan=0, cases=0)
    states = tuple(permutations(layout.nodes, 2))
    table = dict(frozen)
    for start in states:
        paths = predicted_paths(layout, start, mode, table, examples)
        distances = true_distances(layout, start, closed)
        for goal in states:
            if start == goal:
                continue
            totals["cases"] += 1
            reachable = goal in distances
            totals["reachable" if reachable else "unreachable"] += 1
            plan = plan_to(paths, goal)
            if plan is None:
                totals["declined_unreachable"] += not reachable
                continue
            outcome = execute(layout, start, plan, closed)
            if outcome is None:
                totals["illegal_plan"] += 1
            elif outcome == goal:
                totals["solved"] += 1
                totals["shortest"] += len(plan) == distances[goal]
    return totals


def run():
    examples = demonstrations()
    full, partial = train(examples), train(examples[:-1])
    layouts = held_layouts()
    rows = {
        name: {mode: score(layout, mode, partial if mode == "three_demo" else full,
                           examples) for mode in ("trained", "adjacency_only",
                           "vacancy_only", "exact_replay", "three_demo")}
        for name, layout in layouts.items()
    }
    return {"schema": 1, "held": rows,
            "unannounced_closed_edge": score(layouts["cycle"], "trained", full,
                                               examples, closed=(("A", "B"),))}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
