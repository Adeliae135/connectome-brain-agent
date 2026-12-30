"""Frozen metadata and decision rules for the fabricated gate comparison.

Pure standard-library code: no model construction, solver, device or data I/O.
Input records and evaluator-only target records are sealed separately.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import permutations
import json
import math


PROTOCOL_SHA256 = "f499ca192bd78b4b3d9b9e64fe8c582f8c81b750f955df93e245c6ef6e1a61f3"
PIN_AMENDMENT_SHA256 = "78e74f23cee2bde89bdaee08a2794c68e7eda6f09252d795e574426478ca0269"
INPUTS_SHA256 = "cb43fef5966b615c3a8b9e64909ac0a8a5a8a44b09aac230389bbfa639450819"
TARGETS_SHA256 = "6190b3413278267cac39bb9b90336fe03ba20fd8aa4b30d17634c46bd7838e43"
CHANNELS = ("screen", "camera", "audio")
MODALITIES = ("screen", "camera", "microphone")
FAMILIES = ("stable", "glitch", "switch", "absence", "ambiguity")
ARMS = ("LEGACY", "SPIKE-STATEFUL", "SPIKE-RESET", "SPIKE-ZERO-RECURRENCE", "EMA")
B_ARMS = ARMS[1:4]
CONTINUOUS_B_ARMS = (ARMS[1], ARMS[3])
WINDOW_STEPS = 4
DT_MS = 1.0
TIMING_REPETITIONS = 5
TIMING_EPISODES = ("stable:0", "absence:0")
RESUME_EPISODES = ("stable:0", "glitch:0", "absence:0")
INTERLEAVE_EPISODES = ("stable:0", "switch:0")
ARM_CORRECTNESS_CAP_NS = 150_000_000_000
ARM_TIMING_CAP_NS = 90_000_000_000
TOTAL_CAP_NS = 900_000_000_000


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(value):
    return sha256(canonical(value)).hexdigest()


@dataclass(frozen=True, slots=True)
class Packet:
    channel: int
    modality: str
    source: str
    sequence: int
    timestamp_ns: int
    encoder_id: str
    encoder_version: str
    vector: tuple[float, float]


@dataclass(frozen=True, slots=True)
class InputTick:
    episode: str
    tick: int
    packets: tuple[Packet, ...]

    @property
    def mask(self):
        return tuple(any(p.channel == i for p in self.packets) for i in range(3))


@dataclass(frozen=True, slots=True)
class TargetTick:
    episode: str
    family: str
    tick: int
    label: int
    true_channel: int | None
    category: str  # SUPPORTED, UNAVAILABLE_TARGET, AMBIGUOUS
    challenge: str | None


def _packet(episode, tick, lane, value, cue):
    modality = MODALITIES[lane]
    return Packet(lane, modality, f"manufactured-gate/{episode}/{modality}", tick,
                  (tick+1)*4_000_000, f"synthetic-gate:{modality}", "v1",
                  (float(value), float(cue)))


def generate():
    """Exact held schedule; no inference, target injection or model access."""
    orders = tuple(permutations(range(3)))
    inputs, targets = [], []
    for family in FAMILIES:
        for i in range(6):
            episode = f"{family}:{i}"
            r, d, u = orders[i//2 if family == "ambiguity" else i]
            for t in range(8):
                valid = (0, 1, 2)
                if family == "ambiguity":
                    v = 1 if (t+i//2)%2 == 0 else -1
                    y = v if i%2 == 0 else -v
                    values = {j:v if j == r else -v for j in valid}
                    cues = dict.fromkeys(valid, 0)
                    true = None
                    category = "AMBIGUOUS"
                    challenge = None
                else:
                    y = 1 if (t+i)%2 == 0 else -1
                    true = d if family == "switch" and t >= 4 else r
                    values = {j:y if j == true else -y for j in valid}
                    cues = {j:2 if j == true else -2 for j in valid}
                    if family == "glitch" and t == 3:
                        cues[r], cues[d] = cues[d], cues[r]
                    if family == "absence":
                        valid = ((r,d,u), (r,d,u), (d,u), (), (r,d), (r,u), (r,d,u), (r,))[t]
                    category = "SUPPORTED" if true in valid else "UNAVAILABLE_TARGET"
                    challenge = ("GLITCH" if family == "glitch" and t in (3,4)
                                 else "SWITCH" if family == "switch" and t in (4,5) else None)
                inputs.append(InputTick(episode,t,tuple(_packet(episode,t,j,values[j],cues[j])
                                                       for j in sorted(valid))))
                targets.append(TargetTick(episode,family,t,y,true,category,challenge))
    return tuple(inputs),tuple(targets)


def input_sha(inputs):
    return sha([asdict(x) for x in inputs])


def target_sha(targets):
    return sha([asdict(x) for x in targets])


def verify_cases(inputs, targets):
    """Independent structural/count/ambiguity validation, no gate results."""
    keys = tuple((f"{f}:{i}",t) for f in FAMILIES for i in range(6) for t in range(8))
    require(type(inputs) is tuple and type(targets) is tuple, "immutable record tuples required")
    require(tuple((x.episode,x.tick) for x in inputs) == keys
            and tuple((x.episode,x.tick) for x in targets) == keys, "frozen schedule/order")
    counts = {family:dict(supported=0, unavailable=0, ambiguous=0, windows=0, challenge=0)
              for family in FAMILIES}
    seen = set()
    last = {}
    empty = 0
    label_by_case = {}
    observed = {}
    for x,y in zip(inputs,targets,strict=True):
        require(type(x) is InputTick and type(y) is TargetTick and type(x.packets) is tuple,
                "record type")
        require(y.family == x.episode.split(":")[0] and type(y.label) is int and y.label in (-1,1),
                "evaluator label schema")
        lanes = tuple(p.channel for p in x.packets)
        require(lanes == tuple(sorted(set(lanes))) and all(type(j) is int and j in range(3) for j in lanes),
                "duplicate/reordered lane")
        for p in x.packets:
            require(type(p) is Packet and p.modality == MODALITIES[p.channel]
                    and p.encoder_id == f"synthetic-gate:{p.modality}" and p.encoder_version == "v1"
                    and p.source == f"manufactured-gate/{x.episode}/{p.modality}"
                    and type(p.sequence) is int and p.sequence == x.tick
                    and type(p.timestamp_ns) is int and p.timestamp_ns == (x.tick+1)*4_000_000,
                    "invalid packet provenance or sequence")
            key = (p.source,p.sequence,p.timestamp_ns)
            require(key not in seen and p.sequence > last.get(p.source,-1), "duplicate/stale packet")
            seen.add(key); last[p.source] = p.sequence
            require(type(p.vector) is tuple and len(p.vector) == 2
                    and all(type(v) is float for v in p.vector)
                    and p.vector[0] in (-1.,1.) and p.vector[1] in (-2.,0.,2.),
                    "manufactured vector schema")
        c = counts[y.family]
        c["windows"] += len(lanes)
        if not lanes:
            empty += 1
        if y.family == "ambiguity":
            require(y.category == "AMBIGUOUS" and y.true_channel is None and y.challenge is None
                    and lanes == (0,1,2) and all(p.vector[1] == 0. for p in x.packets),
                    "ambiguity policy")
            c["ambiguous"] += 1
            observed[(x.episode,x.tick)] = tuple((p.channel,p.vector) for p in x.packets)
            label_by_case[(x.episode,x.tick)] = y.label
        else:
            require(type(y.true_channel) is int and y.true_channel in range(3)
                    and y.category == ("SUPPORTED" if y.true_channel in lanes else "UNAVAILABLE_TARGET"),
                    "target availability")
            c["supported" if y.category == "SUPPORTED" else "unavailable"] += 1
            for p in x.packets:
                require(p.vector[0] == (y.label if p.channel == y.true_channel else -y.label),
                        "target payload relation")
        if y.challenge is not None:
            require((y.family,y.challenge,y.tick) in (("glitch","GLITCH",3),("glitch","GLITCH",4),
                                                    ("switch","SWITCH",4),("switch","SWITCH",5)), "challenge")
            c["challenge"] += 1
    for k in range(3):
        for t in range(8):
            a,b=(f"ambiguity:{2*k}",t),(f"ambiguity:{2*k+1}",t)
            require(observed[a] == observed[b] and label_by_case[a] == -label_by_case[b],
                    "paired observations/labels")
    expected = {
        "stable":dict(supported=48, unavailable=0, ambiguous=0, windows=144, challenge=0),
        "glitch":dict(supported=48, unavailable=0, ambiguous=0, windows=144, challenge=12),
        "switch":dict(supported=48, unavailable=0, ambiguous=0, windows=144, challenge=12),
        "absence":dict(supported=36, unavailable=12, ambiguous=0, windows=96, challenge=0),
        "ambiguity":dict(supported=0, unavailable=0, ambiguous=48, windows=144, challenge=0),
    }
    require(counts == expected and empty == 6 and len(seen) == 672,"frozen denominators")
    return counts


def episode_inputs(inputs, episode):
    rows = tuple(x for x in inputs if x.episode == episode)
    require(len(rows)==8 and tuple(x.tick for x in rows)==tuple(range(8)), "episode inventory")
    return rows


def expected_clocks(episode_rows, next_tick):
    require(type(next_tick) is int and 0 <= next_tick <= 8, "tick boundary")
    return tuple(WINDOW_STEPS*sum(x.mask[i] for x in episode_rows[:next_tick]) for i in range(3))


@dataclass(frozen=True, slots=True)
class Cursor:
    """B-state capsule's outer episode/order binding; committed by caller."""
    episode: str
    arm: str
    session_id: str
    replica: str
    next_tick: int
    inputs_sha256: str
    prefix_sha256: str


def initial_cursor(episode_rows, arm, *, replica="primary"):
    require(arm in ARMS and len(episode_rows)==8 and replica in
            ("primary",)+tuple(f"timing:{i}" for i in range(TIMING_REPETITIONS)),"cursor initial binding")
    episode = episode_rows[0].episode
    require(all(x.episode==episode and x.tick==i for i,x in enumerate(episode_rows)),"cursor inventory")
    return Cursor(episode,arm,f"{arm}:{episode}:{replica}",replica,0,input_sha(episode_rows),input_sha(()))


def validate_cursor(cursor, episode_rows):
    require(type(cursor) is Cursor, "cursor type")
    original = initial_cursor(episode_rows,cursor.arm,replica=cursor.replica)
    n = cursor.next_tick
    require(type(n) is int and 0 <= n <= 8 and cursor == replace(
        original,next_tick=n,prefix_sha256=input_sha(episode_rows[:n])), "cursor order or prefix mismatch")


def next_cursor(cursor, episode_rows, case):
    validate_cursor(cursor,episode_rows)
    require(cursor.next_tick < 8 and type(case) is InputTick and case == episode_rows[cursor.next_tick],
            "unexpected next observation")
    n = cursor.next_tick+1
    return replace(cursor,next_tick=n,prefix_sha256=input_sha(episode_rows[:n]))


def readout_scalar(value):
    if value is None:
        return None
    require(type(value) is float and math.isfinite(value), "invalid fused scalar")
    return 1 if value > .2 else -1 if value < -.2 else None


_METRIC_CAPS = dict(correct=180,classified=180,glitch_correct=12,switch_correct=12,
                    stable_correct=48,unsupported_classified=60)


def decisions(metrics):
    """Apply only the frozen toy thresholds to complete aggregate counters.

    Does not execute the dataset or label predictions. 'unsupported' combines
    the 12 unavailable-target and 48 deliberately ambiguous cases.
    """
    require(type(metrics) is dict and set(metrics)==set(ARMS),"missing arm")
    for row in metrics.values():
        require(type(row) is dict and set(row)==set(_METRIC_CAPS)
                and all(type(row[k]) is int and 0 <= row[k] <= cap for k,cap in _METRIC_CAPS.items())
                and row["correct"] <= row["classified"]
                and row["glitch_correct"]+row["switch_correct"]+row["stable_correct"] <= row["correct"],
                "invalid metric counts")
    l,s,r,z,e=(metrics[a] for a in ARMS)
    history = (all(s["glitch_correct"] >= c["glitch_correct"]+2
                   and s["switch_correct"] >= c["switch_correct"]-1
                   and s["unsupported_classified"] <= c["unsupported_classified"] for c in (l,r))
               and s["stable_correct"] >= l["stable_correct"]-1
               and s["classified"] >= 171 and s["correct"] >= l["correct"])
    recurrence = (history and s["glitch_correct"] >= z["glitch_correct"]+2
                  and s["switch_correct"] >= z["switch_correct"]-1
                  and s["classified"] >= z["classified"] and s["correct"] >= z["correct"])
    ema = history and all(s[k] >= e[k] for k in ("glitch_correct","switch_correct","correct","classified"))
    return dict(toy_history_gate=history, toy_nonzero_recurrence_gate=recurrence,
                matched_ema_control_disadvantage=ema, default_promoted=False)


def metadata():
    inputs,targets = generate()
    counts = verify_cases(inputs,targets)
    require(input_sha(inputs)==INPUTS_SHA256 and target_sha(targets)==TARGETS_SHA256,
            "frozen input/target seal mismatch")
    return {"status":"UNEXECUTED","protocol_sha256":PROTOCOL_SHA256,
            "pin_amendment_sha256":PIN_AMENDMENT_SHA256,"inputs_sha256":input_sha(inputs),
            "targets_sha256":target_sha(targets),"families":counts,"arms":list(ARMS),
            "episodes":30,"scheduled_ticks_per_arm":240,"supported_per_arm":180,
            "unavailable_per_arm":12,"all_absent_per_arm":6,"ambiguous_per_arm":48,
            "valid_windows_per_b_arm":672,"native_steps_per_b_arm":2688,
            "neuron_updates_per_b_arm":5376,"timing_ticks_per_repetition":16,
            "timing_valid_windows_per_b_arm_per_repetition":40,
            "timing_repetitions":TIMING_REPETITIONS,"resume_episodes":list(RESUME_EPISODES),
            "interleave_episodes":list(INTERLEAVE_EPISODES),"timing_episodes":list(TIMING_EPISODES),
            "correctness_arm_cap_ns":ARM_CORRECTNESS_CAP_NS,"timing_arm_cap_ns":ARM_TIMING_CAP_NS,
            "total_cap_ns":TOTAL_CAP_NS,"actual_transfer_executed":False}
