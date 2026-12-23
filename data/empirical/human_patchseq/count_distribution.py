"""Training-only discrete spike-count distribution baselines.

This is a predictive evaluation tool, not a stochastic neuron mechanism.
Only train inputs/outcomes enter the forecast; heldout outcomes enter scores.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from numbers import Integral


def count(value):
    if isinstance(value,bool) or not isinstance(value,Integral) or value<0:
        raise ValueError("count must be a nonnegative integer")
    return int(value)


@dataclass(frozen=True)
class TrainingCount:
    level_key: int
    sweep_number: int
    observed_count: int
    fitted_count: int


@dataclass(frozen=True)
class Query:
    level_key: int
    sweep_number: int
    fitted_count: int


@dataclass(frozen=True)
class DiscreteForecast:
    support: tuple[int,...]
    weights: tuple[float,...]

    def __post_init__(self):
        if not self.support or len(self.support)!=len(self.weights):
            raise ValueError("malformed forecast")
        if tuple(sorted(set(self.support)))!=self.support:
            raise ValueError("support must be sorted and unique")
        for k in self.support:
            count(k)
        if any(w<=0 or not isfinite(w) for w in self.weights) or abs(sum(self.weights)-1)>1e-9:
            raise ValueError("invalid normalized distribution")

    @property
    def probability_spike(self):
        return min(1.,max(0.,sum(w for k,w in zip(self.support,self.weights) if k>0)))

    @property
    def mean(self):
        return sum(k*w for k,w in zip(self.support,self.weights))

    def crps(self, observed):
        """Weighted empirical CRPS: E|X-y| - 0.5 E|X-X'|."""
        y=count(observed)
        first=sum(w*abs(k-y) for k,w in zip(self.support,self.weights))
        # Sorted cumulative sum avoids quadratic pair expansion.
        cumulative_weight=cumulative_value=pair_term=0.
        for k,w in zip(self.support,self.weights):
            pair_term+=w*(k*cumulative_weight-cumulative_value)
            cumulative_weight+=w
            cumulative_value+=w*k
        return max(0.,first-pair_term)

    def brier(self,observed):
        return (self.probability_spike-float(count(observed)>0))**2

    def score(self,observed):
        return {"count_crps":self.crps(observed),"any_spike_brier":self.brier(observed),
                "mean_count_absolute_error":abs(self.mean-count(observed))}

    def as_dict(self):
        return {"counts":list(self.support),"weights":list(self.weights),"mean":self.mean,
                "probability_any_spike":self.probability_spike}


def distribution(samples):
    weights=defaultdict(float)
    for k,w in samples:
        if not isfinite(w) or w<=0:
            raise ValueError("invalid sample weight")
        weights[count(k)]+=w
    total=sum(weights.values())
    if not isfinite(total) or total<=0:
        raise ValueError("empty or invalid weighted support")
    support=tuple(sorted(weights))
    return DiscreteForecast(support,tuple(weights[k]/total for k in support))


def _level(value):
    if isinstance(value,bool) or not isinstance(value,Integral) or not 0<value<=250000:
        raise ValueError("invalid positive level key")
    return int(value)


@dataclass(frozen=True)
class CountCalibration:
    """Immutable fitted training records; no heldout outcome field."""
    groups: tuple[tuple[int,tuple[TrainingCount,...]],...]
    heldout_levels: tuple[int,...]
    training_sweep_ids: frozenset[int]

    def forecast(self,query):
        key=_level(query.level_key)
        fitted=count(query.fitted_count)
        if key not in self.heldout_levels or query.sweep_number in self.training_sweep_ids:
            raise ValueError("query is not a heldout observation")
        control=distribution([(fitted,1.)])
        residual=[]
        for _,rows in self.groups:
            weight=1/(len(self.groups)*len(rows))
            for row in rows:
                residual.append((max(0,fitted+row.observed_count-row.fitted_count),weight))
        nearest_distance=min(abs(k-key) for k,_ in self.groups)
        nearest=[rows for k,rows in self.groups if abs(k-key)==nearest_distance]
        empirical=[(row.observed_count,1/(len(nearest)*len(rows))) for rows in nearest for row in rows]
        return {"deterministic_adex":control,"training_residual_ensemble":distribution(residual),
                "nearest_training_command":distribution(empirical)}


def fit_calibration(records,*,train_levels,heldout_levels):
    train=set(_level(x) for x in train_levels)
    hold=set(_level(x) for x in heldout_levels)
    if not train or not hold or train&hold or len(train)<3:
        raise ValueError("invalid or insufficient disjoint command split")
    groups=defaultdict(list); seen=set()
    for row in records:
        key=_level(row.level_key)
        if key not in train or not isinstance(row.sweep_number,Integral) or isinstance(row.sweep_number,bool) or row.sweep_number<0 or row.sweep_number in seen:
            raise ValueError("heldout, invalid or duplicate training observation")
        seen.add(row.sweep_number)
        groups[key].append(TrainingCount(key,int(row.sweep_number),count(row.observed_count),count(row.fitted_count)))
    if set(groups)!=train:
        raise ValueError("missing locked training level")
    return CountCalibration(tuple((k,tuple(sorted(v,key=lambda r:r.sweep_number))) for k,v in sorted(groups.items())),
                            tuple(sorted(hold)),frozenset(seen))
