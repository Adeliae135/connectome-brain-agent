"""Checked private target-major layout and boundary adapter for CUDA learning.

No allocation of a cloud resource, kernel modification, or default selection.
The tensor/layout implementation can also be validated on a CPU fixture.
"""
from dataclasses import dataclass
from typing import NamedTuple

import torch

from evaluation.native_cuda_target_major_learning_plan import (
    MAX_INDEX, BLOCK, SOURCE_BITS, ADAPTER_NAME, extra_reserve_bytes,
    worst_extra_reserve_bytes, additional_admission,
)


class Canonical(NamedTuple):
    source: torch.Tensor
    target: torch.Tensor
    delay: torch.Tensor
    inhibitory: torch.Tensor
    original: torch.Tensor
    ptr: torch.Tensor
    degree: torch.Tensor
    key: torch.Tensor
    rows: torch.Tensor
    present: torch.Tensor
    bptr: torch.Tensor
    brows: torch.Tensor


class Private(NamedTuple):
    order: torch.Tensor
    inverse: torch.Tensor
    source: torch.Tensor
    target: torch.Tensor
    delay: torch.Tensor
    inhibitory: torch.Tensor
    original: torch.Tensor
    rows: torch.Tensor
    brows: torch.Tensor


def require(ok, message):
    if not ok:
        raise ValueError(message)


def exact(a, b):
    """Compare tensor bits for FP32, including signed zero."""
    if (not torch.is_tensor(a) or not torch.is_tensor(b)
            or a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
            or not a.is_contiguous() or not b.is_contiguous()):
        return False
    if a.dtype == torch.float32:
        return bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))
    return bool(torch.equal(a, b))


def checked_tensor(x, shape, dtype, device, label):
    require(torch.is_tensor(x) and tuple(x.shape) == tuple(shape)
            and x.dtype == dtype and x.device == device and x.is_contiguous(),
            "invalid target-major " + label)


def checked_shapes(c, n, d, device):
    require(isinstance(c, Canonical), "expected canonical layout")
    require(type(n) is int and 0 < n <= 1 << SOURCE_BITS
            and type(d) is int and 1 <= d <= 1024, "invalid bounded native dimensions")
    require(torch.is_tensor(c.source) and c.source.ndim == 1, "invalid canonical source")
    e = c.source.numel()
    require(torch.is_tensor(c.rows) and c.rows.ndim == 1, "invalid canonical rows")
    slots = c.rows.numel()
    extra_reserve_bytes(n, e, slots)
    for name in ("source", "target", "delay"):
        checked_tensor(getattr(c, name), (e,), torch.int64, device, name)
    checked_tensor(c.inhibitory, (e,), torch.bool, device, "inhibitory")
    checked_tensor(c.original, (e,), torch.float32, device, "original")
    checked_tensor(c.ptr, ((n+BLOCK-1)//BLOCK+1,), torch.int32, device, "ptr")
    checked_tensor(c.degree, (n,), torch.int32, device, "degree")
    checked_tensor(c.key, (slots,), torch.int32, device, "key")
    checked_tensor(c.rows, (slots,), torch.int32, device, "rows")
    checked_tensor(c.present, (2*d,), torch.bool, device, "present")
    checked_tensor(c.bptr, (n+1,), torch.int32, device, "budget ptr")
    checked_tensor(c.brows, (e,), torch.int32, device, "budget rows")
    return e, slots


def all_between(x, lo, hi):
    if not x.numel():
        return True
    return bool((x >= lo).all() and (x <= hi).all())


def check_canonical_cpu(c, n, d):
    """Independently verify original stable SELL/budget traversal on CPU.

    No indexing/scatter with source IDs, target IDs, offsets or row IDs until
    their domain and shape have been checked. Verify padding independently.
    """
    device = torch.device("cpu")
    e, slots = checked_shapes(c, n, d, device)
    require(all_between(c.source, 0, n-1) and all_between(c.target, 0, n-1)
            and all_between(c.delay, 1, d) and all_between(c.rows, -1, max(-1, e-1))
            and all_between(c.brows, 0, max(0, e-1))
            and bool(torch.isfinite(c.original).all())
            and bool((c.original >= 0).all()), "invalid canonical edge domain")
    # The canonical graph domain has been checked before bincount.
    lengths = torch.bincount(c.target, minlength=n)
    require(exact(lengths.to(torch.int32), c.degree), "canonical degree mismatch")
    budget_ptr = torch.cat((torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)))
    require(exact(budget_ptr.to(torch.int32), c.bptr), "canonical budget ptr mismatch")
    order = torch.argsort(c.target, stable=True)
    require(exact(order.to(torch.int32), c.brows), "canonical stable budget order mismatch")
    # Reconstruct original padded SELL pointers from checked target lengths,
    # not from potentially corrupted supplied pointer contents.
    blocks = (n+BLOCK-1)//BLOCK
    padded = torch.zeros(blocks*BLOCK, dtype=torch.int64)
    padded[:n] = lengths
    ptr = torch.cat((torch.zeros(1, dtype=torch.int64),
                     padded.reshape(-1, BLOCK).amax(1).cumsum(0)*BLOCK))
    require(int(ptr[-1]) < MAX_INDEX and slots == max(1, int(ptr[-1]))
            and exact(ptr.to(torch.int32), c.ptr), "canonical SELL ptr mismatch")
    group = (c.delay-1)*2 + c.inhibitory.to(torch.int64)
    present = torch.bincount(group, minlength=2*d) > 0
    require(exact(present, c.present), "canonical group-presence mismatch")
    live = c.rows >= 0
    require(int(live.sum()) == e and bool((c.key[~live] == 0).all()),
            "canonical SELL padding/live-row mismatch")
    if e:
        project = torch.argsort(c.target*(2*d)+group, stable=True)
        post = c.target.index_select(0, project)
        rank = torch.arange(e, dtype=torch.int64) - budget_ptr.index_select(0, post)
        addresses = ptr.index_select(0, post//BLOCK) + rank*BLOCK + post%BLOCK
        require(all_between(addresses, 0, slots-1), "invalid derived SELL addresses")
        require(exact(c.rows.index_select(0, addresses), project.to(torch.int32)),
                "canonical stable SELL row order mismatch")
        expected_key = (group.index_select(0, project) << SOURCE_BITS) | c.source.index_select(0, project)
        require(all_between(expected_key, 0, MAX_INDEX)
                and exact(c.key.index_select(0, addresses), expected_key.to(torch.int32)),
                "canonical SELL metadata mismatch")
    return order


def clone_fields(record):
    return type(record)(*(x.detach().clone(memory_format=torch.contiguous_format) for x in record))


@dataclass
class CheckedTargetMajorLayout:
    """Own independent snapshots and private fields.

    Construction checks canonical CPU copies before private gathers.
    Every native call rechecks all canonical and private guards, map domains,
    inverse, stable order and decoded remapped rows before dynamic gathers.
    """
    n: int
    d: int
    device: torch.device
    canonical_guard: Canonical
    private: Private
    private_guard: Private

    @classmethod
    def build(cls, c, n, d):
        require(torch.is_tensor(c.source), "invalid canonical source")
        device = c.source.device
        e, slots = checked_shapes(c, n, d, device)
        cpu = Canonical(*(x.detach().cpu().contiguous() for x in c))
        order_cpu = check_canonical_cpu(cpu, n, d)
        order = order_cpu.to(device=device, dtype=torch.int64).contiguous()
        # The order came from a validated stable argsort; nevertheless
        # verify domain and exact bijection before the scatter.
        require(all_between(order, 0, max(0, e-1)), "order outside edge domain")
        sequence = torch.arange(e, device=device, dtype=torch.int64)
        require(exact(torch.sort(order).values, sequence), "order not bijective")
        inverse = torch.empty_like(order)
        if e:
            inverse.scatter_(0, order, sequence)
        rows = c.rows.clone()
        live = rows >= 0
        rows[live] = inverse.index_select(0, rows[live].to(torch.int64)).to(torch.int32)
        brows = inverse.index_select(0, c.brows.to(torch.int64)).to(torch.int32)
        p = Private(order, inverse,
                    c.source.index_select(0, order), c.target.index_select(0, order),
                    c.delay.index_select(0, order), c.inhibitory.index_select(0, order),
                    c.original.index_select(0, order), rows.contiguous(), brows.contiguous())
        obj = cls(n, d, device, clone_fields(c), p, clone_fields(p))
        obj.verify_before_gather(c)
        return obj

    def verify_before_gather(self, c):
        e, slots = checked_shapes(c, self.n, self.d, self.device)
        # Canonical live inputs must still match the independently verified
        # snapshot before any per-edge gather. Keep original guard values.
        require(all(exact(x, g) for x, g in zip(c, self.canonical_guard, strict=True)),
                "target-major canonical layout changed")
        p = self.private
        require(isinstance(p, Private), "target-major private layout changed")
        require(all(exact(x, g) for x, g in zip(p, self.private_guard, strict=True)),
                "target-major private guard changed")
        for name in ("order", "inverse", "source", "target", "delay"):
            checked_tensor(getattr(p, name), (e,), torch.int64, self.device, name)
        checked_tensor(p.original, (e,), torch.float32, self.device, "private original")
        checked_tensor(p.inhibitory, (e,), torch.bool, self.device, "private inhibitory")
        checked_tensor(p.rows, (slots,), torch.int32, self.device, "private SELL rows")
        checked_tensor(p.brows, (e,), torch.int32, self.device, "private budget rows")
        # The trusted snapshots enforce original structural proof. Explicit
        # live range checks additionally refuse out-of-domain metadata before
        # any index_select/scatter, even if multiple arrays were corrupted.
        for data in (c, p):
            require(all_between(data.source, 0, self.n-1)
                    and all_between(data.target, 0, self.n-1)
                    and all_between(data.delay, 1, self.d)
                    and bool(torch.isfinite(data.original).all())
                    and bool((data.original >= 0).all()),
                    "edge metadata outside live canonical domain")
        require(all_between(c.ptr, 0, slots) and all_between(c.degree, 0, e)
                and all_between(c.bptr, 0, e) and all_between(c.key, 0, MAX_INDEX)
                and int(c.ptr[0]) == 0 and int(c.bptr[0]) == 0
                and int(c.bptr[-1]) == e and int(c.ptr[-1]) == (slots if e else 0)
                and bool((c.ptr[1:] >= c.ptr[:-1]).all())
                and bool((c.bptr[1:] >= c.bptr[:-1]).all()),
                "invalid live pointer/key domain")
        require(all_between(p.order, 0, max(0, e-1))
                and all_between(p.inverse, 0, max(0, e-1))
                and all_between(c.rows, -1, max(-1, e-1))
                and all_between(p.rows, -1, max(-1, e-1))
                and all_between(c.brows, 0, max(0, e-1))
                and all_between(p.brows, 0, max(0, e-1)),
                "invalid map/row domain before gather")
        ids = torch.arange(e, dtype=torch.int64, device=self.device)
        require(exact(p.order.index_select(0, p.inverse), ids)
                and exact(p.inverse.index_select(0, p.order), ids)
                and exact(p.order, c.brows.to(torch.int64)), "map inverse or stable order mismatch")
        for name in ("source", "target", "delay", "inhibitory", "original"):
            require(exact(getattr(p, name), getattr(c, name).index_select(0, p.order)),
                    "private field mapping mismatch: " + name)
        if e > 1:
            require(bool((p.target[1:] >= p.target[:-1]).all())
                    and bool(((p.target[1:] != p.target[:-1]) |
                              (p.order[1:] > p.order[:-1])).all()), "unstable target order")
        live = c.rows >= 0
        require(exact(live.contiguous(), (p.rows >= 0).contiguous())
                and int(live.sum()) == e
                and exact(p.order.index_select(0, p.rows[live].to(torch.int64)),
                          c.rows[live].to(torch.int64))
                and exact(p.brows, ids.to(torch.int32))
                and exact(p.order.index_select(0, p.brows.to(torch.int64)),
                          c.brows.to(torch.int64)),
                "private traversal changed original summand order")
        return e

    def adjacent_target_counts(self):
        """Logical adjacency proxy, not device memory transaction counts."""
        c = self.canonical_guard.target
        p = self.private.target
        self.verify_before_gather(self.canonical_guard)
        if c.numel() < 2:
            return dict(canonical_equal=0, private_equal=0, adjacent_pairs=0)
        return dict(canonical_equal=int((c[1:] == c[:-1]).sum()),
                    private_equal=int((p[1:] == p[:-1]).sum()),
                    adjacent_pairs=c.numel()-1)


class NativeTargetMajorCall:
    """Private synchronous guard and permutation adapter around original ABI.

    No new native extension, arithmetic, dispatch or data-type conversion
    of learning state. The parent kernel wrapper passes private clones.
    """
    adapter_name = ADAPTER_NAME

    def __init__(self, original_module, checked_layout):
        self._original = original_module
        self._layout = checked_layout

    @property
    def __name__(self):
        return self._original.__name__

    def native_learning_chunk(self, state, drive, params, pe, pi, spikes, trace,
                              arrival, post, weights, history, eligibility,
                              original, source, target, delay, inhibitory,
                              ptr, degree, key, rows, present, bptr, brows,
                              reward, valid_neuron, valid_edge, modes, start,
                              substeps, budget_enabled, constants):
        c = Canonical(source, target, delay, inhibitory, original, ptr, degree,
                      key, rows, present, bptr, brows)
        e = self._layout.verify_before_gather(c)
        device = self._layout.device
        require(bool(modes) and all(type(m) is int and m in (0, 1, 2) for m in modes)
                and all((m != 0) == (modes[0] != 0) for m in modes)
                and (not budget_enabled or modes[0] != 0), "invalid learning modes before gather")
        reward_mode = modes[0] != 0
        checked_tensor(arrival, (1, e), torch.float32, device, "arrival")
        checked_tensor(weights, (1, e), torch.float32, device, "weights")
        checked_tensor(eligibility, (1, e) if reward_mode else (0,),
                       torch.float32, device, "eligibility")
        checked_tensor(valid_edge, (e,), torch.bool, device, "edge validity")
        # All original caller learning tensors are private clones. No hidden
        # aliasing among mutable edge tensors is admitted by this adapter.
        mutable = [arrival, weights, valid_edge] + ([eligibility] if reward_mode else [])
        require(len({x.untyped_storage().data_ptr() for x in mutable if x.numel()}) ==
                sum(bool(x.numel()) for x in mutable), "mutable edge tensor alias")
        p = self._layout.private
        ar = arrival.index_select(1, p.order)
        w = weights.index_select(1, p.order)
        el = eligibility.index_select(1, p.order) if reward_mode else eligibility
        ve = valid_edge.index_select(0, p.order)
        self._original.native_learning_chunk(
            state, drive, params, pe, pi, spikes, trace, ar, post, w, history,
            el, p.original, p.source, p.target, p.delay, p.inhibitory,
            ptr, degree, key, p.rows, present, bptr, p.brows, reward,
            valid_neuron, ve, modes, start, substeps, budget_enabled, constants)
        # Exact canonical copies into the same wrapper-owned tensors. A native
        # error propagates before copyback, as does any restore failure.
        arrival.copy_(ar.index_select(1, p.inverse))
        weights.copy_(w.index_select(1, p.inverse))
        if reward_mode:
            eligibility.copy_(el.index_select(1, p.inverse))
        valid_edge.copy_(ve.index_select(0, p.inverse))
