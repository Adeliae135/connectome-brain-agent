"""Fabricated-only numerical and boundary tests. No task or human data."""
from dataclasses import replace
from hashlib import sha256
import math

import pytest
import torch

from core.dynamics.neuromodulator_field import (
    ALL_CHANNELS, BASE_CHANNELS, NO_CHANNEL, SOURCE_KIND, MAX_STEP,
    ChannelParameters, ChannelProjection, FieldConfig, FieldDrive, FieldEdge,
    FieldState, LearningSignalPolicy, ParameterSource,
    advance_field, initial_field, propose_learning_signal, restore_field, snapshot_field,
)


def source(label="fixture"):
    return ParameterSource(SOURCE_KIND, label, sha256(label.encode("ascii")).hexdigest())


def config(*, with_no=False, clearance=0., spread=.25, edges=None, dt=1.):
    names = ALL_CHANNELS if with_no else BASE_CHANNELS
    channels = tuple(ChannelParameters(n, "production" if n == NO_CHANNEL else "release",
                     clearance, spread, 10., 20., source(n)) for n in names)
    if edges is None:
        edges = (FieldEdge(0, 1, 1.), FieldEdge(1, 2, 1.))
    return FieldConfig(("site-a", "site-b", "site-c"), dt, channels, edges, source("geometry"))


def zeros(*shape):
    return torch.zeros(shape, dtype=torch.float64, device="cpu")


def drive(c, s, release=None, no=None):
    b, _, n = s.concentration_nM.shape
    if release is None:
        release = zeros(b, 4, n)
    if len(c.channels) == 5 and no is None:
        no = zeros(b, n)
    return FieldDrive(c.fingerprint(), s.step, release, no, source("drive"), "input-step")


def assert_close(actual, expected, *, atol=1e-13):
    torch.testing.assert_close(actual, torch.as_tensor(expected, dtype=torch.float64),
                               rtol=1e-13, atol=atol)


def projection(c, *, site="site-a", coefficients=None, references=None, scales=None):
    n = len(c.channels)
    coefficients = coefficients if coefficients is not None else (0.,) * n
    references = references if references is not None else (0.,) * n
    scales = scales if scales is not None else (1.,) * n
    terms = tuple(ChannelProjection(p.name, r, s, k)
                  for p, r, s, k in zip(c.channels, references, scales, coefficients))
    return LearningSignalPolicy(c.fingerprint(), site, terms, source("policy"))


def test_exact_zero_genesis_and_quiet_all_channels():
    c = config(with_no=True)
    s = initial_field(c, 2)
    assert s.step == 0 and s.config_sha256 == c.fingerprint()
    assert s.concentration_nM.shape == (2, 5, 3)
    assert not s.concentration_nM.requires_grad
    r = advance_field(c, s, drive(c, s))
    assert r.state.step == 1 and r.report.step_before == 0 and r.report.step_after == 1
    assert not r.state.concentration_nM.any()
    for value in (r.report.before_sum_nM, r.report.input_sum_nM,
                  r.report.clearance_loss_sum_nM, r.report.after_clearance_sum_nM,
                  r.report.after_spread_sum_nM, r.report.spread_residual_sum_nM):
        assert value.shape == (2, 5) and not value.any()


@pytest.mark.parametrize("channel", range(4))
def test_independent_release_channels_and_one_hop_spread(channel):
    c = config(with_no=True)
    s = initial_field(c, 1)
    release = zeros(1, 4, 3)
    release[0, channel, 0] = 8.
    r = advance_field(c, s, drive(c, s, release))
    expected = zeros(1, 5, 3)
    expected[0, channel] = torch.tensor([6., 2., 0.], dtype=torch.float64)
    assert torch.equal(r.state.concentration_nM, expected)
    assert torch.equal(r.report.input_sum_nM, expected.sum(2))
    assert not r.report.clearance_loss_sum_nM.any()
    assert not r.report.spread_residual_sum_nM.any()
    # Synchronous step: site 2 receives nothing until the next step.
    next_step = advance_field(c, r.state, drive(c, r.state))
    assert_close(next_step.state.concentration_nM[0, channel], [5., 2.5, .5])
    assert_close(next_step.report.after_spread_sum_nM, expected.sum(2))


def test_NO_production_is_distinct_and_optional():
    c = config(with_no=True)
    s = initial_field(c, 2)
    production = zeros(2, 3)
    production[1, 1] = 4.
    r = advance_field(c, s, drive(c, s, no=production))
    expected = zeros(2, 5, 3)
    expected[1, 4] = torch.tensor([1., 2., 1.], dtype=torch.float64)
    assert torch.equal(r.state.concentration_nM, expected)
    assert r.report.drive_source == source("drive")
    assert r.report.drive_id == "input-step"
    c4 = config()
    s4 = initial_field(c4, 1)
    with pytest.raises(ValueError, match="NO production requires"):
        advance_field(c4, s4, drive(c4, s4, no=zeros(1, 3)))
    missing = replace(drive(c, s), no_production_nM=None)
    with pytest.raises(ValueError, match="no_production_nM"):
        advance_field(c, s, missing)


def test_exact_clearance_before_spread_and_concentration_balance():
    c = config(clearance=math.log(2.))
    s = initial_field(c, 1)
    release = zeros(1, 4, 3)
    release[0, 1, 0] = 8.
    r = advance_field(c, s, drive(c, s, release))
    assert_close(r.state.concentration_nM[0, 1], [3., 1., 0.])
    assert_close(r.report.input_sum_nM[0], [0., 8., 0., 0.])
    assert_close(r.report.clearance_loss_sum_nM[0], [0., 4., 0., 0.])
    assert_close(r.report.after_clearance_sum_nM[0], [0., 4., 0., 0.])
    assert_close(r.report.after_spread_sum_nM, r.report.after_clearance_sum_nM)
    assert_close(r.report.spread_residual_sum_nM, zeros(1, 4))
    n = advance_field(c, r.state, drive(c, r.state))
    assert_close(n.report.after_spread_sum_nM[0], [0., 2., 0., 0.])


def test_per_channel_clearance_spread_and_locality():
    c = config(edges=(FieldEdge(0, 1, 1.),), with_no=True)
    channels = (
        replace(c.channels[0], clearance_per_ms=math.log(2.), spread_per_ms=0.),
        replace(c.channels[1], spread_per_ms=.5),
        replace(c.channels[2], spread_per_ms=.125),
        replace(c.channels[3], clearance_per_ms=math.log(4.), spread_per_ms=0.),
        replace(c.channels[4], spread_per_ms=1.),
    )
    c = replace(c, channels=channels)
    s = initial_field(c, 1)
    release = zeros(1, 4, 3)
    release[:, :, 0] = 8.
    no = zeros(1, 3); no[:, 0] = 8.
    r = advance_field(c, s, drive(c, s, release, no))
    assert_close(r.state.concentration_nM[0],
                 [[4., 0., 0.], [4., 4., 0.], [7., 1., 0.], [2., 0., 0.], [0., 8., 0.]])


def test_equal_volume_uniform_field_and_batch_isolation():
    c = config(spread=.5)
    s = initial_field(c, 2)
    release = zeros(2, 4, 3); release[0, 3] = 3.
    r = advance_field(c, s, drive(c, s, release))
    assert torch.equal(r.state.concentration_nM, release)
    assert not r.state.concentration_nM[1].any()
    assert not r.report.spread_residual_sum_nM.any()


def test_continuation_snapshot_ownership_and_deterministic_restore():
    c = config(with_no=True)
    s = initial_field(c, 1)
    release = zeros(1, 4, 3); release[0, 0, 0] = 4.
    no = zeros(1, 3); no[0, 2] = 2.
    original_release = release.clone(); original_no = no.clone()
    r = advance_field(c, s, drive(c, s, release, no))
    assert torch.equal(release, original_release) and torch.equal(no, original_no)
    assert not s.concentration_nM.any()
    snapshot = snapshot_field(c, r.state)
    restored = restore_field(c, snapshot)
    assert restored.step == r.state.step
    assert torch.equal(restored.concentration_nM, r.state.concentration_nM)
    assert snapshot["concentration_nM"].data_ptr() != r.state.concentration_nM.data_ptr()
    assert restored.concentration_nM.data_ptr() != snapshot["concentration_nM"].data_ptr()
    left = advance_field(c, r.state, drive(c, r.state))
    right = advance_field(c, restored, drive(c, restored))
    assert torch.equal(left.state.concentration_nM, right.state.concentration_nM)
    snapshot["concentration_nM"].fill_(17.)
    release.fill_(7.); no.fill_(7.)
    left.report.after_spread_sum_nM.fill_(19.)
    assert torch.equal(restored.concentration_nM, r.state.concentration_nM)
    assert torch.equal(left.state.concentration_nM, right.state.concentration_nM)


def test_single_site_and_no_edges_clearance():
    c = replace(config(clearance=math.log(2.), edges=()), site_ids=("isolated",))
    s = initial_field(c, 1)
    release = zeros(1, 4, 1); release[0, 3, 0] = 6.
    r = advance_field(c, s, drive(c, s, release))
    assert_close(r.state.concentration_nM[0, 3], [3.])
    assert not r.report.spread_residual_sum_nM.any()


@pytest.mark.parametrize("bad", (
    (FieldEdge(0, 0, 1.),),
    (FieldEdge(1, 0, 1.),),
    (FieldEdge(0, 3, 1.),),
    (FieldEdge(0, 1, 1.), FieldEdge(0, 1, .5)),
    (FieldEdge(1, 2, .5), FieldEdge(0, 1, .5)),
    (FieldEdge(0, 1, 0.),),
    (FieldEdge(0, 1, float("nan")),),
))
def test_bad_edges_rejected(bad):
    with pytest.raises(ValueError, match="exchange edges"):
        config(edges=bad).fingerprint()


def test_unstable_sum_and_single_exchange_rejected():
    with pytest.raises(ValueError, match="unstable total exchange"):
        config(spread=.6).fingerprint()
    with pytest.raises(ValueError, match="unstable exchange fraction"):
        config(spread=1.01).fingerprint()


@pytest.mark.parametrize("bad_dt", (0., -1., float("nan"), float("inf"), True, 1001.))
def test_bad_dt_rejected(bad_dt):
    with pytest.raises(ValueError, match="dt_ms"):
        config(dt=bad_dt).fingerprint()


def test_source_channel_and_config_schema_rejection():
    c = config()
    first = c.channels[0]
    for bad in (
        replace(c, channels=c.channels[1:] + c.channels[:1]),
        replace(c, channels=(replace(first, input_kind="production"),) + c.channels[1:]),
        replace(c, channels=(replace(first, clearance_per_ms=-1.),) + c.channels[1:]),
        replace(c, channels=(replace(first, max_input_nM=21.),) + c.channels[1:]),
        replace(c, channels=(replace(first, source=ParameterSource(
            "MEASURED_HUMAN", "fixture", "a"*64)),) + c.channels[1:]),
        replace(c, site_ids=("same", "same", "other")),
        replace(c, source=replace(c.source, source_sha256="invalid")),
    ):
        with pytest.raises(ValueError):
            bad.fingerprint()
    assert c.fingerprint() != replace(c, source=source("other")).fingerprint()
    assert c.fingerprint() != replace(c, channels=(replace(first, source=source("other")),)
                                     + c.channels[1:]).fingerprint()


@pytest.mark.parametrize("value,mode", (
    (-1., "negative"), (float("nan"), "nonfinite"),
    (float("inf"), "nonfinite"), (11., "release-cap"),
))
def test_invalid_release_is_atomic(value, mode):
    c = config()
    s = initial_field(c, 1)
    release = zeros(1, 4, 3); release[0, 1, 0] = value
    d = drive(c, s, release)
    with pytest.raises(ValueError, match="nonnegative" if mode != "release-cap" else "increment cap"):
        advance_field(c, s, d)
    assert s.step == 0 and not s.concentration_nM.any()


def test_drive_shape_dtype_grad_config_and_clock():
    c = config()
    s = initial_field(c, 1)
    d = drive(c, s)
    for release in (zeros(1, 3, 4), zeros(1, 4, 3).float(),
                    zeros(1, 3, 4).transpose(1, 2), zeros(1, 4, 3).requires_grad_()):
        with pytest.raises(ValueError, match="CPU FP64 contiguous"):
            advance_field(c, s, replace(d, release_nM=release))
    for bad in (replace(d, config_sha256="0"*64), replace(d, step=1),
                replace(d, step=True), replace(d, drive_id=""), replace(d, source=None)):
        with pytest.raises(ValueError, match="drive binding"):
            advance_field(c, s, bad)
    assert not s.concentration_nM.any()


def test_post_input_cap_and_state_checkpoint_refusals():
    c = config(edges=())
    s = initial_field(c, 1)
    saved = snapshot_field(c, s)
    saved["concentration_nM"][0, 0, 0] = 19.
    restore = restore_field(c, saved)
    release = zeros(1, 4, 3); release[0, 0, 0] = 2.
    with pytest.raises(ValueError, match="post-input concentration cap"):
        advance_field(c, restore, drive(c, restore, release))
    assert restore.concentration_nM[0, 0, 0].item() == 19.
    corrupted = snapshot_field(c, s); corrupted["concentration_nM"][0, 0, 0] = 21.
    with pytest.raises(ValueError, match="state concentration cap"):
        restore_field(c, corrupted)
    for bad in (dict(saved, schema="other"), dict(saved, extra=1),
                dict(saved, step=True), dict(saved, config_sha256="0"*64)):
        with pytest.raises(ValueError):
            restore_field(c, bad)
    with pytest.raises(ValueError, match="configuration/clock"):
        restore_field(replace(c, source=source("different-config")), saved)
    max_state = FieldState(c.fingerprint(), MAX_STEP, s.concentration_nM)
    with pytest.raises(ValueError, match="clock overflow"):
        advance_field(c, max_state, drive(c, max_state))


def test_explicit_policy_positive_negative_and_ignored_channels():
    c = config(with_no=True, edges=())
    s = initial_field(c, 2)
    release = zeros(2, 4, 3)
    release[0, 0, 0] = 4.  # DA term positive only because explicit policy
    release[0, 1, 0] = 1.  # ACh negative term only by explicit policy
    release[0, 2, 0] = 9.  # ignored NE
    release[1, 1, 0] = 8.
    release[1, 3, 1] = 9.  # different location, not site-a
    no = zeros(2, 3); no[0, 0] = 9.
    r = advance_field(c, s, drive(c, s, release, no))
    p = projection(c, coefficients=(.5, -.25, 0., 0., 0.),
                   references=(0., 0., 0., 0., 0.), scales=(2., 2., 1., 1., 1.))
    q = propose_learning_signal(c, r.state, p)
    assert q.config_sha256 == c.fingerprint() and q.policy_sha256 == p.fingerprint(c)
    assert q.site_id == "site-a" and q.state_step == 1
    assert q.proposed_modulator.dtype == torch.float32
    assert q.proposed_modulator.device.type == "cpu" and q.proposed_modulator.shape == (2,)
    assert torch.equal(q.proposed_modulator, torch.tensor([.375, -.25], dtype=torch.float32))
    # Same concentration with separately explicit opposite sign: no inherent DA reward.
    reverse = replace(p, projections=tuple(replace(t, coefficient=-t.coefficient)
                                           for t in p.projections))
    rev = propose_learning_signal(c, r.state, reverse)
    assert torch.equal(rev.proposed_modulator, -q.proposed_modulator)
    zero = propose_learning_signal(c, r.state, projection(c))
    assert not zero.proposed_modulator.any()
    q.proposed_modulator.fill_(.75)
    assert torch.equal(propose_learning_signal(c, r.state, p).proposed_modulator,
                       torch.tensor([.375, -.25], dtype=torch.float32))
    assert torch.equal(r.state.concentration_nM[:, :4], release)


def test_reference_sign_and_explicit_local_site():
    c = config(edges=())
    s = initial_field(c, 1)
    release = zeros(1, 4, 3); release[0, 3, 1] = 8.
    r = advance_field(c, s, drive(c, s, release))
    p = projection(c, site="site-b", coefficients=(0., 0., 0., 1.),
                   references=(0., 0., 0., 4.), scales=(1., 1., 1., 2.))
    assert propose_learning_signal(c, r.state, p).proposed_modulator.item() == 1.
    assert propose_learning_signal(c, r.state, replace(p, site_id="site-a")
                                   ).proposed_modulator.item() == -1.


def test_policy_fail_closed_without_intrinsic_molecule_meaning():
    c = config()
    s = initial_field(c, 1)
    p = projection(c)
    first = p.projections[0]
    for bad in (replace(p, config_sha256="0"*64), replace(p, site_id="missing"),
                replace(p, projections=p.projections[:-1]),
                replace(p, projections=(replace(first, scale_nM=0.),) + p.projections[1:]),
                replace(p, projections=(replace(first, scale_nM=1e-300),) + p.projections[1:]),
                replace(p, projections=(replace(first, coefficient=float("nan")),) + p.projections[1:]),
                replace(p, projections=(replace(first, channel="serotonin"),) + p.projections[1:]),
                projection(c, coefficients=(.6, -.6, 0., 0.)),
                replace(p, source=replace(p.source, kind="MEASURED_HUMAN"))):
        with pytest.raises(ValueError):
            propose_learning_signal(c, s, bad)
    with pytest.raises(ValueError, match="caller projection policy"):
        propose_learning_signal(c, s, None)
    assert not s.concentration_nM.any()


def test_summed_concentration_balance_stays_nonnegative_across_many_quiet_steps():
    c = config(clearance=.013, spread=.333, with_no=True, dt=.25)
    s = initial_field(c, 2)
    release = zeros(2, 4, 3); release[0, :, 0] = 5.; release[1, :, 2] = 7.
    production = zeros(2, 3); production[:, 1] = 3.
    r = advance_field(c, s, drive(c, s, release, production))
    start = r.state.concentration_nM.sum(2).clone()
    current = r.state
    for _ in range(40):
        current = advance_field(c, current, drive(c, current)).state
        assert bool((current.concentration_nM >= 0.).all())
    expected = start * math.exp(-40 * .25 * .013)
    assert_close(current.concentration_nM.sum(2), expected)


class EqualImpostor:
    """Non-string with an equal hash and equality, never valid identity metadata."""
    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return self.value == other

    def __hash__(self):
        return hash(self.value)


class StringSubclass(str):
    """String-like equality is not the exact accepted metadata type."""


@pytest.mark.parametrize("wrap", (EqualImpostor, StringSubclass))
def test_v2_exact_digest_types_at_state_drive_and_restore_boundaries(wrap):
    c = config()
    s = initial_field(c, 1)
    d = drive(c, s)
    saved = snapshot_field(c, s)
    bad_hash = wrap(c.fingerprint())
    assert bad_hash == c.fingerprint()
    impostor_state = replace(s, config_sha256=bad_hash)
    for action in (lambda: snapshot_field(c, impostor_state),
                   lambda: advance_field(c, impostor_state, d),
                   lambda: restore_field(c, dict(saved, config_sha256=bad_hash))):
        with pytest.raises(ValueError, match="configuration/clock"):
            action()
    with pytest.raises(ValueError, match="drive binding"):
        advance_field(c, s, replace(d, config_sha256=bad_hash))
    assert s.step == 0 and not s.concentration_nM.any()


@pytest.mark.parametrize("wrap", (EqualImpostor, StringSubclass))
def test_v2_exact_checkpoint_schema_and_key_types(wrap):
    c = config()
    s = initial_field(c, 1)
    saved = snapshot_field(c, s)
    bad_schema = dict(saved, schema=wrap(saved["schema"]))
    bad_key = {wrap(k) if k == "schema" else k: v for k, v in saved.items()}
    assert bad_schema["schema"] == saved["schema"] and set(bad_key) == set(saved)
    for bad in (bad_schema, bad_key):
        with pytest.raises(ValueError, match="exact field checkpoint section"):
            restore_field(c, bad)
    assert torch.equal(restore_field(c, saved).concentration_nM, s.concentration_nM)


@pytest.mark.parametrize("wrap", (EqualImpostor, StringSubclass))
def test_v2_exact_projection_identity_types(wrap):
    c = config()
    s = initial_field(c, 1)
    p = projection(c)
    for bad in (replace(p, config_sha256=wrap(p.config_sha256)),
                replace(p, site_id=wrap(p.site_id))):
        with pytest.raises(ValueError, match="explicit local fabricated projection policy"):
            propose_learning_signal(c, s, bad)
    first = replace(p.projections[0], channel=wrap(p.projections[0].channel))
    with pytest.raises(ValueError, match="explicit per-channel projection"):
        propose_learning_signal(c, s, replace(p, projections=(first,) + p.projections[1:]))
    assert not propose_learning_signal(c, s, p).proposed_modulator.any()
