"""Offline H01 soma-layer coverage on vertex folds excluding the prior component.

Report only bounded aggregate structural observations. A soma label is not the
laminar location of a synapse, atlas region, or any physiological parameter.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

BASE_COMMIT = '82ece5473929d02eee1e6ec0b980a4bca775741b'
BASE_TREE = '8d3b54c12c5153162a07306403cab87912d529fe'
PROTOCOL_SHA = '202e641284f43e8ca321723b81f760ae8ba153eac48fe8859229c8c370e645e0'
AMENDMENT_SHA = 'c5ddf20e4c01b03a4e8a781a9beccc27ef0778fc0c50cbc7c5f77059bdb79673'
V1_SOURCE_SHA = '123a6c7bbf24d384b45d90464125b41e810eb3dff3a43006992f5297394b204c'
SOURCE_BLOBS = {
    'h01_unsigned_proof.py': 'a3717f90ad22f2b95611f7d6bdbe42cdc8d84056',
    'h01_two_shard.py': '1b19a4978837de6a18685d8d477cffecf46e56fa',
    'h01_soma_link_proof.py': 'e156e1347c0a8bd1d0ad3f2445b08774f3892481',
    'h01_network_reconciliation.py': '116949eba882f5e3fb05773e3f46163b4a06b46e',
    'h01_relationship_probe.py': '10f92ab5e55aef454018284d85f3e07fd888a513',
    'h01_annotation_identity.py': 'fe646d688f5dd911414d1464fd86fb884ce3ad24',
    'h01_annotation_type_crosscheck.py': 'e292adf4fcb794716dcac9d27d35f5f0e8e92c74',
}
AGGREGATES = {
    'h01_two_shard_summary.json': '8b2c070575e57b948614c673680771174bddd140510e831047a9f603460d2889',
    'h01_network_reconciliation_summary.json': 'c2949aa31de8f135d28248189c1d1c5665925912d41aee7c9f9d437f8c273555',
    'h01_anatomical_intake_summary.json': '5bd04238556917e75854fff8260d0054f976bc0d6e21b6cee9efb58e699459b0',
}
NAMES = frozenset(('PYRAMIDAL', 'INTERNEURON'))
ROMAN = ('I', 'II', 'III', 'IV', 'V', 'VI')
PATTERN = re.compile(r'(?:(?:LAYER|L)[ _-]*)?([1-6]|I{1,3}|IV|VI?)', re.I | re.ASCII)
N_NULL = 999


def verify_sources(base, protocol):
    """Check immutable Git source bytes modulo checkout line-ending conversion."""
    normalized = lambda p: p.read_text(encoding='utf-8').encode('utf-8')
    if hashlib.sha256(normalized(protocol)).hexdigest() != PROTOCOL_SHA:
        raise ValueError('preregistered protocol hash mismatch')
    for name, sha in SOURCE_BLOBS.items():
        data = normalized(base / name)
        if hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() != sha:
            raise ValueError('merged source hash mismatch: ' + name)
    seen = {}
    for name, sha in AGGREGATES.items():
        data = normalized(base.parent / 'empirical' / 'h01' / name)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError('merged aggregate hash mismatch: ' + name)
        seen[name] = json.loads(data)
    return seen


def source_layer(value):
    if not isinstance(value, str):
        return None
    m = PATTERN.fullmatch(value.strip())
    if not m:
        return None
    g = m[1].upper()
    return int(g) if g.isascii() and g.isdigit() else ROMAN.index(g) + 1


def fold(vertex):
    if type(vertex) is not int or not 0 < vertex < 2**63:
        raise ValueError('invalid vertex')
    return 'AB'[hashlib.sha256(f'h01-soma-layer-fold-v1:{vertex}'.encode('ascii')).digest()[0] & 1]


def named_edges(array, eligible):
    # Endpoint membership only. No layer or relationship-index evidence read here.
    endpoints = array[:, 2:4]
    keys = np.fromiter(eligible, dtype=np.int64, count=len(eligible))
    ok = (np.isin(endpoints[:, 0], keys) & np.isin(endpoints[:, 1], keys))
    return Counter((int(x), int(y)) for x, y in endpoints[ok])


def largest_components(edges):
    adjacent = defaultdict(set)
    for (u, v), count in edges.items():
        if type(count) is not int or count < 1:
            raise ValueError('invalid edge multiplicity')
        adjacent[u].add(v)
        adjacent[v].add(u)
    unvisited = set(adjacent)
    components = []
    while unvisited:
        v = unvisited.pop()
        stack, found = [v], {v}
        while stack:
            v = stack.pop()
            take = adjacent[v] & unvisited
            unvisited -= take
            found.update(take)
            stack.extend(take)
        components.append(found)
    components.sort(key=len, reverse=True)
    if not components:
        return []
    return [c for c in components if len(c) == len(components[0])]


def unique_largest(edges):
    maxima = largest_components(edges)
    if len(maxima) != 1:
        raise ValueError('no unique largest named component')
    return maxima[0]


def partition(edges, old, other_max=frozenset()):
    if old & other_max:
        raise ValueError('overlapping excluded components')
    arms = {k: Counter() for k in ('old_component', 'other_tied_maximum', 'cross_fold', 'A', 'B')}
    for (u, v), n in edges.items():
        if n < 1 or type(n) is not int:
            raise ValueError('invalid edge multiplicity')
        if u in old or v in old:
            key = 'old_component'
            if u in other_max or v in other_max:
                raise ValueError('distinct components share an edge')
        elif u in other_max or v in other_max:
            key = 'other_tied_maximum'
        else:
            fu, fv = fold(u), fold(v)
            key = fu if fu == fv else 'cross_fold'
        arms[key][u, v] = n
    if sum(map(len, arms.values())) != len(edges) or sum(m.total() for m in arms.values()) != edges.total():
        raise ValueError('partition lost directions or annotations')
    arms_vertices = [{v for uv in arms[k] for v in uv} for k in ('A', 'B')]
    if arms_vertices[0] & arms_vertices[1] or any(xs & (old | other_max) for xs in arms_vertices):
        raise ValueError('prior or other arm vertices leaked')
    return arms


def counts(edges):
    return {'directed_segment_pairs': len(edges), 'site_pair_records': edges.total(),
            'participating_segments': len({v for uv in edges for v in uv})}


def permuted_layers(layers, types, arm, index):
    """Permute *vertex* labels within source morphology; unknowns do not move."""
    groups = defaultdict(list)
    result = dict(layers)
    for v, layer in layers.items():
        if layer is not None:
            groups[types[v]].append(v)
    for vs in groups.values():
        ordered = sorted(vs, key=lambda v: (hashlib.sha256(f'h01-soma-layer-null-v1:{arm}:{index}:{v}'.encode('ascii')).digest(), v))
        vals = sorted(layers[v] for v in vs)
        result.update(zip(ordered, vals, strict=True))
    return result


def contrast(edges, layers, types, arm):
    eligible = [(u, v) for u, v in edges if u != v and layers[u] is not None and layers[v] is not None]
    score = lambda data: sum(data[u] == data[v] for u, v in eligible)
    observed = score(layers)
    base = {'eligible_nonself_fully_labeled_directions': len(eligible), 'same_soma_layer_directions': observed,
            'nonself_directions_excluded_unknown': sum(u != v for u, v in edges) - len(eligible),
            'self_directions_excluded': sum(u == v for u, v in edges)}
    occupied = {l for l in layers.values() if l is not None}
    if len(eligible) < 20 or len(occupied) < 2:
        return dict(base, status='insufficient', reason='small_or_single_layer', positive=False)
    null = [score(permuted_layers(layers, types, arm, i)) for i in range(N_NULL)]
    out = dict(base, permutations=N_NULL, null_sum=sum(null), null_mean=sum(null) / N_NULL,
               null_min=min(null), null_max=max(null))
    if min(null) == max(null):
        return dict(out, status='insufficient', reason='constant_null', positive=False)
    tail = sum(x >= observed for x in null)
    return dict(out, status='scored', null_ge_observed=tail, upper_tail_p=(1+tail)/(1+N_NULL),
                positive=(observed*N_NULL > sum(null) and (1+tail)*40 <= 1+N_NULL))


def summarize_fold(edges, matched, arm):
    vertices = {v for uv in edges for v in uv}
    types = {v: matched[v][1] for v in vertices}
    if any(t not in NAMES for t in types.values()):
        raise ValueError('not an eligible source morphology')
    layers = {v: source_layer(matched[v][2]) for v in vertices}
    m = [[0]*6 for _ in range(6)]; w = [[0]*6 for _ in range(6)]
    categories = ('both_known', 'pre_only_known', 'post_only_known', 'neither_known')
    statuses = {k: {'directions': 0, 'records': 0} for k in categories}
    for (u, v), n in edges.items():
        a, b = layers[u], layers[v]
        if a and b:
            name = 'both_known'
            m[a-1][b-1] += 1; w[a-1][b-1] += n
        else:
            name = 'pre_only_known' if a else 'post_only_known' if b else 'neither_known'
        statuses[name]['directions'] += 1; statuses[name]['records'] += n
    if (sum(x['directions'] for x in statuses.values()) != len(edges)
            or sum(x['records'] for x in statuses.values()) != edges.total()
            or sum(map(sum, m)) != statuses['both_known']['directions']
            or sum(map(sum, w)) != statuses['both_known']['records']):
        raise ValueError('layer aggregation not conserved')
    layer_counts = Counter(layers.values()); class_counts = Counter(types.values())
    return {**counts(edges), 'segments_by_named_morphology': {t: class_counts[t] for t in sorted(NAMES)},
        'segments_by_source_soma_layer_L1_to_L6': [layer_counts[i] for i in range(1, 7)],
        'segments_without_single_source_soma_layer': layer_counts[None], 'layer_coverage': statuses,
        'directions_matrix_pre_rows_post_columns_L1_to_L6': m,
        'records_matrix_pre_rows_post_columns_L1_to_L6': w,
        'secondary_null': contrast(edges, layers, types, arm)}


def reconcile_prior(edges, previous_vertices, previous_pairs):
    old = unique_largest(edges)
    if old != set(previous_vertices) or len(old) != len(previous_vertices):
        raise ValueError('independent prior component mismatch')
    from_previous = Counter({(previous_vertices[i], previous_vertices[j]): n for (i, j), n in previous_pairs.items()})
    incident = Counter({uv: n for uv, n in edges.items() if uv[0] in old or uv[1] in old})
    if from_previous != incident:
        raise ValueError('independent prior directions/multiplicity mismatch')
    return old


def corrected_prior(edges, previous_vertices, previous_pairs, private_receipt, *, max_size=15):
    if not private_receipt.is_file() or private_receipt.stat().st_size > 16_384:
        raise ValueError('missing/oversized historical selection receipt')
    def check_keys(pairs):
        if len(pairs) != len(dict(pairs)):
            raise ValueError('duplicate historical receipt key')
        return dict(pairs)
    receipt = json.loads(private_receipt.read_text(encoding='utf-8'), object_pairs_hook=check_keys)
    if not isinstance(receipt, dict) or set(receipt) != {'vertices','prior_edges'}:
        raise ValueError('invalid historical receipt shape')
    vs, pairs = receipt['vertices'], receipt['prior_edges']
    if (not isinstance(vs, list) or len(vs) != max_size or any(type(v) is not int or not 0 < v < 2**63 for v in vs)
            or len(set(vs)) != len(vs) or vs != previous_vertices or vs != sorted(vs)):
        raise ValueError('historical receipt vertex mismatch')
    if not isinstance(pairs, list) or len(pairs) != len(previous_pairs):
        raise ValueError('historical receipt directions mismatch')
    for row in pairs:
        if (not isinstance(row, list) or len(row) != 3 or any(type(i) is not int for i in row)
                or not (0 <= row[0] < max_size and 0 <= row[1] < max_size and row[2] > 0)):
            raise ValueError('invalid historical direction tuple')
    if {tuple(row) for row in pairs} != {(i,j,n) for (i,j),n in previous_pairs.items()}:
        raise ValueError('historical receipt directed identity/multiplicity mismatch')
    maxima = largest_components(edges)
    if len(maxima) != 2 or any(len(c) != max_size for c in maxima):
        raise ValueError('prescore amendment requires two equally maximal components')
    old, other = sorted(maxima, key=min)
    if set(previous_vertices) != old:
        raise ValueError('old maximum disagrees with exact independent tie break')
    from_previous = Counter({(vs[i],vs[j]):n for (i,j),n in previous_pairs.items()})
    incident = Counter({uv:n for uv,n in edges.items() if uv[0] in old or uv[1] in old})
    if from_previous != incident:
        raise ValueError('independent prior direction/multiplicity mismatch')
    return old, other


def run(first, second, somas, protocol, previous_selection):
    from data.microconnectome import h01_network_reconciliation as rec
    from data.microconnectome import h01_two_shard as tw
    from data.microconnectome import h01_soma_link_proof as so

    earlier = verify_sources(Path(tw.__file__).parent, protocol)
    amendment = protocol.with_name('H01_DISJOINT_SOMA_LAYER_AMENDMENT.md')
    if hashlib.sha256(amendment.read_text(encoding='utf-8').encode()).hexdigest() != AMENDMENT_SHA:
        raise ValueError('preregistered amendment hash mismatch')
    anchor = earlier['h01_two_shard_summary.json']
    previous = earlier['h01_network_reconciliation_summary.json']['relationship']
    typed = earlier['h01_anatomical_intake_summary.json']['qualification']
    if typed['model_promotion'] or typed['runtime_activated'] or typed['complete_network']:
        raise ValueError('unexpected previous scope')
    arrays, meta = zip(*(tw.read_sites(p, pin) for p, pin in zip((first, second), tw.PINS, strict=True)), strict=True)
    if list(meta) != anchor['annotations']:
        raise ValueError('raw source missingness / record mismatch')
    matched, soma_stats = so.load_somas(somas)
    named = {v for v, (_, t, _) in matched.items() if t in NAMES}
    shard_edges = [named_edges(arr, named) for arr in arrays]
    total = shard_edges[0] + shard_edges[1]
    for name, e in zip(('first','second','union'), [*shard_edges,total], strict=True):
        s = anchor['evidence'][name]
        if counts(e) != {'directed_segment_pairs': s['named_directed_pairs'], 'site_pair_records': s['named_multiplicity'],
                         'participating_segments': s['named_participating']}:
            raise ValueError('independent named endpoint count mismatch: ' + name)
    overlap = len(shard_edges[0].keys() & shard_edges[1].keys())
    if (overlap != 7 or counts(total) != {'directed_segment_pairs': 1067, 'site_pair_records': 1085, 'participating_segments': 1786}):
        raise ValueError('frozen source union changed')
    # The unmodified selector checks positive site identities and zero within- and cross-shard duplicate site pairs.
    vertices, raw_pairs = rec.select_component(*arrays, matched)
    old, other_max = corrected_prior(total, vertices, raw_pairs, previous_selection)
    if (len(old), len(raw_pairs)) != (previous['selected_segments'], previous['prior_directed_pairs']) or (len(old),len(raw_pairs)) != (15,14):
        raise ValueError('frozen prior counts changed')
    arms = partition(total, old, other_max)
    results = {k: summarize_fold(arms[k], matched, k) for k in ('A','B')}
    return {
        'kind': 'h01_disjoint_soma_layer_intake_v2', 'base_commit': BASE_COMMIT, 'base_tree': BASE_TREE,
        'protocol_sha256': PROTOCOL_SHA, 'prescore_amendment_sha256': AMENDMENT_SHA,
        'v1_gate': {'status':'stopped_before_layer_scoring','reason':'largest_weak_component_not_unique',
                    'v1_implementation_sha256':V1_SOURCE_SHA,'largest_segments_per_component':15,'tied_maxima':2},
        'merged_source_git_blobs': SOURCE_BLOBS,
        'aggregate_anchors_sha256': AGGREGATES,
        'sources': {'provider':'H01 public release, Google Research and Lichtman Laboratory (Harvard University)',
                    'license':'CC BY 4.0','source_page':'https://h01-release.storage.googleapis.com/data.html',
                    'soma_release': {'url':so.SOMA_URL,'generation':so.SOMA_GENERATION,'sha256':so.SOMA_SHA,'size':so.SOMA_SIZE,
                                     'rows':soma_stats['rows'],'equal_unique_representatives':soma_stats['equal_unique_representatives']},
                    'synapse_export_shards': list(tw.PINS)},
        'source_endpoint_qc': list(meta), 'unique_raw_site_pair_records_checked': sum(len(a) for a in arrays),
        'duplicate_raw_site_pairs': 0, 'overlapping_named_directions_between_shards':overlap,
        'named_raw_union': counts(total), 'old_component_excluded': counts(arms['old_component']),
        'previous_component_unavailable_ordered_pairs_not_reconciled': previous['unavailable_ordered_pairs'],
        'previous_component_discrepant_raw_pairs_not_reconciled': previous['prior_pairs_not_recovered_despite_available_index'],
        'other_tied_maximum_excluded': counts(arms['other_tied_maximum']),
        'all_excluded_vertex_overlap_in_folds': 0, 'historical_raw_selection_receipt_matched':True,
        'cross_fold_excluded': counts(arms['cross_fold']), 'folds':results,
        'between_fold_vertex_overlap': 0, 'previous_vertex_overlap_in_folds': 0,
        'same_layer_contrast_supported_in_both_within_sample_folds': all(x['secondary_null']['positive'] for x in results.values()),
        'qualification': {'scope':'raw-export directed segment pairs joined to source soma layer; counts are not densities',
            'raw_site_pairs_independently_matched_in_relationship_indexes_for_this_study': 0,
            'old_aggregate_promoted':False,'atlas_region_assigned':False,'synapse_layer_assigned':False,
            'physiological_sign_weight_or_delay_assigned':False,'independent_specimen_replication':False,
            'complete_cell_identity_established':False,'runtime_activated':False,'model_promotion':False}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('first', 'second', 'somas', 'previous-selection', 'output'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--protocol', type=Path, default=Path(__file__).resolve().parents[2] / 'docs/H01_DISJOINT_SOMA_LAYER_PROTOCOL.md')
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('refuse overwrite')
    report = run(a.first, a.second, a.somas, a.protocol, a.previous_selection)
    with a.output.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
