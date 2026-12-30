"""Opt-in CPU checkpoint boundary for exact page frames, never a runtime default."""
from __future__ import annotations
from hashlib import sha1
from pathlib import Path
import numpy as np
import torch
from evaluation import page_bitmap_weight_storage as page
from scripts import procedural_checkpoint_bridge as bridge
from scripts import adaptive_checkpoint_boundary_probe as prior

KEY='weights_page_bitmap_v1'
ROOT=Path(__file__).resolve().parents[1]
SOURCE_BLOBS={
    'evaluation/page_bitmap_weight_storage.py':'3ac9540d4adcba46d52675a29fcd9f7546f8dd10',
    'scripts/adaptive_checkpoint_boundary_probe.py':'2c7ff4eb4e589cffd3243fc71b1a27cb44c0bf98',
    'scripts/procedural_checkpoint_bridge.py':'3955750cd641716b5d35617e313f338b4ab270a8',
    'scripts/procedural_connectivity_proof.py':'4ed87c7163a0d342b087e2f433b02b7ce8269646',
    'core/state/brain_state.py':'daad017e904e8d639baf3877da8beafcd471f0e2',
}

def verify_source_blobs(root=ROOT):
    for path,expected in SOURCE_BLOBS.items():
        raw=(root/path).read_bytes()
        if sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()!=expected:
            raise RuntimeError('page checkpoint source pin drift: '+path)
    prior.verify_source_blobs(root,actual=True)

def _slots(spec,batch,step):
    if type(spec) is not bridge.Spec or type(batch) is not int or batch<1:
        raise ValueError('invalid page checkpoint layout')
    bridge._int(step,0,2**63-1)
    slots=spec.n*spec.fanout*batch
    if not 1<=slots<=page.MAX_SLOTS:
        raise ValueError('page checkpoint slot bound')
    return slots

def _slot_bytes(slots):
    if type(slots) is not int or not 1<=slots<=page.MAX_SLOTS:
        raise ValueError('invalid slot bound')
    return 4*slots

def pack_named_budget(slots):
    # Explicitly named buffer accounting, not total process RAM.
    w=_slot_bytes(slots);rmax=page.HEADER.size+page.DIGEST+w
    return 3*w+2*rmax

def unpack_named_budget(slots,frame_bytes):
    w=_slot_bytes(slots);a=page.packed_accounting(w,frame_bytes)
    return max(a['decoder_named_backings']+frame_bytes,4*w+2*frame_bytes)

def _admit(required,limit):
    if type(limit) is not int or limit<0:raise ValueError('invalid named buffer budget')
    if required>limit:raise MemoryError('insufficient declared named weight buffer budget')

def _tensor(value,dtype,shape=None):
    if (type(value) is not torch.Tensor or value.device.type!='cpu'
            or value.layout!=torch.strided or value.dtype!=dtype
            or value.requires_grad or not value.is_contiguous()
            or value.is_conj() or value.is_neg()
            or (shape is not None and tuple(value.shape)!=shape)):
        raise ValueError('unsupported checkpoint tensor dtype, shape, device or layout')
    return value

def _project_page_sections(sections):
    """Temporary shallow validation projection; never persist or invoke V1 decoder."""
    if type(sections) is not dict:raise ValueError('invalid checkpoint sections')
    circuit=sections.get(bridge.CIRCUIT)
    if type(circuit) is not dict:raise ValueError('invalid circuit')
    plastic=circuit.get('plasticity')
    if type(plastic) is not dict:raise ValueError('invalid learner')
    if KEY not in plastic or 'weights_nS' in plastic or bridge.KEY in plastic:
        raise ValueError('missing or ambiguous page weights')
    projected=dict(sections);inner=dict(circuit);part=dict(plastic)
    part[bridge.KEY]=part.pop(KEY);inner['plasticity']=part;projected[bridge.CIRCUIT]=inner
    return circuit,plastic,projected

def _report(base,raw,changed,required):
    return dict(page_mode='paged' if page.HEADER.unpack_from(raw)[1]==page.PAGED else 'flat',
                changed_bit_count=changed,required_named_weight_buffer_bytes=required,
                **page.packed_accounting(len(base),len(raw)))

def pack_sections(sections,spec,engine_fingerprint,batch,arrays,step,*,packed_limit_bytes):
    slots=_slots(spec,batch,step);required=pack_named_budget(slots);_admit(required,packed_limit_bytes)
    binding=bridge.verify_binding(spec,engine_fingerprint,batch,arrays)
    circuit,plastic=bridge._section_parts(sections,binding,step)
    if KEY in plastic:raise ValueError('ambiguous page weights')
    weight=_tensor(plastic['weights_nS'],torch.float32,binding.shape).numpy()
    changed=bridge.encode_weights(weight,binding,step)['changed_count']
    base=prior.immutable_base(binding);values=bridge._le32(weight).ravel().tobytes()
    if len(base)!=4*slots or page.measure_page(base,values)!=changed:
        raise AssertionError('original/page changed count disagrees')
    raw=page.encode(base,values,prior.namespace(binding),step)
    payload=torch.from_numpy(np.frombuffer(raw,dtype=np.uint8).copy())
    packed=bridge._replace_only(sections,circuit,plastic,'weights_nS',KEY,payload)
    return packed,_report(base,raw,changed,required)

def unpack_sections(sections,spec,engine_fingerprint,batch,arrays,step,*,packed_limit_bytes):
    slots=_slots(spec,batch,step);circuit,plastic,projected=_project_page_sections(sections)
    payload=_tensor(plastic[KEY],torch.uint8)
    if payload.ndim!=1 or payload.storage_offset()!=0 or payload.untyped_storage().nbytes()!=payload.numel():
        raise ValueError('noncanonical frame tensor backing')
    required=unpack_named_budget(slots,payload.numel());_admit(required,packed_limit_bytes)
    binding=bridge.verify_binding(spec,engine_fingerprint,batch,arrays)
    bridge._section_parts(projected,binding,step,restore=True)
    raw=payload.numpy().tobytes();base=prior.immutable_base(binding)
    values=page.decode(base,raw,prior.namespace(binding),step)
    weight=bridge._array_from_bits(np.frombuffer(values,dtype='<u4'),binding.shape)
    changed=bridge.encode_weights(weight,binding,step)['changed_count']
    if len(base)!=4*slots or page.measure_page(base,values)!=changed:
        raise AssertionError('page/original changed count disagrees')
    canonical=bridge._replace_only(sections,circuit,plastic,KEY,'weights_nS',torch.from_numpy(weight.copy()))
    bridge._section_parts(canonical,binding,step)
    return canonical,_report(base,raw,changed,required)
