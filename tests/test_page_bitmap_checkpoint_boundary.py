import hashlib,struct,tempfile,unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from core.brain_state import BrainStateManager,BrainStateSnapshot,BrainStateIntegrityError
from evaluation import page_bitmap_checkpoint_boundary as a
from evaluation import page_bitmap_weight_storage as p
from scripts import procedural_checkpoint_bridge as b
from scripts import adaptive_checkpoint_boundary_probe as prior
STEP=5;FP='a'*64;META={'scope':'fabricated_page_checkpoint'};VERSION='page-checkpoint-boundary-proof-v1'
def to_np(x):return x.detach().numpy() if torch.is_tensor(x) else x
def from_np(x):return torch.from_numpy(x.copy())
def tensors(x):
    if type(x) is np.ndarray:return from_np(x)
    if type(x) is dict:return {k:tensors(v) for k,v in x.items()}
    if type(x) is list:return [tensors(v) for v in x]
    return x
def fixture(spec,changed,batch=1):
    arrays=b.generated_arrays(spec);binding=b.verify_binding(spec,FP,batch,arrays)
    bits=np.broadcast_to(b._le32(arrays[4]),binding.shape).ravel().copy()
    eligible=np.flatnonzero(~np.broadcast_to(arrays[2],binding.shape).ravel())
    if not 0<=changed<=len(eligible):raise ValueError('fixture occupancy')
    for j,i in enumerate(eligible[:changed]):bits[i]=0x80000000 if j%2==0 else 0x3f800000
    values=b._array_from_bits(bits,binding.shape)
    return tensors(b.fixture_sections(binding,values,step=STEP,three=True)),(spec,FP,batch,arrays,STEP),binding
def plastic(s):return s[b.CIRCUIT]['plasticity']
def slots(ctx):return ctx[0].n*ctx[0].fanout*ctx[2]
def packed(s,ctx):return a.pack_sections(s,*ctx,packed_limit_bytes=a.pack_named_budget(slots(ctx)))
def restored(s,ctx):return a.unpack_sections(s,*ctx,packed_limit_bytes=a.unpack_named_budget(slots(ctx),plastic(s)[a.KEY].numel()))
def manager_roundtrip(s):
    with tempfile.TemporaryDirectory(prefix='page-frame-proof-') as directory:
        manager=BrainStateManager(Path(directory));snapshot=BrainStateSnapshot(sections=s,logical_step=STEP,model_version=VERSION,metadata=META);manifest=manager.save(snapshot);loaded=manager.load(map_location='cpu')
        if (loaded.logical_step!=STEP or loaded.model_version!=VERSION or loaded.metadata!=META or loaded.created_at!=snapshot.created_at or manifest.payload_bytes<=0):raise AssertionError('checkpoint envelope mismatch')
        b.assert_tree_exact(s,dict(loaded.sections),to_np)
        return dict(loaded.sections),manifest.payload_bytes
def frame_tensor(raw):return from_np(np.frombuffer(raw,dtype=np.uint8))
def resign(raw):
    head=bytes(raw[:-p.DIGEST]);return head+hashlib.sha256(head).digest()
class PageCheckpointFixtures(unittest.TestCase):
    def test_source_pins(self):a.verify_source_blobs()
    def test_manager_roundtrip_all_modes(self):
        for spec,m,want_outer,want_first in [
            (b.Spec(257,256,16,7),0,p.PAGED,p.SPARSE),
            (b.Spec(257,256,16,7),1,p.PAGED,p.SPARSE),
            (b.Spec(257,256,16,7),2048,p.PAGED,p.BITMAP),
            (b.Spec(257,256,16,7),4096,p.PAGED,p.DENSE),
            (b.Spec(33,32,1,7),32,p.FLAT,None)]:
            with self.subTest(spec=spec,m=m):
                s,ctx,binding=fixture(spec,m);original=deepcopy(s);q,enc=packed(s,ctx);raw=plastic(q)[a.KEY].numpy().tobytes()
                self.assertEqual(p.HEADER.unpack_from(raw)[1],want_outer)
                if want_first is not None:
                    off=p.HEADER.size+4*(p.pages(slots(ctx))+1);self.assertEqual(p.PAGE_HEADER.unpack_from(raw,off)[0],want_first)
                self.assertEqual(enc['changed_bit_count'],m);self.assertEqual(enc['immutable_cold'],4*slots(ctx)+len(raw));self.assertNotIn('weights_nS',plastic(q));self.assertNotIn(b.KEY,plastic(q))
                canonical,bc=manager_roundtrip(s);v1=b.pack_sections(s,binding,STEP,to_np,from_np);old,bo=manager_roundtrip(v1);loaded,bp=manager_roundtrip(q);got,dec=restored(loaded,ctx)
                self.assertEqual(enc['changed_bit_count'],dec['changed_bit_count']);b.assert_tree_exact(original,s,to_np);b.assert_tree_exact(original,canonical,to_np);b.assert_tree_exact(original,b.unpack_sections(old,binding,STEP,to_np,from_np),to_np);b.assert_tree_exact(original,got,to_np);self.assertTrue(min(bc,bo,bp)>0)
                print('fabricated',slots(ctx),m,len(raw),bc,bo,bp);before=deepcopy(loaded);plastic(got)['weights_nS'][0,0]=1.25;plastic(got)['arrival_trace'][0,0]=7.;b.assert_tree_exact(loaded,before,to_np);b.assert_tree_exact(s,original,to_np)
    def test_budget_before_graph(self):
        s,ctx,_=fixture(b.Spec(13,9,3,7),2);need=a.pack_named_budget(slots(ctx))
        with patch.object(b,'verify_binding',side_effect=AssertionError('premature graph')):
            with self.assertRaises(MemoryError):a.pack_sections(s,*ctx,packed_limit_bytes=need-1)
        q,_=packed(s,ctx);before=deepcopy(q);need=a.unpack_named_budget(slots(ctx),plastic(q)[a.KEY].numel())
        with patch.object(b,'verify_binding',side_effect=AssertionError('premature graph')):
            with self.assertRaises(MemoryError):a.unpack_sections(q,*ctx,packed_limit_bytes=need-1)
        b.assert_tree_exact(q,before,to_np)
    def test_ambiguous_shape_backing_and_binding(self):
        s,ctx,_=fixture(b.Spec(13,9,3,7),2);q,_=packed(s,ctx);raw=plastic(q)[a.KEY]
        for k in ('weights_nS',b.KEY):
            bad=deepcopy(q);plastic(bad)[k]=raw.clone()
            with self.assertRaises(ValueError):restored(bad,ctx)
        bad=deepcopy(s);plastic(bad)[a.KEY]=raw.clone()
        with self.assertRaises(ValueError):packed(bad,ctx)
        for invalid in (raw.to(torch.int32),raw.reshape(1,-1),torch.cat((raw,raw))[:raw.numel()],torch.stack((raw,raw),dim=1).reshape(-1)[::2]):
            bad=deepcopy(q);plastic(bad)[a.KEY]=invalid
            with self.assertRaises(ValueError):restored(bad,ctx)
        with self.assertRaises(ValueError):restored(q,(*ctx[:-1],STEP+1))
        arrays=list(ctx[3]);arrays[3]=arrays[3].copy();arrays[3][0]=(int(arrays[3][0])%4)+1
        with self.assertRaises(ValueError):restored(q,(ctx[0],ctx[1],ctx[2],arrays,STEP))
    def test_rehashed_inner_and_outer_corruption(self):
        s,ctx,_=fixture(b.Spec(13,9,3,7),2);q,_=packed(s,ctx);before=deepcopy(q);raw=bytearray(plastic(q)[a.KEY].numpy().tobytes());off=p.HEADER.size+8+p.PAGE_HEADER.size;p.U16.pack_into(raw,off+6,p.U16.unpack_from(raw,off)[0]);bad=deepcopy(q);plastic(bad)[a.KEY]=frame_tensor(resign(raw));loaded,_=manager_roundtrip(bad)
        with self.assertRaises(ValueError):restored(loaded,ctx)
        with tempfile.TemporaryDirectory(prefix='page-frame-corruption-') as directory:
            manager=BrainStateManager(Path(directory));manifest=manager.save(BrainStateSnapshot(sections=q,logical_step=STEP,model_version=VERSION,metadata=META));path=Path(directory)/manifest.payload_file;raw=bytearray(path.read_bytes());raw[-1]^=1;path.write_bytes(raw)
            with self.assertRaises(BrainStateIntegrityError):manager.load(map_location='cpu')
        b.assert_tree_exact(q,before,to_np)
    def test_original_weight_domain(self):
        s,ctx,binding=fixture(b.Spec(13,9,3,7),2);q,_=packed(s,ctx);base=prior.immutable_base(binding);inh=int(np.flatnonzero(ctx[3][2])[0])
        for index,word in [(0,0x7fc00001),(0,0xbf800000),(0,0x40400000),(inh,0x3f800000)]:
            values=bytearray(base);struct.pack_into('<I',values,index*4,word);raw=p.encode(base,bytes(values),prior.namespace(binding),STEP);bad=deepcopy(q);plastic(bad)[a.KEY]=frame_tensor(raw)
            with self.assertRaises(ValueError):restored(bad,ctx)
        raw=p.encode(base,base,b'x'*32,STEP);bad=deepcopy(q);plastic(bad)[a.KEY]=frame_tensor(raw)
        with self.assertRaises(ValueError):restored(bad,ctx)
if __name__=='__main__':unittest.main()
