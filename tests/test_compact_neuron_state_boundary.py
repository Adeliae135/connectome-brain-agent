"""Tiny synthetic raw-word tests. No actual engine/Torch/GPU."""
import hashlib
import json
import struct
import unittest

from evaluation.compact_neuron_state_boundary import (
    NeuronBinding, pack_pair, unpack_pair, FIELD_NAMES, PREFIX, _wire,
    SPARSE, DENSE, MAX_CODEC_SLOTS,
)

CAP = 2**24
STEP = 17


def words(a):
    return b"".join(struct.pack("<I",v) for v in a)


def make_binding(n=4, batches=1, page=4):
    return NeuronBinding(tuple(f"fixture-{i}" for i in range(n)), "f"*64,
                         batches, page, words([0xC2800000+i for i in range(n)]), words([0]*n))


def pack(b, v, w, cap=CAP):
    return pack_pair(b, logical_step=STEP, voltage_mV=v, adaptation_pA=w, packed_coexistence_cap=cap)


def restore(raw, b, cap=CAP):
    return unpack_pair(raw, b, expected_logical_step=STEP, packed_coexistence_cap=cap)


def split(raw):
    magic,n=PREFIX.unpack(raw[:PREFIX.size])
    h=json.loads(raw[PREFIX.size:PREFIX.size+n])
    cursor=PREFIX.size+n
    payloads=[]
    for f in h["fields"]:
        payloads.append(raw[cursor:cursor+f["bytes"]])
        cursor+=f["bytes"]
    assert cursor==len(raw)-32
    return h,payloads


def rewire(h,payloads):
    for f,p in zip(h["fields"],payloads,strict=True):
        f["sha256"]=hashlib.sha256(p).hexdigest()
        f["bytes"]=len(p)
    return _wire(h,payloads)


class ExactBoundedCodec(unittest.TestCase):
    def test_independent_order_signed_zero_and_subnormal(self):
        b=make_binding(9,2,4)
        v=words([0,0x80000000,1,0x80000001,0x7f7fffff,0xff7fffff]+[0x3f800000]*12)
        w=words([0x80000000,1,0x80000001]+[0]*15)
        original=(v,w,b.initial_voltage,b.initial_adaptation)
        raw,stats=pack(b,v,w)
        got=restore(raw,b)
        self.assertEqual((got["voltage_mV"],got["adaptation_pA"]),original[:2])
        self.assertEqual((v,w,b.initial_voltage,b.initial_adaptation),original)
        self.assertEqual([x["mode"] for x in stats["fields"]],[DENSE,SPARSE])
        self.assertEqual(raw,pack(b,v,w)[0])
        self.assertEqual(stats["wire_bytes"],len(raw))

    def test_tie_dense_and_base_reversion(self):
        b=make_binding()
        v=b.initial_voltage
        w=words([0x80000000,0,0,0]) # numerically zero, bitwise override
        raw,s=pack(b,v,w)
        self.assertEqual([x["mode"] for x in s["fields"]],[SPARSE,DENSE])
        self.assertEqual(s["fields"][1]["bytes"],16) # strict tie with 8 directory + 8 record
        self.assertEqual(s["fields"][1]["count"],1)
        self.assertEqual(restore(raw,b)["adaptation_pA"],w)
        raw2,s2=pack(b,v,b.initial_adaptation)
        self.assertEqual([x["mode"] for x in s2["fields"]],[SPARSE,SPARSE])
        self.assertEqual([x["count"] for x in s2["fields"]],[0,0])

    def test_dense_fallback_both_and_tiny_tail(self):
        b=make_binding(7,2,4)
        v=words(range(14))
        w=words(range(1,15))
        raw,s=pack(b,v,w)
        self.assertEqual([x["mode"] for x in s["fields"]],[DENSE,DENSE])
        self.assertEqual(s["packed_payload_bytes"],len(v)+len(w))
        self.assertEqual(restore(raw,b),dict(zip(FIELD_NAMES,(v,w))))

    def test_binding_identity_shape_and_time_mismatch(self):
        b=make_binding()
        raw,_=pack(b,b.initial_voltage,b.initial_adaptation)
        for wrong in (
            NeuronBinding(tuple(reversed(b.neuron_ids)),b.config_fingerprint,1,4,b.initial_voltage,b.initial_adaptation),
            NeuronBinding(b.neuron_ids,"e"*64,1,4,b.initial_voltage,b.initial_adaptation),
            NeuronBinding(b.neuron_ids,b.config_fingerprint,1,2,b.initial_voltage,b.initial_adaptation),
            NeuronBinding(b.neuron_ids,b.config_fingerprint,1,4,words([0]*4),b.initial_adaptation),
            NeuronBinding(b.neuron_ids,b.config_fingerprint,2,4,b.initial_voltage,b.initial_adaptation),
        ):
            with self.assertRaises(ValueError):
                restore(raw,wrong)
        with self.assertRaises(ValueError):
            unpack_pair(raw,b,expected_logical_step=STEP+1,packed_coexistence_cap=CAP)

    def test_nonfinite_wrong_length_and_binding_adaptation(self):
        b=make_binding()
        for q in (0x7f800000,0xff800000,0x7fc00001):
            with self.assertRaises(ValueError):
                pack(b,words([q]*4),b.initial_adaptation)
        with self.assertRaises(ValueError):
            pack(b,b.initial_voltage[:-1],b.initial_adaptation)
        with self.assertRaises(ValueError):
            NeuronBinding(b.neuron_ids,b.config_fingerprint,1,4,b.initial_voltage,words([0x80000000]*4))
        with self.assertRaises(ValueError):
            NeuronBinding(b.neuron_ids,b.config_fingerprint,MAX_CODEC_SLOTS,4,b.initial_voltage,b.initial_adaptation)

    def test_checksum_trailing_noncanonical_and_bad_types(self):
        b=make_binding()
        raw,_=pack(b,b.initial_voltage,b.initial_adaptation)
        with self.assertRaises(ValueError):
            restore(raw[:-1]+bytes([raw[-1]^1]),b)
        with self.assertRaises(ValueError):
            restore(raw+b"extra",b)
        for key,value in (("shape",[True,4]),("logical_step",True),("dtype",">f4"),("schema","other")):
            h,p=split(raw)
            h[key]=value
            with self.assertRaises(ValueError):
                restore(rewire(h,p),b)
        h,p=split(raw)
        h["fields"][0]["mode"]=True
        with self.assertRaises(ValueError):
            restore(rewire(h,p),b)

    def test_rehashed_bad_sparse_rows_directory_and_redundant(self):
        b=make_binding(32,1,16)
        voltage=b.initial_voltage
        adapt=words([0x80000000,1]+[0]*30)
        raw,s=pack(b,voltage,adapt)
        self.assertEqual(s["fields"][1]["mode"],SPARSE)
        # directory 3*uint32 = 12, row = index uint32 + IEEE word.
        for changes in (
            [(12,struct.pack("<I",32))], # out of range
            [(20,struct.pack("<I",0))],  # duplicate/out of order
            [(16,struct.pack("<I",0))],  # redundant baseline
            [(8,struct.pack("<I",1))],   # wrong terminal directory offset
            [(16,struct.pack("<I",0x7f800000))],  # nonfinite reconstructed word
        ):
            h,p=split(raw)
            mutable=bytearray(p[1])
            for off,val in changes:
                mutable[off:off+len(val)]=val
            p[1]=bytes(mutable)
            with self.assertRaises(ValueError):
                restore(rewire(h,p),b)
        self.assertEqual(restore(raw,b)["adaptation_pA"],adapt)

    def test_four_fabricated_wire_receipts_exact_reproducible(self):
        # Same deterministic bytes as the local measurement receipt, no
        # filesystem or actual checkpoint/engine. Includes framed overhead.
        b=NeuronBinding(tuple(f"fixture-{i}" for i in range(256)),"a"*64,2,64,
                        words([0xC2800000+i for i in range(256)]),words([0]*256))
        v0=list(struct.unpack("<512I",b.initial_voltage*2))
        w0=[0]*512
        cases=(
            (0,0,72,923,"f2a2be5bff089ab52a961b5b750986c32ebdc0f426f18b8733b3f6f0ebadf375",[SPARSE,SPARSE]),
            (17,12,304,1159,"20d8325aca676a2033883ab08eb263207323cfc6520ff4ea423b440c5bd81e98",[SPARSE,SPARSE]),
            (512,12,2180,3037,"fbdb04704d63dcfd6516f8b40c634b24ef976f6eb4126e75b866bb54be85b83b",[DENSE,SPARSE]),
            (512,512,4096,4955,"f8e121d09133c1cd359c269ec25cebbccf5eac3a03bd46345563079546fb4b5c",[DENSE,DENSE]),
        )
        for vc,wc,payload,wire_len,digest,modes in cases:
            with self.subTest(changed=(vc,wc)):
                v,w=v0.copy(),w0.copy()
                for i in range(vc): v[i]=0x3f000000+i
                for i in range(wc): w[i]=0x80000000 if i==0 else i
                rawv,raww=words(v),words(w)
                raw,s=pack_pair(b,logical_step=7,voltage_mV=rawv,adaptation_pA=raww,
                                packed_coexistence_cap=CAP)
                self.assertEqual(len(rawv)+len(raww),4096)
                self.assertEqual(s["packed_payload_bytes"],payload)
                self.assertEqual(len(raw),wire_len)
                self.assertEqual(hashlib.sha256(raw).hexdigest(),digest)
                self.assertEqual([f["mode"] for f in s["fields"]],modes)
                self.assertEqual([f["count"] for f in s["fields"]],[vc,wc])
                self.assertEqual(unpack_pair(raw,b,expected_logical_step=7,
                                 packed_coexistence_cap=CAP),dict(zip(FIELD_NAMES,(rawv,raww))))

    def test_packed_coexistence_refused_and_source_unchanged(self):
        b=make_binding(17,2,8)
        v=b.initial_voltage*2
        w=words([0]*34)
        raw,s=pack(b,v,w)
        needed=s["packed_coexistence_reservation_bytes"]
        with self.assertRaisesRegex(ValueError,"reservation"):
            pack(b,v,w,needed-1)
        with self.assertRaisesRegex(ValueError,"reservation"):
            restore(raw,b,needed-1)
        self.assertEqual(pack(b,v,w,needed)[0],raw)
        self.assertEqual(restore(raw,b,needed),dict(zip(FIELD_NAMES,(v,w))))


if __name__=="__main__":
    unittest.main()
