import hashlib,struct,unittest
from evaluation import page_bitmap_weight_storage as p
BIND=hashlib.sha256(b'fabricated graph namespace').digest();STEP=37
def words(count,changed):
    base=b''.join(struct.pack('<I',0x3f800000+i) for i in range(count));current=bytearray(base)
    for j,i in enumerate(changed):struct.pack_into('<I',current,4*i,[0,0x80000000,0x7fc00001,0x7fc00002,0x40000000][j%5])
    return base,bytes(current)
def resign(raw):return bytes(raw[:-p.DIGEST])+hashlib.sha256(raw[:-p.DIGEST]).digest()
class TestExactPageWeights(unittest.TestCase):
    def check(self,n,changes):
        base,value=words(n,changes);raw=p.encode(base,value,BIND,STEP);self.assertEqual(p.decode(base,raw,BIND,STEP),value);self.assertEqual(p.encode(base,value,BIND,STEP),raw);m=p.packed_accounting(len(base),len(raw));self.assertEqual(m['immutable_cold'],len(base)+len(raw));self.assertEqual(m['header_and_digest']+m['page_headers_directory_and_payload'],len(raw));return base,value,raw
    def test_all_local_choices(self):
        self.assertEqual(p.choice(4096,0),(0,p.SPARSE));self.assertEqual(p.choice(4096,256),(1536,p.SPARSE));self.assertEqual(p.choice(4096,257),(1540,p.BITMAP));self.assertEqual(p.choice(4096,3968),(16384,p.DENSE));self.assertEqual(p.choice(4096,4096),(16384,p.DENSE))
        with self.assertRaises(ValueError):p.choice(True,0)
        with self.assertRaises(ValueError):p.choice(4096,4097)
    def test_empty_sparse_bitmap_flat(self):
        for changes,local_mode in [((),p.SPARSE),((33,),p.SPARSE),(range(0,4096,2),p.BITMAP)]:
            _,_,raw=self.check(4096,changes);self.assertEqual(p.HEADER.unpack_from(raw)[1],p.PAGED);self.assertEqual(p.PAGE_HEADER.unpack_from(raw,p.HEADER.size+8)[0],local_mode)
        _,_,raw=self.check(4096,range(4096));self.assertEqual(p.HEADER.unpack_from(raw)[1],p.FLAT)
    def test_mixed_pages_and_short_tail(self):
        n=2*p.PAGE+17;_,_,raw=self.check(n,list(range(p.PAGE))+list(range(p.PAGE,2*p.PAGE,2))+[n-1]);self.assertEqual(p.HEADER.unpack_from(raw)[1],p.PAGED);start=p.HEADER.size+4*(3+1);modes=[p.PAGE_HEADER.unpack_from(raw,start+p.U32.unpack_from(raw,p.HEADER.size+4*j)[0])[0] for j in range(3)];self.assertEqual(modes,[p.DENSE,p.BITMAP,p.SPARSE])
    def test_80pct_payload(self):
        _,_,raw=self.check(65536,(i for i in range(65536) if i%5!=0));self.assertLessEqual(10*len(raw),9*(4*65536))
    def test_binding_epoch_and_digest(self):
        base,_,raw=self.check(4096,[33])
        for args in [(base,raw,b'x'*32,STEP),(base,raw,BIND,STEP+1),(bytes(len(base)),raw,BIND,STEP),(base,raw[:-1],BIND,STEP)]:
            with self.assertRaises(ValueError):p.decode(*args)
        damaged=bytearray(raw);damaged[-1]^=1
        with self.assertRaises(ValueError):p.decode(base,bytes(damaged),BIND,STEP)
    def test_rehashed_semantic_tamper(self):
        base,_,raw=self.check(4096,[33,34]);data_at=p.HEADER.size+8+p.PAGE_HEADER.size;cases=[]
        d=bytearray(raw);p.U16.pack_into(d,data_at+6,33);cases.append(d)
        d=bytearray(raw);p.U32.pack_into(d,data_at+2,p.U32.unpack_from(base,33*4)[0]);cases.append(d)
        d=bytearray(raw);p.U32.pack_into(d,p.HEADER.size,1);cases.append(d)
        for d in cases:
            with self.assertRaises(ValueError):p.decode(base,resign(d),BIND,STEP)
        base,_,raw=self.check(4095,range(0,4095,2));d=bytearray(raw);d[p.HEADER.size+8+p.PAGE_HEADER.size+511]|=0x80
        with self.assertRaises(ValueError):p.decode(base,resign(d),BIND,STEP)
    def test_invalid_type_and_bound(self):
        with self.assertRaises(ValueError):p.encode(b'',b'',BIND,STEP)
        with self.assertRaises(ValueError):p.encode(b'\0'*4,b'\0'*4,BIND,True)
        with self.assertRaises(ValueError):p.encode(b'\0'*(4*(p.MAX_SLOTS+1)),b'',BIND,STEP)
        with self.assertRaises(ValueError):p.packed_accounting(16,10000)
    def test_signed_step_and_frame_modes(self):
        base,value=words(4096,[4]);good=p.encode(base,value,BIND,2**63-1);self.assertEqual(p.decode(base,good,BIND,2**63-1),value)
        for bad in (-1,2**63,True,3.0):
            with self.assertRaises(ValueError):p.encode(base,value,BIND,bad)
        base,value=words(8,range(5));page=struct.pack('<BH',p.BITMAP,5)+bytes([0x1f])+value[:20];body=struct.pack('<II',0,len(page))+page;self.assertEqual(len(body),32);s=p.HEADER.pack(p.MAGIC,p.PAGED,8,STEP,BIND,hashlib.sha256(base).digest())+body;wire=s+hashlib.sha256(s).digest()
        with self.assertRaises(ValueError):p.decode(base,wire,BIND,STEP)
        self.assertEqual(p.HEADER.unpack_from(p.encode(base,value,BIND,STEP))[1],p.FLAT)
