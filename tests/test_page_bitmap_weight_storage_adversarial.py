import hashlib,random,struct,unittest
from evaluation import page_bitmap_weight_storage as p
BIND=hashlib.sha256(b'page-weight adversarial fixture').digest();STEP=123
def fixture(n,changed):
    base=b''.join(struct.pack('<I',0x3f800000+i) for i in range(n));out=bytearray(base)
    for i in changed:struct.pack_into('<I',out,4*i,struct.unpack_from('<I',base,4*i)[0]^0x80000000)
    return base,bytes(out)
def wire(base,fmt,body,step=STEP):
    s=p.HEADER.pack(p.MAGIC,fmt,len(base)//4,step,BIND,hashlib.sha256(base).digest())+body;return s+hashlib.sha256(s).digest()
def resign(raw):t=bytes(raw[:-32]);return t+hashlib.sha256(t).digest()
def expected_size(n,changed):
    page_count=(n+4095)//4096;counts=[0]*page_count
    for i in changed:counts[i//4096]+=1
    body=4*(page_count+1)
    for j,m in enumerate(counts):
        k=min(4096,n-4096*j);body+=3+min(4*k,6*m,(k+7)//8+4*m)
    return 117+min(4*n,body)
class PageCodecAdversarial(unittest.TestCase):
    def test_size_and_raw_bits_matrix(self):
        for n in (1,2,3,8,9,63,64,65,255,256,257,4095,4096,4097,8191,8192,8193,65536):
            for m in sorted({0,1,n//2,4*n//5,n-1,n}):
                for kind in ('cluster','dispersed'):
                    with self.subTest(n=n,m=m,kind=kind):
                        changed=list(range(m)) if kind=='cluster' else random.Random(20261230+n*7+m).sample(range(n),m);base,current=fixture(n,changed);raw=p.encode(base,current,BIND,STEP);self.assertEqual(len(raw),expected_size(n,changed));self.assertEqual(p.decode(base,raw,BIND,STEP),current);self.assertEqual(p.encode(base,current,BIND,STEP),raw);a=p.packed_accounting(len(base),len(raw));self.assertEqual(a['immutable_cold'],len(base)+len(raw));self.assertEqual(a['encoder_named_backings'],2*len(base)+2*len(raw));self.assertEqual(a['decoder_named_backings'],max(3*len(base)+len(raw),2*len(base)+3*len(raw)))
    def test_global_canonical_mode(self):
        base,_=fixture(4096,[])
        with self.assertRaises(ValueError):p.decode(base,wire(base,p.FLAT,base),BIND,STEP)
        base,current=fixture(8,range(5));page=struct.pack('<BH',p.BITMAP,5)+bytes([0x1f])+current[:20];body=struct.pack('<II',0,len(page))+page;self.assertEqual(len(body),32)
        with self.assertRaises(ValueError):p.decode(base,wire(base,p.PAGED,body),BIND,STEP)
        self.assertEqual(p.HEADER.unpack_from(p.encode(base,current,BIND,STEP))[1],p.FLAT)
    def test_integrity_and_directory_rehashed_refusals(self):
        base,current=fixture(8192,range(4096));raw=p.encode(base,current,BIND,STEP);self.assertEqual(p.HEADER.unpack_from(raw)[1],p.PAGED);offset=p.HEADER.size;first=offset+12;changes=[(offset,'<I',1),(offset+4,'<I',0),(offset+4,'<I',len(raw)),(offset+8,'<I',1),(first,'<B',255),(first+1,'<H',4097),(first+1,'<H',3968)]
        for at,fmt,value in changes:
            with self.subTest(at=at,fmt=fmt,value=value):
                bad=bytearray(raw);struct.pack_into(fmt,bad,at,value)
                with self.assertRaises(ValueError):p.decode(base,resign(bad),BIND,STEP)
        for bad in (raw[:-1],raw+b'\0',raw[:80],raw[:first]+raw[first+1:]):
            with self.assertRaises(ValueError):p.decode(base,bad,BIND,STEP)
        out=bytearray(raw);out[-1]^=1
        with self.assertRaises(ValueError):p.decode(base,bytes(out),BIND,STEP)
    def test_binding_and_strict_types(self):
        base,current=fixture(4096,[0,5,7]);raw=p.encode(base,current,BIND,STEP)
        for args in [(base,bytearray(raw),BIND,STEP),(base,memoryview(raw),BIND,STEP),(bytearray(base),raw,BIND,STEP),(base,raw,bytearray(BIND),STEP),(base,raw,BIND,True),(base,raw,BIND,STEP+1),(base,raw,b'x'*32,STEP),(bytes(len(base)),raw,BIND,STEP)]:
            with self.assertRaises(ValueError):p.decode(*args)
        for invalid in (-1,2**63,True,3.0):
            with self.assertRaises(ValueError):p.encode(base,current,BIND,invalid)
        good=p.encode(base,current,BIND,2**63-1);self.assertEqual(p.decode(base,good,BIND,2**63-1),current)
    def test_digest_is_not_authentication(self):
        base,a=fixture(4096,[31]);_,b=fixture(4096,[32]);raw_a=p.encode(base,a,BIND,STEP);raw_b=p.encode(base,b,BIND,STEP);self.assertNotEqual(raw_a,raw_b);self.assertEqual(p.decode(base,raw_a,BIND,STEP),a);self.assertEqual(p.decode(base,raw_b,BIND,STEP),b)
