import hashlib
import random
import struct
import unittest
from pathlib import Path
from unittest.mock import patch
from evaluation import page_bitmap_weight_storage as p
from evaluation import page_bitmap_page_reader as r
BIND=hashlib.sha256(b'fabricated bounded transfer').digest()
STEP=37
PIN='3ac9540d4adcba46d52675a29fcd9f7546f8dd10'
def fixture(n,ids):
    base=b''.join(struct.pack('<I',0x3f800000+i) for i in range(n))
    out=bytearray(base)
    for j,i in enumerate(ids):
        struct.pack_into('<I',out,4*i,[0,0x80000000,0x7fc00001,0x7fc00002,0x40000000][j%5])
    return base,bytes(out)
def resign(frame):
    head=bytes(frame[:-p.DIGEST]);return head+hashlib.sha256(head).digest()
def wire(base,fmt,body):
    head=p.HEADER.pack(p.MAGIC,fmt,len(base)//4,STEP,BIND,hashlib.sha256(base).digest())+body
    return head+hashlib.sha256(head).digest()
class PageReaderFixtures(unittest.TestCase):
    def test_source_pin(self):
        path=Path(__file__).resolve().parents[1]/'evaluation/page_bitmap_weight_storage.py'
        raw=path.read_bytes()
        self.assertEqual(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest(),PIN)
    def test_full_reference_and_page_bounds(self):
        for n in (1,8,63,4095,4096,4097,8193,65536):
            for m in sorted({0,1,n//2,4*n//5,n}):
                for pattern in ('cluster','dispersed'):
                    with self.subTest(n=n,m=m,pattern=pattern):
                        ids=list(range(m)) if pattern=='cluster' else random.Random(20261230+n+m).sample(range(n),m)
                        base,expected=fixture(n,ids);raw=p.encode(base,expected,BIND,STEP)
                        reference=p.decode(base,raw,BIND,STEP)
                        cap=r.named_page_scratch_bound(n)
                        self.assertEqual(cap,8*min(n,p.PAGE))
                        with patch.object(p,'decode',side_effect=AssertionError('full decode forbidden')),patch.object(p,'encode',side_effect=AssertionError('full encode forbidden')):
                            pages=r.iter_pages(base,raw,BIND,STEP,page_scratch_limit_bytes=cap)
                            count=0
                            for offset,chunk in pages:
                                self.assertEqual(offset,count*p.PAGE)
                                self.assertIs(type(chunk),bytes)
                                self.assertEqual(len(chunk),4*min(p.PAGE,n-offset))
                                self.assertEqual(chunk,expected[4*offset:4*offset+len(chunk)])
                                self.assertEqual(chunk,reference[4*offset:4*offset+len(chunk)])
                                count+=1
                            self.assertEqual(count,p.pages(n))
    def test_declared_scratch_refusal_before_admission(self):
        base,value=fixture(8193,[1]);raw=p.encode(base,value,BIND,STEP)
        with patch.object(r,'_admit',side_effect=AssertionError('premature admission')):
            with self.assertRaises(MemoryError):r.iter_pages(base,raw,BIND,STEP,page_scratch_limit_bytes=r.named_page_scratch_bound(8193)-1)
            with self.assertRaises(ValueError):r.iter_pages(base,raw,BIND,STEP,page_scratch_limit_bytes=True)
        for invalid in (0,True,p.MAX_SLOTS+1):
            with self.assertRaises(ValueError):r.named_page_scratch_bound(invalid)
    def refuse(self,base,raw,binding=BIND,step=STEP):
        cap=r.named_page_scratch_bound(len(base)//4)
        with self.assertRaises(ValueError):p.decode(base,raw,binding,step)
        with self.assertRaises(ValueError):r.iter_pages(base,raw,binding,step,page_scratch_limit_bytes=cap)
    def test_late_corrupt_page_eager_refusal(self):
        base,value=fixture(8192,list(range(4096))+[4096,4097]);raw=p.encode(base,value,BIND,STEP)
        self.assertEqual(p.HEADER.unpack_from(raw)[1],p.PAGED)
        payload=p.HEADER.size+12
        second=payload+p.U32.unpack_from(raw,p.HEADER.size+4)[0]
        self.assertEqual(p.PAGE_HEADER.unpack_from(raw,second)[0],p.SPARSE)
        data=second+p.PAGE_HEADER.size
        d=bytearray(raw);p.U16.pack_into(d,data+6,p.U16.unpack_from(d,data)[0]);self.refuse(base,resign(d))
        d=bytearray(raw);p.U32.pack_into(d,data+2,p.U32.unpack_from(base,4*4096)[0]);self.refuse(base,resign(d))
        d=bytearray(raw);p.U32.pack_into(d,p.HEADER.size+4,len(raw));self.refuse(base,resign(d))
        d=bytearray(raw);p.U32.pack_into(d,p.HEADER.size+8,1);self.refuse(base,resign(d))
        first=payload
        d=bytearray(raw);p.U16.pack_into(d,first+1,3968);self.refuse(base,resign(d))
        self.refuse(base,raw[:-1]);self.refuse(base,raw+b'\0')
    def test_bitmap_padding_binding_and_canonical_tie(self):
        base,value=fixture(4095,range(0,4095,2));raw=p.encode(base,value,BIND,STEP)
        d=bytearray(raw);d[p.HEADER.size+8+p.PAGE_HEADER.size+511]|=0x80;self.refuse(base,resign(d))
        d=bytearray(raw);p.U16.pack_into(d,p.HEADER.size+8+1,2047);self.refuse(base,resign(d))
        d=bytearray(raw);d[-1]^=1;self.refuse(base,bytes(d))
        self.refuse(base,raw,b'x'*32);self.refuse(base,raw,BIND,STEP+1)
        self.refuse(bytes(len(base)),raw)
        base,_=fixture(4096,[]);self.refuse(base,wire(base,p.FLAT,base))
        base,value=fixture(8,range(5));page=struct.pack('<BH',p.BITMAP,5)+b'\x1f'+value[:20]
        body=struct.pack('<II',0,len(page))+page;self.assertEqual(len(body),32)
        self.refuse(base,wire(base,p.PAGED,body))
    def test_read_only_types_and_empty(self):
        base,value=fixture(2,[0]);raw=p.encode(base,value,BIND,STEP)
        for args in ((bytearray(base),raw,BIND,STEP),(base,bytearray(raw),BIND,STEP),(base,memoryview(raw),BIND,STEP),(base,raw,BIND,True),(base,raw,BIND,2**63)):
            with self.assertRaises(ValueError):r.iter_pages(*args,page_scratch_limit_bytes=16)
if __name__=='__main__':unittest.main()
