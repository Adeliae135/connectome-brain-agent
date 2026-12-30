import hashlib
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from evaluation import cold_weight_page_gather as c
from evaluation import page_bitmap_weight_storage as p
from evaluation import page_bitmap_page_reader as r

BIND=hashlib.sha256(b'fabricated exact cold transport').digest()
STEP=19
PINS={
    'evaluation/page_bitmap_weight_storage.py':'3ac9540d4adcba46d52675a29fcd9f7546f8dd10',
    'evaluation/page_bitmap_page_reader.py':'be1c66ba8131840122bbd363492dd1c891f4baef',
}


def fixture(n):
    base=b''.join(struct.pack('<I',0x3f800000+i) for i in range(n))
    value=bytearray(base)
    for j,i in enumerate(range(0,n,3)):
        struct.pack_into('<I',value,4*i,[0,0x80000000,0x7fc00001,0x7fc00002,0x40000000][j%5])
    return base,bytes(value)


def write_fixture(path,n=2*c.PAGE+3):
    base,value=fixture(n)
    raw=p.encode(base,value,BIND,STEP)
    admitted=r.iter_pages(base,raw,BIND,STEP,page_scratch_limit_bytes=r.named_page_scratch_bound(n))
    receipt=c.publish(path,slots=n,namespace=BIND,step=STEP,pages=admitted)
    return value,receipt


def expected(raw,ids):return b''.join(raw[4*k:4*k+4] for k in ids)


class ColdPageFixtures(unittest.TestCase):
    def test_pinned_producer(self):
        root=Path(__file__).resolve().parents[1]
        def blob(raw):return hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        for path,expected_sha in PINS.items():
            raw=(root/path).read_bytes()
            if path!='evaluation/page_bitmap_page_reader.py' or not (root/'.git').exists():
                # Preserve OLD codec raw-exact check. Non-Git staging also
                # requires the exact pinned LF bytes.
                self.assertEqual(blob(raw),expected_sha)
                continue
            committed_id=subprocess.check_output(['git','rev-parse','--verify','HEAD:'+path],cwd=root).strip().decode('ascii')
            self.assertEqual(committed_id,expected_sha)
            canonical=subprocess.check_output(['git','cat-file','blob',committed_id],cwd=root)
            self.assertEqual(blob(canonical),expected_sha)
            self.assertNotIn(b'\r',canonical)
            # Accept only exact LF or complete CRLF representation.
            self.assertTrue(raw==canonical or raw==canonical.replace(b'\n',b'\r\n'))

    def test_exact_lru_gather_and_read_bounds(self):
        with tempfile.TemporaryDirectory(prefix='cold-page-fixture-') as d:
            path=Path(d)/'weights.cold';value,receipt=write_fixture(path)
            calls=[];read=c._read
            def bounded(f,n):
                self.assertLessEqual(n,c.PAGE*4);calls.append(n);return read(f,n)
            with patch.object(c,'_read',side_effect=bounded):
                with c.ColdReader(path,receipt,cache_pages=2) as reader:
                    self.assertFalse(reader._stream.writable())
                    self.assertEqual(reader.cache_stats()['resident_pages'],0)
                    self.assertEqual(reader.gather(()),b'')
                    ids=(c.PAGE-1,c.PAGE,0,2*c.PAGE+2,c.PAGE-1)
                    self.assertEqual(reader.gather(ids),expected(value,ids))
                    stats=reader.cache_stats()
                    self.assertEqual((stats['hits'],stats['misses'],stats['evictions']),(2,3,1))
                    self.assertEqual(stats['resident_pages'],2)
                    self.assertEqual(stats['resident_page_bytes'],4*c.PAGE+12)
                    self.assertEqual(reader.gather((2*c.PAGE+2,0,0,c.PAGE)),expected(value,(2*c.PAGE+2,0,0,c.PAGE)))
                    self.assertLessEqual(reader.cache_stats()['resident_page_bytes'],2*c.PAGE*4)
                with self.assertRaises(ValueError):reader.gather((0,))
            self.assertTrue(calls)

    def test_all_ids_before_reads(self):
        with tempfile.TemporaryDirectory(prefix='cold-page-fixture-') as d:
            path=Path(d)/'weights.cold';_,receipt=write_fixture(path)
            with c.ColdReader(path,receipt) as reader:
                before=reader.cache_stats()
                for ids in ((0,True),(0,-1),(0,receipt.slots),tuple([0]*(c.MAX_REQUEST+1)),[0]):
                    with patch.object(reader,'_load',side_effect=AssertionError('premature page read')):
                        with self.assertRaises(ValueError):reader.gather(ids)
                self.assertEqual(reader.cache_stats(),before)
                for cap in (0,True,3):
                    with self.assertRaises(ValueError):c.ColdReader(path,receipt,cache_pages=cap)

    def test_atomic_publish_refusal_and_cleanup(self):
        with tempfile.TemporaryDirectory(prefix='cold-page-fixture-') as d:
            root=Path(d);path=root/'weights.cold';n=c.PAGE+1
            base,_=fixture(n);first=base[:4*c.PAGE];last=base[4*c.PAGE:]
            valid=[(0,first),(c.PAGE,last)]
            for broken in ([valid[0]],[(0,first),(0,last)],[(0,first),(c.PAGE,last+b'\0')],valid+[(n,b'')]):
                with self.assertRaises(ValueError):c.publish(path,slots=n,namespace=BIND,step=STEP,pages=broken)
                self.assertEqual(list(root.iterdir()),[])
            with patch.object(c.os,'link',side_effect=OSError('fabricated publish failure')):
                with self.assertRaises(OSError):c.publish(path,slots=n,namespace=BIND,step=STEP,pages=valid)
            self.assertEqual(list(root.iterdir()),[])
            receipt=c.publish(path,slots=n,namespace=BIND,step=STEP,pages=valid)
            original=path.read_bytes()
            with self.assertRaises(FileExistsError):c.publish(path,slots=n,namespace=BIND,step=STEP,pages=[])
            self.assertEqual(path.read_bytes(),original)
            with c.ColdReader(path,receipt) as reader:self.assertEqual(reader.gather((0,n-1)),expected(base,(0,n-1)))

    def test_bad_admission_receipt_and_file(self):
        with tempfile.TemporaryDirectory(prefix='cold-page-fixture-') as d:
            path=Path(d)/'weights.cold';_,receipt=write_fixture(path)
            original=path.read_bytes()
            for bad in (c.Receipt(receipt.slots,b'x'*32,STEP,receipt.manifest_sha256),
                        c.Receipt(receipt.slots,BIND,STEP+1,receipt.manifest_sha256),
                        c.Receipt(receipt.slots,BIND,STEP,b'x'*32)):
                with self.assertRaises(ValueError):c.ColdReader(path,bad)
            for altered in (original[:-1],original+b'\0',original[:8]+bytes([original[8]^1])+original[9:],original[:-1]+bytes([original[-1]^1])):
                path.write_bytes(altered)
                with self.assertRaises(ValueError):c.ColdReader(path,receipt)
            path.write_bytes(original)
            with c.ColdReader(path,receipt):pass

    def test_post_admission_corruption_detected_after_eviction(self):
        with tempfile.TemporaryDirectory(prefix='cold-page-fixture-') as d:
            path=Path(d)/'weights.cold';value,receipt=write_fixture(path)
            with c.ColdReader(path,receipt,cache_pages=1) as reader:
                self.assertEqual(reader.gather((0,)),expected(value,(0,)))
                # Change one backing byte AFTER complete admission. Cached immutable
                # bytes still match trusted snapshot; re-read after eviction fails.
                with path.open('r+b',buffering=0) as f:
                    f.seek(reader._offset);old=f.read(1);f.seek(reader._offset);f.write(bytes([old[0]^1]));f.flush()
                self.assertEqual(reader.gather((0,)),expected(value,(0,)))
                self.assertEqual(reader.gather((c.PAGE,)),expected(value,(c.PAGE,)))
                with self.assertRaises(ValueError):reader.gather((c.PAGE,0))
                self.assertLessEqual(reader.cache_stats()['resident_pages'],1)
            with self.assertRaises(ValueError):c.ColdReader(path,receipt)
