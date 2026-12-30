"""Synthetic exact cold weight page transport; no engine/runtime activation."""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
import stat
import struct
import tempfile

PAGE=4096
MAX_SLOTS=1_048_576
MAX_REQUEST=256
MAX_CACHE=2
DIGEST=32
MAGIC=b'COLDP001'
HEADER=struct.Struct('<8sIQ32s32s')  # magic, slots, step, namespace, whole field SHA


def _layout(slots,namespace,step):
    if type(slots) is not int or not 1<=slots<=MAX_SLOTS:
        raise ValueError('invalid cold slot bound')
    if type(namespace) is not bytes or len(namespace)!=DIGEST or type(step) is not int or not 0<=step<=2**63-1:
        raise ValueError('invalid cold binding')
    count=(slots+PAGE-1)//PAGE
    return count,HEADER.size+count*DIGEST


def _length(slots,j):return 4*min(PAGE,slots-j*PAGE)


def _write(f,raw):
    if f.write(raw)!=len(raw):raise OSError('incomplete cold file write')


def _read(f,n):
    raw=f.read(n)
    if type(raw) is not bytes or len(raw)!=n:raise ValueError('incomplete cold file read')
    return raw


@dataclass(frozen=True)
class Receipt:
    slots:int
    namespace:bytes
    step:int
    manifest_sha256:bytes
    def __post_init__(self):
        _layout(self.slots,self.namespace,self.step)
        if type(self.manifest_sha256) is not bytes or len(self.manifest_sha256)!=DIGEST:
            raise ValueError('invalid trusted manifest digest')


def publish(path,*,slots,namespace,step,pages):
    """Publish one new dense cold file, never overwrite an existing file.

    Caller must supply an already fully admitted exact canonical page stream.
    This stores raw FP32 bits, not a new domain/engine validation policy.
    File fsync and same-directory hard-link publication ensure no partial
    destination visibility; directory crash durability is not claimed.
    """
    count,offset=_layout(slots,namespace,step)
    dest=Path(path)
    if os.path.lexists(dest):raise FileExistsError(dest)
    stream=iter(pages)
    temp=None
    try:
        with tempfile.NamedTemporaryFile(mode='w+b',buffering=0,dir=dest.parent,prefix='.cold-pages-',delete=False) as f:
            temp=Path(f.name)
            _write(f,bytes(offset))
            field=sha256();digests=[]
            for j in range(count):
                try:item=next(stream)
                except StopIteration as exc:raise ValueError('missing canonical page') from exc
                if type(item) is not tuple or len(item)!=2:
                    raise ValueError('invalid canonical page record')
                start,raw=item
                if type(start) is not int or start!=j*PAGE or type(raw) is not bytes or len(raw)!=_length(slots,j):
                    raise ValueError('invalid canonical page order or length')
                _write(f,raw);field.update(raw);digests.append(sha256(raw).digest())
                del raw,item
            try:next(stream)
            except StopIteration:pass
            else:raise ValueError('extra canonical page')
            manifest=HEADER.pack(MAGIC,slots,step,namespace,field.digest())+b''.join(digests)
            if len(manifest)!=offset:raise AssertionError('manifest size disagreement')
            if f.tell()!=offset+4*slots:raise AssertionError('payload size disagreement')
            f.seek(0);_write(f,manifest);f.flush();os.fsync(f.fileno())
            receipt=Receipt(slots,namespace,step,sha256(manifest).digest())
        # Atomic no-clobber visibility (fails closed if hard links unsupported).
        os.link(temp,dest)
        return receipt
    finally:
        if temp is not None:temp.unlink(missing_ok=True)


class ColdReader:
    """Single-owner bounded cache over a trusted immutable snapshot receipt.

    A valid cached immutable page remains the exact snapshot even if the
    backing file later changes; every cache-miss page is verified again.
    Expected receipt must be obtained from trusted unchanged admission.
    Digests detect corruption, not authenticate a caller-forged receipt.
    """
    def __init__(self,path,receipt,*,cache_pages=2):
        if type(receipt) is not Receipt or type(cache_pages) is not int or not 1<=cache_pages<=MAX_CACHE:
            raise ValueError('invalid cold reader admission')
        self._receipt=receipt;self._count,self._offset=_layout(receipt.slots,receipt.namespace,receipt.step)
        self._size=self._offset+4*receipt.slots
        self._capacity=cache_pages;self._cache=OrderedDict()
        self._hits=self._misses=self._evictions=0
        self._stream=None
        flags=os.O_RDONLY|getattr(os,'O_BINARY',0)|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_NONBLOCK',0)
        fd=os.open(os.fspath(path),flags)
        try:
            f=os.fdopen(fd,'rb',buffering=0)
        except BaseException:
            os.close(fd);raise
        try:
            self._stream=f
            self._check_file()
            manifest=_read(f,self._offset)
            if sha256(manifest).digest()!=receipt.manifest_sha256:
                raise ValueError('cold manifest digest mismatch')
            magic,slots,step,namespace,whole=HEADER.unpack_from(manifest)
            if (magic,slots,step,namespace)!=(MAGIC,receipt.slots,receipt.step,receipt.namespace):
                raise ValueError('cold manifest binding mismatch')
            self._digests=manifest[HEADER.size:]
            field=sha256()
            for j in range(self._count):
                raw=_read(f,_length(slots,j));self._verify(j,raw);field.update(raw);del raw
            if field.digest()!=whole or f.read(1)!=b'':
                raise ValueError('cold full payload disagreement')
            self._check_file()
        except BaseException:
            self.close();raise

    def _check_file(self):
        s=os.fstat(self._stream.fileno())
        if not stat.S_ISREG(s.st_mode) or s.st_size!=self._size:
            raise ValueError('cold backing size or type mismatch')

    def _verify(self,j,raw):
        if sha256(raw).digest()!=self._digests[j*DIGEST:(j+1)*DIGEST]:
            raise ValueError('cold page checksum mismatch')

    def _load(self,j):
        if j in self._cache:
            self._hits+=1;self._cache.move_to_end(j)
            return self._cache[j]
        self._misses+=1
        # Evict before reading so cache ownership never exceeds capacity.
        if len(self._cache)==self._capacity:
            self._cache.popitem(last=False);self._evictions+=1
        self._check_file()
        self._stream.seek(self._offset+4*j*PAGE)
        raw=_read(self._stream,_length(self._receipt.slots,j))
        self._verify(j,raw)
        self._cache[j]=raw
        return raw

    def gather(self,ids):
        if self._stream is None:raise ValueError('cold reader closed')
        # Every caller ID is validated before any cache access or read.
        if type(ids) is not tuple or len(ids)>MAX_REQUEST or any(type(k) is not int or not 0<=k<self._receipt.slots for k in ids):
            raise ValueError('invalid stable row inventory')
        out=bytearray(4*len(ids))
        for i,k in enumerate(ids):
            j,local=divmod(k,PAGE);raw=self._load(j)
            memoryview(out)[4*i:4*i+4]=memoryview(raw)[4*local:4*local+4]
            del raw
        return bytes(out)

    def cache_stats(self):
        return dict(hits=self._hits,misses=self._misses,evictions=self._evictions,
                    resident_pages=len(self._cache),resident_page_bytes=sum(len(x) for x in self._cache.values()))

    def close(self):
        if self._stream is not None:
            self._stream.close();self._stream=None
        self._cache.clear()

    def __enter__(self):return self
    def __exit__(self,kind,value,tb):self.close();return False
