"""Strict full-frame admission before bounded immutable page materialization."""
from __future__ import annotations
import hashlib
import struct
from evaluation import page_bitmap_weight_storage as p

def named_page_scratch_bound(slots):
    if type(slots) is not int or not 1 <= slots <= p.MAX_SLOTS:
        raise ValueError('invalid page slot bound')
    return 8*min(p.PAGE,slots)

def _directory_bytes(n): return 4*(p.pages(n)+1)

def _row(body,n,j):
    directory_bytes=_directory_bytes(n)
    a,z=struct.unpack_from('<II',body,4*j)
    payload=body[directory_bytes:]
    if not a+p.PAGE_HEADER.size <= z <= len(payload):
        raise ValueError('invalid page slice')
    data=payload[a:z]
    mode,m=p.PAGE_HEADER.unpack_from(data)
    start=j*p.PAGE;length=min(p.PAGE,n-start)
    size,expected=p.choice(length,m)
    words=data[p.PAGE_HEADER.size:]
    if mode!=expected or len(words)!=size:
        raise ValueError('noncanonical page mode or length')
    return start,length,mode,m,words

def _entries(data,mode,n,m):
    if mode==p.SPARSE:
        for i in range(m): yield p.U16.unpack_from(data,6*i)[0],p.U32.unpack_from(data,6*i+2)[0]
    elif mode==p.BITMAP:
        mask_size=(n+7)//8;mask=data[:mask_size]
        if (n%8 and mask[-1]>>(n%8)) or sum(int(x).bit_count() for x in mask)!=m:
            raise ValueError('invalid bitmap bits or occupancy')
        index=0
        for local in range(n):
            if mask[local//8]&(1<<(local%8)):
                yield local,p.U32.unpack_from(data,mask_size+4*index)[0]
                index+=1
    else: raise ValueError('invalid sparse local mode')

def _admit(base,raw,binding,step,n):
    if type(raw) is not bytes or not p.HEADER.size+p.DIGEST <= len(raw) <= p.HEADER.size+4*n+p.DIGEST:
        raise ValueError('invalid frame length')
    f=memoryview(raw);b=memoryview(base)
    if hashlib.sha256(f[:-p.DIGEST]).digest()!=bytes(f[-p.DIGEST:]):
        raise ValueError('frame digest mismatch')
    magic,fmt,slots,epoch,namespace,base_sha=p.HEADER.unpack_from(f)
    if (magic,slots,epoch,namespace,base_sha)!=(p.MAGIC,n,step,binding,hashlib.sha256(base).digest()):
        raise ValueError('frame binding mismatch')
    body=f[p.HEADER.size:-p.DIGEST]
    if fmt==p.FLAT:
        if len(body)!=4*n: raise ValueError('invalid flat length')
        alternative=_directory_bytes(n)
        for start in range(0,n,p.PAGE):
            end=min(start+p.PAGE,n)
            m=p.measure_page(b[4*start:4*end],body[4*start:4*end])
            alternative+=p.PAGE_HEADER.size+p.choice(end-start,m)[0]
        if alternative<4*n: raise ValueError('noncanonical flat choice')
    elif fmt==p.PAGED:
        d=_directory_bytes(n);count=p.pages(n)
        if len(body)>=4*n or len(body)<d or p.U32.unpack_from(body)[0]!=0 or p.U32.unpack_from(body,4*count)[0]!=len(body)-d:
            raise ValueError('invalid page directory or whole-field mode')
        for j in range(count):
            start,length,mode,m,data=_row(body,n,j)
            source=b[4*start:4*(start+length)]
            if mode==p.DENSE:
                if p.measure_page(source,data)!=m:
                    raise ValueError('dense occupancy mismatch')
            else:
                last=-1;counted=0
                for local,word in _entries(data,mode,length,m):
                    if not last<local<length or word==p.U32.unpack_from(source,4*local)[0]:
                        raise ValueError('invalid or redundant local slot')
                    last=local;counted+=1
                if counted!=m:
                    raise ValueError('page occupancy mismatch')
    else: raise ValueError('unknown frame mode')
    return fmt,b,body

def _iterate(fmt,b,body,n):
    for j in range(p.pages(n)):
        start=j*p.PAGE;length=min(p.PAGE,n-start)
        if fmt==p.FLAT:
            result=bytes(body[4*start:4*(start+length)])
        else:
            _,_,mode,m,data=_row(body,n,j)
            if mode==p.DENSE:
                result=bytes(data)
            else:
                out=bytearray(b[4*start:4*(start+length)])
                for local,word in _entries(data,mode,length,m): p.U32.pack_into(out,4*local,word)
                result=bytes(out);del out
        yield start,result
        del result

def iter_pages(base,raw,binding,step,*,page_scratch_limit_bytes):
    """Admission is eager; after complete success, yield (slot_start, bytes).

    Strict immutable bytes inputs only. No pages escape before every page
    and whole-field canonical mode have been checked. The bound is named
    backing scratch, not allocator RSS or consumer-owned page memory.
    """
    n=p.checked(base,binding,step)
    need=named_page_scratch_bound(n)
    if type(page_scratch_limit_bytes) is not int or page_scratch_limit_bytes<0:
        raise ValueError('invalid page scratch limit')
    if page_scratch_limit_bytes<need:
        raise MemoryError('insufficient declared page scratch')
    fmt,b,body=_admit(base,raw,binding,step,n)
    return _iterate(fmt,b,body,n)
