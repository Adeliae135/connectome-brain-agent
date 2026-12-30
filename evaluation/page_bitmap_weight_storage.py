"""Bounded exact FP32 page storage proof; no numerical/runtime changes."""
from __future__ import annotations
import hashlib
import struct
PAGE=4096
MAX_SLOTS=65536
DENSE,SPARSE,BITMAP=0,1,2
FLAT,PAGED=0,1
HEADER=struct.Struct('<8sBIQ32s32s')
PAGE_HEADER=struct.Struct('<BH')
U32=struct.Struct('<I');U16=struct.Struct('<H');MAGIC=b'PGBITS01';DIGEST=32

def checked(base,binding,step):
    if type(base) is not bytes or len(base)%4 or not 4<=len(base)<=MAX_SLOTS*4:raise ValueError('invalid immutable FP32 base')
    if type(binding) is not bytes or len(binding)!=DIGEST or type(step) is not int or not 0<=step<=(1<<63)-1:raise ValueError('invalid namespace or step')
    return len(base)//4

def choice(n,m):
    if type(n) is not int or type(m) is not int or not 1<=n<=PAGE or not 0<=m<=n:raise ValueError('bad page dimensions')
    # Dense on ties; sparse before bitmap on tie between those.
    return min((4*n,DENSE),(6*m,SPARSE),((n+7)//8+4*m,BITMAP))

def pages(n):return (n+PAGE-1)//PAGE

def measure_page(base,cur):
    return sum(U32.unpack_from(base,i)[0]!=U32.unpack_from(cur,i)[0] for i in range(0,len(base),4))

def encode(base,values,binding,step):
    n=checked(base,binding,step)
    if type(values) is not bytes or len(values)!=len(base):raise ValueError('invalid exact value bytes')
    b,v=memoryview(base),memoryview(values);plan=[]
    for start in range(0,n,PAGE):
        end=min(start+PAGE,n);m=measure_page(b[4*start:4*end],v[4*start:4*end]);size,mode=choice(end-start,m);plan.append((start,end,m,size,mode))
    directory_bytes=4*(len(plan)+1);body_size=directory_bytes+sum(PAGE_HEADER.size+p[3] for p in plan);fmt=PAGED if body_size<4*n else FLAT;body_size=body_size if fmt==PAGED else 4*n
    frame=bytearray(HEADER.size+body_size+DIGEST);HEADER.pack_into(frame,0,MAGIC,fmt,n,step,binding,hashlib.sha256(base).digest())
    if fmt==FLAT:memoryview(frame)[HEADER.size:HEADER.size+4*n]=v
    else:
        cursor=HEADER.size+directory_bytes
        for j,(start,end,m,size,mode) in enumerate(plan):
            U32.pack_into(frame,HEADER.size+4*j,cursor-HEADER.size-directory_bytes);PAGE_HEADER.pack_into(frame,cursor,mode,m);cursor+=PAGE_HEADER.size;out=cursor
            if mode==DENSE:memoryview(frame)[out:out+size]=v[4*start:4*end]
            else:
                mask_at=out
                if mode==BITMAP:out+=(end-start+7)//8
                for i in range(start,end):
                    word=U32.unpack_from(v,4*i)[0]
                    if word==U32.unpack_from(b,4*i)[0]:continue
                    local=i-start
                    if mode==SPARSE:U16.pack_into(frame,out,local);out+=2
                    else:frame[mask_at+local//8]|=1<<(local%8)
                    U32.pack_into(frame,out,word);out+=4
                if out!=cursor+size:raise AssertionError('inconsistent page plan')
            cursor+=size
        U32.pack_into(frame,HEADER.size+4*len(plan),cursor-HEADER.size-directory_bytes)
        if cursor!=len(frame)-DIGEST:raise AssertionError('inconsistent frame plan')
    frame[-DIGEST:]=hashlib.sha256(memoryview(frame)[:-DIGEST]).digest();return bytes(frame)

def decode(base,raw,binding,step):
    n=checked(base,binding,step)
    if type(raw) is not bytes or not HEADER.size+DIGEST<=len(raw)<=HEADER.size+4*n+DIGEST:raise ValueError('invalid frame length')
    frame=memoryview(raw)
    if hashlib.sha256(frame[:-DIGEST]).digest()!=bytes(frame[-DIGEST:]):raise ValueError('frame digest mismatch')
    magic,fmt,slots,epoch,namespace,base_sha=HEADER.unpack_from(raw)
    if (magic,slots,epoch,namespace,base_sha)!=(MAGIC,n,step,binding,hashlib.sha256(base).digest()):raise ValueError('frame binding mismatch')
    body=frame[HEADER.size:-DIGEST]
    if fmt==FLAT:
        if len(body)!=4*n:raise ValueError('flat length mismatch')
        out=bytes(body)
    elif fmt==PAGED:
        if len(body)>=4*n:raise ValueError('paged body not strictly smaller than flat')
        count=pages(n);directory_bytes=4*(count+1)
        if len(body)<directory_bytes or U32.unpack_from(body)[0]!=0:raise ValueError('invalid page directory')
        payload=body[directory_bytes:]
        if U32.unpack_from(body,4*count)[0]!=len(payload):raise ValueError('invalid directory terminal offset')
        out=bytearray(base)
        for j in range(count):
            a,z=struct.unpack_from('<II',body,4*j)
            if not a+PAGE_HEADER.size<=z<=len(payload):raise ValueError('invalid page slice')
            page=payload[a:z];start,length=j*PAGE,min(PAGE,n-j*PAGE);mode,m=PAGE_HEADER.unpack_from(page);size,expected_mode=choice(length,m);data=page[PAGE_HEADER.size:]
            if mode!=expected_mode or len(data)!=size:raise ValueError('noncanonical page mode or length')
            if mode==DENSE:
                memoryview(out)[4*start:4*(start+length)]=data
                if measure_page(memoryview(base)[4*start:4*(start+length)],data)!=m:raise ValueError('dense occupancy mismatch')
            else:
                if mode==SPARSE:entries=((U16.unpack_from(data,6*i)[0],U32.unpack_from(data,6*i+2)[0]) for i in range(m))
                else:
                    mask_size=(length+7)//8;mask=data[:mask_size]
                    if (length%8 and mask[-1]>>(length%8)) or sum(int(x).bit_count() for x in mask)!=m:raise ValueError('invalid bitmap bits or occupancy')
                    entries=((local,U32.unpack_from(data,mask_size+4*i)[0]) for i,local in enumerate(k for k in range(length) if mask[k//8]&(1<<(k%8))))
                last=-1
                for local,word in entries:
                    if not last<local<length or word==U32.unpack_from(base,4*(start+local))[0]:raise ValueError('invalid local slot or redundant base record')
                    U32.pack_into(out,4*(start+local),word);last=local
        out=bytes(out)
    else:raise ValueError('unknown frame mode')
    # Slow independent canonical witness; not a production path.
    if encode(base,out,binding,step)!=raw:raise ValueError('noncanonical frame')
    return out

def packed_accounting(base_bytes,frame_bytes):
    if type(base_bytes) is not int or type(frame_bytes) is not int or not 4<=base_bytes<=4*MAX_SLOTS or base_bytes%4 or not HEADER.size+DIGEST<=frame_bytes<=HEADER.size+DIGEST+base_bytes:raise ValueError('invalid retained-size input')
    # Named backing buffers only; object overhead and non-weight state excluded.
    return dict(base=base_bytes,header_and_digest=HEADER.size+DIGEST,page_headers_directory_and_payload=frame_bytes-HEADER.size-DIGEST,immutable_cold=base_bytes+frame_bytes,encoder_named_backings=2*base_bytes+2*frame_bytes,decoder_named_backings=max(3*base_bytes+frame_bytes,2*base_bytes+3*frame_bytes),hot_dense_weight_additional=base_bytes)
