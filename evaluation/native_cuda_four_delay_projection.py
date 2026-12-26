"""Exact address-only specialization for the active CUDA learning projection."""


def four_delay_active_projection_source(source):
    """Require batch-one and four delays; retain all FP32 and validation.

    The host already bounds n/e/slots before the launch. The complete
    learning ABI hardcodes batch one and normalizes EmitShape.step. Keep
    the wide last-address proof for corrupted layout metadata; only narrow
    subsequent address arithmetic after that proof.
    """
    begin = source.index("__global__ void emit_project(")
    end = source.index("\n}", begin) + 2
    shader = source[begin:end]
    changes = (
        (
            """    int64_t id=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(id>=s.b*s.n)return;
    int64_t b=id/s.n,i=id%s.n,block=i/32,lane=i%32;
    int64_t base=ptr[block],bound=ptr[block+1],end=degree[i],rank=0;
    if(base<0||bound<base||bound>s.slots||end<0||
        (end>0&&base+(end-1)*32+lane>=bound)){ok[id]=false;return;}""",
            """    int n=int(s.n),edges=int(s.e),slots=int(s.slots);
    int id=int(blockIdx.x)*int(blockDim.x)+int(threadIdx.x);
    if(id>=n)return;
    int i=id,block=i>>5,lane=i&31;
    int base=ptr[block],bound=ptr[block+1],end=degree[i],rank=0;
    // A corrupted int32 pointer/degree may overflow an int32 product;
    // prove the last live address in wide arithmetic before narrowing.
    if(base<0||bound<base||bound>slots||end<0||
        (end>0&&int64_t(base)+(int64_t(end)-1)*32+lane>=bound)){ok[id]=false;return;}""",
        ),
        ("for(int g=0;g<2*s.d;++g)", "for(int g=0;g<8;++g)"),
        ("int64_t address=base+rank*32+lane;", "int address=base+rank*32+lane;"),
        ("group>=2*s.d", "group>=8"),
        ("source>=s.n||row<0||row>=s.e", "source>=n||row<0||row>=edges"),
        ("if(sp[b*s.n+source])sum=sum+weights[b*s.e+row];",
         "if(sp[source])sum=sum+weights[row];"),
        (
            """            int64_t delay=1+g/2,slot=(s.step+delay)%s.d;
            float* ring=g%2?pi:pe;
            int64_t pos=(slot*s.b+b)*s.n+i;""",
            """            int delay=1+g/2,slot=(int(s.step)+delay)&3;
            float* ring=g%2?pi:pe;
            int pos=slot*n+i;""",
        ),
    )
    if "ok[id]=ok[id]&&valid&&rank==end;" not in shader:
        raise RuntimeError("expected cumulative native learning projection guard")
    for a, b in changes:
        if shader.count(a) != 1:
            raise RuntimeError("checked CUDA projection source anchors changed")
        shader = shader.replace(a, b)
    candidate = source[:begin] + shader + source[end:]
    anchor = '    TORCH_CHECK(modes.size()==size_t(t)&&constants.size()==15,"native learning schedule/constants mismatch");'
    if candidate.count(anchor) != 1:
        raise RuntimeError("native full learning launch source anchor changed")
    return candidate.replace(anchor,
        '    TORCH_CHECK(d==4,"specialized native projection requires exactly four delays");\n' + anchor)
