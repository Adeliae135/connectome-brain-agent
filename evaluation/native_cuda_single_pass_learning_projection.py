"""Exact monotonic single-pass transport for the CUDA full-learning emitter."""


def single_pass_active_projection_source(source):
    """Visit each live sorted SELL key once, preserving group sum order.

    Keep the original full-learning active-weight-load skip, all metadata
    validation, per-target validity, and every globally-present group +0
    addition. No new layout or width specialization is introduced.
    """
    begin=source.index("__global__ void emit_project(")
    end=source.index("\n}",begin)+2
    emit=source[begin:end]
    load="""            int64_t address=base+rank*32+lane;
            int packed=key[address],group=packed>>20;
            if(packed<0||group<g||group>=2*s.d){ok[id]=false;return;}"""
    row="""            if(!present[g]){ok[id]=false;return;}
            int source=packed&1048575,row=rows[address];
            if(source<0||source>=s.n||row<0||row>=s.e){ok[id]=false;return;}
            if(sp[b*s.n+source])sum=sum+weights[b*s.e+row];"""
    flush="""        if(present[g]){
            int64_t delay=1+g/2,slot=(s.step+delay)%s.d;
            float* ring=g%2?pi:pe;
            int64_t pos=(slot*s.b+b)*s.n+i;
            float next=ring[pos]+sum;
            valid=valid&&isfinite(sum)&&sum>=0&&isfinite(next)&&next>=0;
            ring[pos]=next;
        }"""
    old="""    bool valid=true;
    // Apply +0 to every present group even when this target has no local edge.
    // Distinct delay/polarity groups write distinct ring targets.
    for(int g=0;g<2*s.d;++g){
        float sum=0.0f;
        while(rank<end){
"""+load+"""
            if(group>g)break;
"""+row+"""
            ++rank;
        }
"""+flush+"""
    }
    ok[id]=ok[id]&&valid&&rank==end;"""
    new="""    bool valid=true;
    int g=0;
    float sum=0.0f;
    for(;rank<end;++rank){
"""+load+"""
        // The current key is retained while all earlier groups are flushed.
        // Local gaps still receive the same ordered +0 additions.
        while(g<group){
"""+ "\n".join("    "+line for line in flush.splitlines())+"""
            ++g;sum=0.0f;
        }
"""+row+"""
    }
    // Finish the last group and all globally-present local gaps.
    for(;g<2*s.d;++g){
"""+flush+"""
        sum=0.0f;
    }
    ok[id]=ok[id]&&valid&&rank==end;"""
    if emit.count(old)!=1:
        raise RuntimeError("checked CUDA active grouped transport anchors changed")
    return source[:begin]+emit.replace(old,new)+source[end:]


def logical_key_reads(group_sequences,delay):
    """Exact logical key-read counts for valid sorted per-target row groups.

    Not a hardware memory/transaction or latency measure. The original
    nested scan reads one future key per group before the final local
    group, in addition to one read for every live edge.
    """
    if type(delay) is not int or not 1<=delay<=1024:
        raise ValueError("invalid bounded delay")
    edges=extra=targets=0
    for groups in group_sequences:
        if type(groups) not in (list,tuple):
            raise ValueError("expected explicit row group sequence")
        if any(type(g) is not int or not 0<=g<2*delay for g in groups) or any(a>b for a,b in zip(groups,groups[1:])):
            raise ValueError("invalid ordered group sequence")
        targets+=1;edges+=len(groups)
        if groups:
            extra+=groups[-1]
    return {"targets":targets,"live_edges":edges,"nested_reads":edges+extra,
            "single_pass_reads":edges,"logical_reads_avoided":extra}
