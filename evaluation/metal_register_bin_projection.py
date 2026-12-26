"""Four-delay exact ordered register-bin projection transform (no torch dependency)."""


def register_bin_projection_source(source, bits):
    """Specialize the checked packed single-pass shader, not a new layout.

    Every target owns eight distinct ring cells for four delays/two signs.
    Preserve per-group addition order, all empty-group +0 operations, and
    failure predicates. The caller admits four-delay dictionary mode only.
    Register residency is a hypothesis; a compiler may choose to spill.
    """
    sb, gb = bits
    if type(sb) is not int or not 1 <= sb <= 20 or type(gb) is not int or gb != 3:
        raise ValueError("register bins require four-delay packed projection")
    start = source.index("kernel void emit_project(")
    end = source.index("inline float clip_local", start)
    shader = source[start:end]
    begin = "    bool valid=true;\n    int g=0;\n    float sum=0.0f;\n"
    finish = "    ok[i]=int(bool(ok[i])&&valid&&rank==end);"
    # Refuse a changed stage instead of accidentally replacing additional
    # arithmetic, guards, or later optimizations.
    edge = f"""        int address=base+rank*32+lane,packed=key[address],group=(packed>>{sb})&7;
        if(packed<0||group<g||group>=2*d){{ok[i]=0;return;}}"""
    row = f"""        int source=packed&{(1<<sb)-1},offset=packed>>{sb+gb};
        if(offset<0||offset>=row_end-row_base){{ok[i]=0;return;}}
        int row=row_base+offset;
        if(source<0||source>=n||row<0||row>=e){{ok[i]=0;return;}}"""
    old = begin + """    for(;rank<end;++rank){
""" + edge + """
        // Finish the previous group and +0 for globally-present local gaps.
        while(g<group){
            if(present[g]){
                int delay=1+g/2,slot=(start+t+delay)%d,pos=slot*n+i;
                device float* ring=g%2?pi:pe;
                float next=ring[pos]+sum;
                valid=valid&&isfinite(sum)&&sum>=0.0f&&isfinite(next)&&next>=0.0f;
                ring[pos]=next;
            }
            ++g;sum=0.0f;
        }
        if(!present[group]){ok[i]=0;return;}
""" + row + """
        if(sp[t*n+source])sum=sum+weights[row];
    }
    // Includes the empty-row case: preserve all globally-present +0 adds.
    for(;g<2*d;++g){
        if(present[g]){
            int delay=1+g/2,slot=(start+t+delay)%d,pos=slot*n+i;
            device float* ring=g%2?pi:pe;
            float next=ring[pos]+sum;
            valid=valid&&isfinite(sum)&&sum>=0.0f&&isfinite(next)&&next>=0.0f;
            ring[pos]=next;
        }
        sum=0.0f;
    }
""" + finish
    if shader.count(old) != 1:
        raise RuntimeError("checked packed projection source anchor changed")
    replacement = """    if(d!=4){ok[i]=0;return;}
    bool valid=true;
    int previous_group=0;
    float s0=0.0f,s1=0.0f,s2=0.0f,s3=0.0f,s4=0.0f,s5=0.0f,s6=0.0f,s7=0.0f;
    for(;rank<end;++rank){
""" + edge.replace("group<g||group>=2*d", "group<previous_group||group>=8") + """
        if(!present[group]){ok[i]=0;return;}
""" + row + """
        if(sp[t*n+source]){
            float weight=weights[row];
            switch(group){
"""
    for g in range(8):
        replacement += f"                case {g}:s{g}=s{g}+weight;break;\n"
    replacement += """            }
        }
        previous_group=group;
    }
    // The eight target/group cells are distinct. Flush in original group
    // order, including globally-present local gaps and signed-zero changes.
"""
    for g in range(8):
        ring = "pi" if g % 2 else "pe"
        replacement += f"""    if(present[{g}]){{
        int pos=((start+t+{1+g//2})%4)*n+i;
        float next={ring}[pos]+s{g};
        valid=valid&&isfinite(s{g})&&s{g}>=0.0f&&isfinite(next)&&next>=0.0f;
        {ring}[pos]=next;
    }}
"""
    replacement += finish
    return source[:start] + shader.replace(old, replacement) + source[end:]
