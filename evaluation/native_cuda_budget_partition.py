"""Stable-partition rewarded target budgets: check all rows, scale excitation only."""


def partitioned_budget_source(source):
    """Keep all checks and FP32 excitation order while skipping inhibitory re-visits.

    The alternate guarded layout is a stable excitatory/inhibitory partition
    of each canonical target row. The first pass checks each row and
    inhibitory weight exactly as the original second pass did; only the
    already-checked inhibitory suffix is omitted from the second loop.
    """
    a=source.index("__global__ void apply_budget(")
    b=source.index("\n}",a)+2
    kernel=source[a:b]
    old="""    float total=0.0f;
    for(int j=begin;j<end;++j){
        int row=rows[j];
        if(row<0||row>=s.e||target[row]!=i){valid[i]=false;return;}
        total=total+(inhibitory[row]?0.0f:weights[row]);
    }
    bool ok=isfinite(total);
    float factor=(total>c.budget&&reward[t]!=0.0f)?c.budget/(total>0?total:1.0f):1.0f;
    float result=0.0f;
    for(int j=begin;j<end;++j){
        int row=rows[j];bool inh=inhibitory[row];
        float w=inh?weights[row]:weights[row]*factor;
        weights[row]=w;
        ok=ok&&isfinite(w)&&(inh?w==original[row]:(w>=c.lo&&w<=c.hi));
        result=result+(inh?0.0f:w);
    }
    valid[i]=valid[i]&&ok&&isfinite(result)&&(result-c.budget<=c.tolerance);"""
    new="""    float total=0.0f;
    int exc_end=begin;
    bool seen_inh=false,inh_ok=true;
    for(int j=begin;j<end;++j){
        int row=rows[j];
        if(row<0||row>=s.e||target[row]!=i){valid[i]=false;return;}
        if(inhibitory[row]){
            seen_inh=true;
            float w=weights[row];
            inh_ok=inh_ok&&isfinite(w)&&w==original[row];
            total=total+0.0f;
        }else{
            if(seen_inh){valid[i]=false;return;}
            exc_end=j+1;
            total=total+weights[row];
        }
    }
    bool ok=isfinite(total)&&inh_ok;
    float factor=(total>c.budget&&reward[t]!=0.0f)?c.budget/(total>0?total:1.0f):1.0f;
    float result=0.0f;
    for(int j=begin;j<exc_end;++j){
        int row=rows[j];
        float w=weights[row]*factor;
        weights[row]=w;
        ok=ok&&isfinite(w)&&(w>=c.lo&&w<=c.hi);
        result=result+w;
    }
    valid[i]=valid[i]&&ok&&isfinite(result)&&(result-c.budget<=c.tolerance);"""
    if kernel.count(old)!=1:
        raise RuntimeError("checked CUDA budget order/weight anchors changed")
    return source[:a]+kernel.replace(old,new)+source[b:]


def partition_reference(post,inhibitory,ptr,rows):
    """Small independent stable-order checker for the exact layout contract."""
    n=len(ptr)-1;e=len(post)
    if n<=0 or len(inhibitory)!=e or len(rows)!=e or ptr[0]!=0 or ptr[-1]!=e:
        raise ValueError("invalid budget partition dimensions")
    if any(type(x) is not int or not 0<=x<n for x in post) or any(type(x) is not bool for x in inhibitory):
        raise ValueError("invalid canonical edge metadata")
    if list(rows)!=sorted(range(e),key=lambda r:post[r]):
        raise ValueError("original budget row identity/order changed")
    counts=[0]*n
    for p in post:counts[p]+=1
    check=[0]
    for count in counts:check.append(check[-1]+count)
    if list(ptr)!=check:raise ValueError("invalid target row boundaries")
    return sorted(range(e),key=lambda r:2*post[r]+int(inhibitory[r]))
