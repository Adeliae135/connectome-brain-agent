"""Pure fixed-shape group projection shared by probe and prepared runtime."""

def make_group_projection(groups, count):
    """Use the exact stable prepared dense group partition, return fresh sums.

    Nothing touches a pending ring. Weights are supplied each step (fixed
    [edge] or emission-time learned [batch,edge]); no cached learned values.
    """
    static=tuple((rows,pre,post) for _,_,rows,pre,post,_ in groups)

    def project(emitted,weights):
        batch=emitted.shape[0]
        out=[]
        for rows,pre,post in static:
            local=weights.index_select(weights.ndim-1,rows)
            increments=emitted.index_select(1,pre).to(weights.dtype)*local
            dest=weights.new_zeros((batch,count))
            dest.index_add_(1,post,increments)
            out.append(dest)
        return tuple(out)
    return project

