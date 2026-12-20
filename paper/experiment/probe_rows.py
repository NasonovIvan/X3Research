# Saved only in diagnostic calls. No changes to the recurrent computation.
capture=None
def canonical(ids,rows,pos,read):
    joint=read(rows,pos)
    n=ids.size(0)
    if rows.numel()==n:return joint
    q=rows.numel()//n
    a=read(rows[::q].contiguous(),pos[::q].contiguous())
    if capture is not None:capture.append(joint[::q].contiguous())
    joint=joint.clone()
    joint[::q]=a
    return joint
