def choose(traces):
    loads=[]
    for side in ('left','right'):
        loads.append(next(load for _,load,displacement in traces[side] if displacement>=.08))
    left,right=loads
    return round(100*(right-left)/(right+left))
