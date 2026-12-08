"""Decode the shared pulse response and enumerate every admissible identity history."""
from collections import Counter
from pathlib import Path
import csv
import json

def read(path):
    return json.loads(Path(path).read_text())

def load_recording(path):
    with Path(path).open() as f:
        return [int(row['signal']) for row in csv.DictReader(f)]

def decode(wave, kernel):
    residual = wave.copy()
    counts = Counter()
    for t in range(len(wave)):
        if residual[t] == 0:
            continue
        count, rem = divmod(residual[t], kernel[0])
        if rem or count not in (1,2) or t+len(kernel)>len(wave):
            raise ValueError('Incompatible response')
        for j,w in enumerate(kernel):
            residual[t+j] -= count*w
        counts[t+len(kernel)//2] = count
    return counts

def admissible(history, t, spec):
    p = t-history[-1]
    return (spec['period_min'] <= p <= spec['period_max']
            and abs(p-(history[-1]-history[-2])) <= spec['max_period_change'])

def can_continue(history, t, spec):
    last_period = history[-1]-history[-2]
    max_next = min(spec['period_max'], last_period+spec['max_period_change'])
    return history[-1]+max_next > t

def track(counts, calibration, spec, last, *, greedy=False, truth=None):
    stop = spec['calibration_end']
    a = tuple(calibration)
    aset = set(a)
    b = tuple(t for t in sorted(counts) if t<=stop and counts[t]-int(t in aset))
    states = [(a,b)]
    max_states = 1
    longest_delay = 0
    for t,count in sorted(counts.items()):
        if t<=stop:
            continue
        successors=[]
        for x,y in states:
            for put_x,put_y in ([(True,True)] if count==2 else [(True,False),(False,True)]):
                if put_x and not admissible(x,t,spec) or put_y and not admissible(y,t,spec):
                    continue
                nx=x+(t,) if put_x else x
                ny=y+(t,) if put_y else y
                if can_continue(nx,t,spec) and can_continue(ny,t,spec):
                    successors.append((nx,ny))
        if greedy and successors:
            def cost(state):
                return sum(abs(h[-1]-2*h[-2]+h[-3]) for h in state if h[-1]==t)
            successors=[min(successors,key=cost)]
        states=successors
        max_states=max(max_states,len(states))
        if truth is not None:
            for x,_ in states:
                different=truth.intersection(range(stop+1,t+1)).symmetric_difference(x[len(a):])
                if different:
                    longest_delay=max(longest_delay,t-min(different))
    states=[s for s in states if all(can_continue(h,last,spec) for h in s)]
    return states,{'peak_live_histories':max_states,'longest_observed_false_prefix_ticks':longest_delay}

if __name__=='__main__':
    import sys
    folder=Path(sys.argv[1])
    spec=read(folder/'instrument.json')
    counts=decode(load_recording(folder/'recording.csv'),spec['response'])
    states,_=track(counts,read(folder/'calibration.json'),spec,spec['last_tick'])
    outputs={tuple(t for t in a if t>spec['calibration_end']) for a,b in states}
    if len(outputs)!=1:
        raise ValueError('Scored identity is ambiguous or infeasible')
    print(json.dumps(list(outputs.pop())))
