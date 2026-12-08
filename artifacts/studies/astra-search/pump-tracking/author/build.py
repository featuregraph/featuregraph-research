import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

from track import track,decode

root=Path(__file__).resolve().parents[1]
spec=dict(period_min=20,period_max=42,max_period_change=3,calibration_end=170,last_tick=2300,response=[2,5,8,10,8,5,2])
end=spec['last_tick']
def generate(seed):
    rng=random.Random(seed)
    trains=[]
    for k in (0,1):
        times=[rng.randint(5,22)]
        phase=rng.uniform(-.5,.5)
        offset=rng.uniform(-1,1)
        p=37 if k==0 else 25
        for _ in range(150):
            t=times[-1]
            target=31+(1-2*k)*7*math.cos(t/165+phase)+offset+2*math.sin(t/63+phase)
            step=max(-3,min(3,round(target-p)+rng.choice([-1,0,0,1])))
            p=max(20,min(42,p+step))
            if t+p>end:
                break
            times.append(t+p)
        trains.append(times)
    return trains

def find_example(a,b,wave,counts):
    # Locate matching isolated pairs after local period order has reversed.
    period_a=period_b=None
    old_sign=None
    crossed=-1000
    pairs={}
    for t in sorted(counts):
        if t in a and a.index(t)>0:
            period_a=t-a[a.index(t)-1]
        if t in b and b.index(t)>0:
            period_b=t-b[b.index(t)-1]
        if not period_a or not period_b:
            continue
        sign=(period_a>period_b)-(period_a<period_b)
        if sign and old_sign and sign!=old_sign:
            crossed=t
        if sign:
            old_sign=sign
        if t<spec['calibration_end'] or t-crossed>100 or counts[t]!=1:
            continue
        for gap in range(5,13):
            u=t+gap
            if counts[u]!=1 or (t in a)==(u in a):
                continue
            if not (t>12 and u+12<len(wave)):
                continue
            window=tuple(wave[t-8:u+9])
            key=(gap,window)
            for v,first_a in pairs.get(key,[]):
                if first_a!=(t in a) and v+gap+16<t:
                    return dict(first_pair=[v,v+gap],second_pair=[t,u],first_is_A=[first_a,t in a],
                                window_length=len(window),margin_ticks=8)
            pairs.setdefault(key,[]).append((t,t in a))
    return None

def save(name,obj):
    (root/name).write_text(json.dumps(obj,indent=2)+'\n')

def build():
    for seed in range(10000):
        a,b=generate(seed)
        counts=Counter(a+b)
        if not any(n==2 and t>spec['calibration_end'] for t,n in counts.items()):
            continue
        # Guard bands contain the whole response, including tail outside last allowed tick.
        wave=[0]*(end+4)
        for t,n in counts.items():
            for j,w in enumerate(spec['response']):
                wave[t+j-3]+=n*w
        cal=[t for t in a if t<=spec['calibration_end']]
        states,audit=track(counts,cal,spec,end,truth=set(a))
        if len(states)!=1 or audit['longest_observed_false_prefix_ticks']<60:
            continue
        pair=find_example(a,b,wave,counts)
        if not pair or track(counts,cal,spec,end,greedy=True)[0]:
            continue
        assert decode(wave,spec['response'])==counts
        assert list(states[0][0])==a and list(states[0][1])==b
        save('solver/instrument.json',spec)
        save('solver/calibration.json',cal)
        with (root/'solver/recording.csv').open('w') as f:
            writer=csv.writer(f)
            writer.writerow(['tick','signal'])
            writer.writerows(enumerate(wave))
        save('author/ground-truth.json',{'A':a,'B':b})
        save('author/answers.json',[t for t in a if t>spec['calibration_end']])
        audit.update(seed=seed,complete_feasible_histories=len(states),identical_windows=pair,
                     exact_coincidences=sum(n==2 and t>spec['calibration_end'] for t,n in counts.items()),
                     greedy_complete=False)
        save('author/audit.json',audit)
        print(audit)
        break
    else:
        raise RuntimeError('No qualifying instance')
if __name__=='__main__':
    build()
