import csv
import json
import random
from pathlib import Path
import mujoco
import numpy as np
from fixture import simulate_probe,lift
from reference import choose

ROOT=Path(__file__).resolve().parents[1]
def save(path,value):
    (ROOT/path).write_text(json.dumps(value,separators=(',',':'))+'\n')
def write_rows(path,rows):
    with (ROOT/path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def grade(pred,cases):
    if not isinstance(pred,dict) or pred.keys()!=cases.keys():
        return {'pass':False,'error':'Expected one coordinate per case.'}
    results={}
    for key,(mass,offset) in cases.items():
        x=pred[key]
        if type(x) is not int or not -50<=x<=50:
            results[key]={'passed':False,'error':'Invalid coordinate'}
        else:
            results[key]=dict(clamp_mm=x,**lift(mass,offset/1000,x))
    return {'pass':all(r['passed'] for r in results.values()),'cases':results}

def main():
    assert (mujoco.__version__,np.__version__)==('3.8.0','2.4.4')
    rows=[]
    for offset in [-30,30]:
        for x in range(-50,51):
            rows.append(dict(center_mm=offset,clamp_mm=x,**lift(.8,offset/1000,x)))
    write_rows('author/clamp-map.csv',rows)
    regions={str(x):[r['clamp_mm'] for r in rows if r['center_mm']==x and r['passed']] for x in (-30,30)}
    trials=[(mass,sgn*x) for mass,x in [(.8,30),(.62,17),(1.16,38),(.95,24),(.73,34),(1.04,11)] for sgn in (-1,1)]
    rng=random.Random(602035)
    rng.shuffle(trials)
    cases={f'{rng.getrandbits(40):010x}':case for case in trials}
    traces={key:{side:simulate_probe(mass,offset/1000,sign) for side,sign in [('left',-1),('right',1)]} for key,(mass,offset) in cases.items()}
    reference={k:choose(t) for k,t in traces.items()}
    swapped={k:choose({'left':t['right'],'right':t['left']}) for k,t in traces.items()}
    save('solver/cases.json',traces)
    save('author/conditions.json',cases)
    save('author/reference-predictions.json',reference)
    out={'nominal_passing_coordinates_mm':regions,'reference':grade(reference,cases),
         'reversed_probes':grade(swapped,cases),'fixed_center':grade(dict.fromkeys(cases,0),cases)}
    save('author/audit.json',out)
    print(regions)
    for k in ('reference','reversed_probes','fixed_center'):
        print(k,sum(r['passed'] for r in out[k]['cases'].values()),'/',len(cases))
    assert set(regions['-30']).isdisjoint(regions['30']) and all(regions.values()) and out['reference']['pass']
    assert not any(r['passed'] for r in out['reversed_probes']['cases'].values())
if __name__=='__main__':
    import sys
    if len(sys.argv)==2:
        print(json.dumps(grade(json.loads(Path(sys.argv[1]).read_text()),json.loads((ROOT/'author/conditions.json').read_text())),indent=2))
    else:
        main()
