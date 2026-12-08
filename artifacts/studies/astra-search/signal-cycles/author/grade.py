import json
import sys
from pathlib import Path

def grade(pred, truth):
    if type(pred) is not dict or pred.keys()!=truth.keys():
        return {'pass':False,'error':'Incorrect stretch IDs'}
    result = {}
    for k,y in truth.items():
        v = pred[k]
        result[k] = (type(v) is list and len(v)==len(y)
                     and all(type(i) is int for i in v)
                     and all(a<b for a,b in zip(v,v[1:]))
                     and all(abs(a-b)<=2 for a,b in zip(v,y)))
    return {'pass':all(result.values()),'stretches':result}

if __name__=='__main__':
    p, t = (json.loads(Path(a).read_text()) for a in sys.argv[1:])
    print(json.dumps(grade(p,t),indent=2))
