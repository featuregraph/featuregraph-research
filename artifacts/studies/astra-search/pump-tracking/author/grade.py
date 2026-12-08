import json
import sys
from pathlib import Path

def grade(pred,truth):
    valid = (type(pred) is list and all(type(t) is int for t in pred)
             and all(x<y for x,y in zip(pred,pred[1:])))
    if not valid:
        return {'pass':False,'error':'Expected a strictly increasing list of integer ticks'}
    return {'pass':pred==truth,'expected':len(truth),'submitted':len(pred),
            'matched':len(set(truth)&set(pred)),
            'missing':sorted(set(truth)-set(pred)), 'extra':sorted(set(pred)-set(truth))}

if __name__=='__main__':
    predictions,truth=[json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    print(json.dumps(grade(predictions,truth),indent=2))
