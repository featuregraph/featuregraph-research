"""Fit the recovery rule on labeled stretches, then grade and audit fixed-window peak detectors."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from grade import grade

BASE = Path(__file__).resolve().parents[1]
def read(name):
    return json.loads((BASE/name).read_text())
def save(name,obj):
    (BASE/'author'/name).write_text(json.dumps(obj,indent=2)+'\n')
signal = np.loadtxt(BASE/'solver/recording.csv', delimiter=',',skiprows=1,usecols=1)
demo = read('solver/demonstrations.json')
spans = {r['id']:(r['start'],r['stop']) for r in read('solver/stretches.json')}
def peaks(k,window,prom):
    a,b = spans[k]
    smooth = uniform_filter1d(signal[a:b],window,mode='nearest')
    return a + find_peaks(smooth,prominence=prom)[0]

def dwell(left,right):
    valley = signal[left:right+1]
    floor = min(valley)
    level = floor + .25*(min(valley[0],valley[-1])-floor)
    return float(np.mean(valley<=level))

features = {k:peaks(k,3,.35) for k in spans}
classes = {False:[],True:[]}
for k,targets in demo.items():
    for left,right in zip(features[k],features[k][1:]):
        is_end = any(abs(left-t)<=2 for t in targets)
        classes[is_end].append(dwell(left,right))
lo,hi = max(classes[False]),min(classes[True])
assert lo<hi
threshold = (lo+hi)/2
def predict(k):
    p = features[k]
    return [int(left) for left,right in zip(p,p[1:]) if dwell(left,right)>threshold]+[int(p[-1])]
pred = {k:predict(k) for k in spans if k not in demo}
save('reference-predictions.json',pred)
# The hidden targets are opened only after predictions are fixed.
truth = read('author/answers.json')
def errors(predicted, expected):
    i=j=matched=0
    while i<len(predicted) and j<len(expected):
        delta=predicted[i]-expected[j]
        if abs(delta)<=2:
            matched+=1
            i+=1
            j+=1
        elif delta<0:
            i+=1
        else:
            j+=1
    return len(predicted)-matched,len(expected)-matched
rows = []
with (BASE/'author/window-sweep.csv').open('w') as fp:
    writer=csv.writer(fp)
    writer.writerow(['width','prominence','calibration_extra','calibration_missing','test_extra','test_missing','test_stretches_passed'])
    for width in range(1,102,2):
        for prominence in (.05,.10,.20,.35,.50,.65,.80):
            preds={k:peaks(k,width,prominence).tolist() for k in spans}
            def totals(labels):
                pairs=[errors(preds[k],y) for k,y in labels.items()]
                return sum(a for a,b in pairs),sum(b for a,b in pairs),pairs.count((0,0))
            a,b,_=totals(demo)
            c,d,n=totals(truth)
            rows.append((width,prominence,a,b,c,d,n))
            writer.writerow(rows[-1])
# Calibration-only selection. Ties prefer the narrower filter and lower prominence.
best=min(rows,key=lambda r:(r[2]+r[3],r[0],r[1]))
schedule=read('author/schedule.json')
pairs=[(dwell(l,r),s) for k in truth for l,r,s in schedule[k]]
out={'reference':grade(pred,truth),'calibration':grade({k:predict(k) for k in demo},demo),
     'test_cycles':sum(map(len,truth.values())),'sample_count':len(signal),
     'calibration_bounds':[lo,hi],'threshold':threshold,'matched_gap_pairs':len(pairs),
     'correct_pair_decisions':sum((x>threshold)==s for x,s in pairs),
     'baseline_settings':len(rows),'baseline_passes':sum(r[6]==len(truth) for r in rows),
     'calibration_selected_baseline':best,'lowest_test_error':min(r[4]+r[5] for r in rows),
     'example_widths':[r for r in rows if r[0] in (3,51) and r[1]==.35]}
save('audit.json',out)
print(json.dumps(out))
