"""Generate a single synthetic 100 Hz recording. Labels come from the event schedule."""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N = 2200
rng = np.random.default_rng(43102)
samples = []
labels = {}
examples = {}
stretches = []
for block in range(10):
    signal = np.zeros(N)
    anchors = []
    events = []
    start = int(rng.integers(28, 62))
    # Both interpretations occur at each peak spacing in every block.
    patterns = [(gap, complete) for gap in (26, 36, 48) for complete in (True, False)]
    patterns.extend((int(rng.choice([26,36,48])), bool(rng.integers(2)))
                    for _ in range(rng.integers(1,5)))
    rng.shuffle(patterns)
    for gap, separate in patterns:
        if rng.random() < .35:
            width = int(rng.integers(10, 16))
            t = np.arange(-width,width+1)
            signal[start-width:start+width+1] = rng.uniform(.83,1.22)*(1+np.cos(np.pi*t/width))/2
            events.append(start)
            start += int(rng.integers(55,83))
        first = start
        second = first + gap
        a, b = rng.uniform(.83, 1.22, 2)
        left, right = rng.integers(9, 15, 2)
        t = np.arange(-left, 1)
        signal[first-left:first+1] = a * (1+np.cos(np.pi*t/left))/2
        t = np.arange(right+1)
        signal[second:second+right+1] = b * (1+np.cos(np.pi*t/right))/2
        # The two mechanisms reach the same floor. Only one settles before reloading.
        middle = (first + second)/2
        width = rng.uniform(.41, .50) if separate else rng.uniform(.88, 1.0)
        for t in range(first+1, second):
            center, height = (first, a) if t < middle else (second, b)
            phase = min(1, abs(t-center)/(gap/2*width))
            signal[t] = height*(1+np.cos(np.pi*phase))/2
        if separate:
            events.append(first)
        events.append(second)
        anchors.append([first,second,bool(separate)])
        start = second + int(rng.integers(55, 83))
    length = start + int(rng.integers(5, 16))
    assert length <= N
    offset = len(samples)
    idx = np.arange(offset, offset+length)
    noise = rng.normal(0,.006,length)
    observed = signal[:length] + .12*np.sin(idx/213) + .05*np.cos(idx/83) + noise
    samples.extend(observed)
    key = f's{block+1:02d}'
    labels[key] = [offset+int(t) for t in events]
    examples[key] = [[offset+int(a),offset+int(b),s] for a,b,s in anchors]
    stretches.append({'id':key,'start':offset,'stop':offset+length})
with (ROOT/'solver/recording.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow(['sample','signal'])
    writer.writerows((i, f'{x:.6f}') for i,x in enumerate(samples))
def save(path, obj):
    (ROOT/path).write_text(json.dumps(obj,indent=2)+'\n')
save('solver/stretches.json', stretches)
save('solver/demonstrations.json', {s['id']:labels[s['id']] for s in stretches[:3]})
save('author/answers.json', {s['id']:labels[s['id']] for s in stretches[3:]})
save('author/schedule.json',examples)
