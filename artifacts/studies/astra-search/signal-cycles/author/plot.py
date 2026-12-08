"""Plot two labeled calibration examples with exactly the same crest spacing."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]
signal=np.loadtxt(root/'solver/recording.csv',delimiter=',',skiprows=1,usecols=1)
pairs=json.loads((root/'author/schedule.json').read_text())['s01']
fig,axes=plt.subplots(1,2,figsize=(8.8,3.4),sharey=True,constrained_layout=True)
for ax,separate,title in zip(axes,[False,True],['One cycle, two crests','Two cycles, two crests']):
    l,r,_=next(p for p in pairs if p[1]-p[0]==36 and p[2]==separate)
    idx=np.arange(l-16,r+17)
    ax.plot((idx-l)/100,signal[idx],color='#285673',linewidth=2)
    ends=np.array([l,r] if separate else [r])
    ax.scatter((ends-l)/100,signal[ends],color='#ae412f',s=53,zorder=3,label='Labeled cycle mark')
    ax.set_title(title)
    ax.set_xlabel('Seconds from first crest')
    ax.grid(alpha=.18)
    ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Signal (arbitrary units)')
axes[1].legend(frameon=False,fontsize=9)
fig.savefig(root/'author/matched-recoveries.png',dpi=165)
