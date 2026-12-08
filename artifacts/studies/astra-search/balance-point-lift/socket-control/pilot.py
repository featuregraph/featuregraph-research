"""Mirrored concealed-socket comparison. Units are SI; z=0 is the rim."""
import csv
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
DT = 0.0005
HORIZON = 4.0
AXIAL_LIMIT = 4.0
SEAT_DEPTH = 0.011
HOLD_TIME = 0.100
START_TIP = 0.003
START_SEARCH = 0.25
SPEED = 0.012
SPAN = 0.007

def model(offset, friction):
    left = offset - 0.0025
    right = offset + 0.0025
    wall = 0.025
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option timestep="{DT}" gravity="0 0 0" integrator="implicitfast" cone="elliptic"/>
      <default><geom friction="{friction} 0.002 0.0001" solref="0.003 1"/></default>
      <worldbody>
        <geom type="box" pos="{(-wall+left)/2} 0 -0.007" size="{(wall+left)/2} 0.015 0.007"/>
        <geom type="box" pos="{(wall+right)/2} 0 -0.007" size="{(wall-right)/2} 0.015 0.007"/>
        <geom type="box" pos="0 0 -0.015" size="{wall} 0.015 0.001"/>
        <body pos="0 0 {START_TIP+0.0015}">
          <joint name="x" type="slide" axis="1 0 0" damping="0.6"/>
          <joint name="z" type="slide" axis="0 0 1" damping="4"/>
          <geom name="pin" type="capsule" fromto="0 0 0 0 0 0.012" size="0.0015" mass="0.025"/>
        </body>
      </worldbody>
      <actuator>
        <motor joint="x" ctrllimited="true" ctrlrange="-0.4 0.4"/>
        <motor joint="z" ctrllimited="true" ctrlrange="-0.32 0.32"/>
      </actuator>
    </mujoco>""")

def sweep(t):
    distance = max(0,t-START_SEARCH)*SPEED
    return SPAN - abs((distance+SPAN)%(4*SPAN)-2*SPAN)

class Controller:
    def __init__(self,mode):
        self.mode = mode
        self.hold_x = None
        self.contact_time = None

    def target(self,t,x,tip,force):
        if self.mode=='straight':
            return 0.0
        if self.mode=='sweep':
            return sweep(t)
        if self.contact_time is None:
            if force>0.1:
                self.contact_time = t
            return 0.0
        if tip < -0.0005 and self.hold_x is None:
            self.hold_x = x
        if self.hold_x is not None:
            return self.hold_x
        # Start from detected contact, probe right, then reverse if no entry.
        elapsed = max(0,t-self.contact_time-0.15)
        return sweep(START_SEARCH+elapsed)

def run(mode,offset,friction):
    m=model(offset,friction)
    d=mujoco.MjData(m)
    pin=m.geom('pin').id
    wrench=np.zeros(6)
    policy=Controller(mode)
    peak=0.0
    hold=0
    trace=[]
    for step in range(round(HORIZON/DT)+1):
        mujoco.mj_forward(m,d)
        signed_force=0.0
        for i in range(d.ncon):
            contact=d.contact[i]
            mujoco.mj_contactForce(m,d,i,wrench)
            sign=int(contact.geom2==pin)-int(contact.geom1==pin)
            signed_force+=sign*float(contact.frame.reshape(3,3)[:,2]@wrench[:3])
        force=abs(signed_force)
        x,z=map(float,d.qpos)
        tip=z+START_TIP
        t=step*DT
        peak=max(peak,force)
        if step%20==0:
            trace.append((round(t,6),x,tip,force))
        hold=hold+1 if tip<=-SEAT_DEPTH else 0
        if not np.all(np.isfinite([x,tip,force])):
            raise ValueError('Nonfinite state')
        if force>AXIAL_LIMIT or hold>=round(HOLD_TIME/DT):
            break
        # All three policies share this bounded horizontal servo and axial preload.
        target=policy.target(t,x,tip,force)
        d.ctrl[:]=[np.clip(600*(target-x)-3*d.qvel[0],-.4,.4),-.32]
        mujoco.mj_step(m,d)
    return {'controller':mode,'offset_mm':round(offset*1000,4),'friction':friction,
            'pass':bool(hold>=round(HOLD_TIME/DT) and peak<=AXIAL_LIMIT),
            'end_time_s':round(t,4),'peak_axial_N':round(peak,5),
            'final_depth_mm':round(-tip*1000,4)},trace

if __name__=='__main__':
    assert (mujoco.__version__,np.__version__)==('3.8.0','2.4.4')
    rows=[]
    traces={}
    for offset in [0.004,-0.004,0.0035,-0.0035,0.005,-0.005]:
        for mu in (0.15,0.25,0.35):
            for mode in ('straight','sweep','feedback'):
                row,trace=run(mode,offset,mu)
                rows.append(row)
                if abs(offset)==0.004 and mu==0.25:
                    traces[f'{mode}_{offset*1000:+.0f}mm']=trace
    with (ROOT/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (ROOT/'nominal-traces.json').write_text(json.dumps({'columns':['t_s','x_m','tip_z_m','axial_N'],'traces':traces},separators=(',',':')))
    for mode in ('straight','sweep','feedback'):
        subset=[r for r in rows if r['controller']==mode]
        print(mode,sum(r['pass'] for r in subset),len(subset),[r for r in subset if abs(r['offset_mm'])==4 and r['friction']==.25],flush=True)
