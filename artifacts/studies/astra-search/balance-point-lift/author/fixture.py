"""Two planar MuJoCo phases with a standardized return to rest between operations."""
import math
import mujoco
import numpy as np

DT = .001
SUPPORT = .100
PIVOT_HEIGHT = .020

def body(mass, center):
    return f"""
    <inertial pos="{center} 0 0" mass="{mass}" diaginertia="{mass*.00012} {mass*.005} {mass*.005}"/>
    <geom type="box" size=".125 .012 .010"/>
    """

def simulate_probe(mass, center, side):
    x = side*SUPPORT
    xml=f"""<mujoco><option timestep="{DT}" integrator="implicitfast"/>
    <default><geom solref=".004 1" friction=".6 .001 .0001"/></default>
    <worldbody><geom type="sphere" size=".003" pos="-.1 0 -.003"/>
    <geom type="sphere" size=".003" pos=".1 0 -.003"/>
    <body pos="0 0 .01"><joint type="slide" axis="1 0 0"/>
    <joint type="slide" axis="0 0 1"/><joint type="hinge" axis="0 1 0"/>
    {body(mass,center)}<site name="probe" pos="{x} 0 0"/></body></worldbody>
    <actuator><general site="probe" gear="0 0 1 0 0 0"/></actuator></mujoco>"""
    m=mujoco.MjModel.from_xml_string(xml)
    d=mujoco.MjData(m)
    mujoco.mj_step(m,d,nstep=300)
    trace=[]
    for k in range(12001):
        d.ctrl[0]=k*DT*1.5
        mujoco.mj_forward(m,d)
        z=float(d.site_xpos[0,2])
        if k==0:
            start=z
        dz=(z-start)*1000
        if k%10==0:
            trace.append([round(k*DT,3), round(float(d.actuator_force[0]),4),round(dz,4)])
            if dz>=.5:
                return trace
        mujoco.mj_step(m,d)
    raise RuntimeError("lift-off missing")

def lift(mass,center,clamp_mm):
    x=clamp_mm/1000
    # At commitment the ideal carriage has locked at x. Supports retract,
    # and the force-free hinge is the only rotational connection to the beam.
    xml=f"""<mujoco><option timestep="{DT}" integrator="implicitfast"/>
    <worldbody><body name="head" pos="{x} 0 {.01+PIVOT_HEIGHT}">
    <joint name="lift" type="slide" axis="0 0 1" damping="60"/>
    <inertial pos="0 0 0" mass=".1" diaginertia=".00001 .00001 .00001"/>
    <body pos="{-x} 0 {-PIVOT_HEIGHT}">
    <joint type="hinge" pos="{x} 0 {PIVOT_HEIGHT}" axis="0 1 0" damping=".009"/>
    {body(mass,center)}
    <site pos="-.125 0 -.01"/><site pos=".125 0 -.01"/>
    </body></body></worldbody><actuator><position joint="lift" kp="10000"/></actuator></mujoco>"""
    m=mujoco.MjModel.from_xml_string(xml)
    d=mujoco.MjData(m)
    peak=0.
    minimum_clearance=1.
    minimum_rise=1.
    for k in range(1501):
        t=k*DT
        phase=min(1,t/0.9)
        rise=.055*(3*phase**2-2*phase**3)
        d.ctrl[0]=rise
        mujoco.mj_forward(m,d)
        peak=max(peak,abs(math.degrees(float(d.qpos[1]))))
        if t>=1.25:
            minimum_rise=min(minimum_rise,float(d.qpos[0]))
            minimum_clearance=min(minimum_clearance,float(np.min(d.site_xpos[:,2])))
        mujoco.mj_step(m,d)
    return dict(passed=peak<=10 and minimum_clearance>=.030 and minimum_rise>=.050,
                peak_tilt_deg=round(peak,5),hold_rise_mm=round(minimum_rise*1000,5),hold_clearance_mm=round(minimum_clearance*1000,5))
