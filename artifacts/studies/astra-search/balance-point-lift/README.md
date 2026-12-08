# When the load changes where the clamp must go

In our first MuJoCo pilot, a pin pressed against a plate produced identical force traces whether the socket was to the left or right. We expected a controller to use a probe to choose a direction. A fixed lateral sweep seated the pin in all 18 combinations of offset and friction. Constant downward force let it enter as soon as the sweep crossed the opening. We stopped at that baseline, before a model trial. [Socket simulation and results](socket-control/)

For the next pilot we gave the controller one decision it could not reverse. It had to pick a clamp position on a sealed beam before the supports retracted. We wanted to know whether we could establish that the hidden load changed which actions could succeed, then test whether a fresh model could use the measurements to choose one.

## Which clamp positions work?

We ran two 0.8 kg beams through the same lift. One had its center of mass 30 mm left of the midpoint, the other 30 mm right. We tested every permitted integer clamp coordinate from −50 to +50 mm on both beams, for 202 lifts.

| Center of mass | Passing clamp coordinates |
|---|---|
| −30 mm | −32, −31, −30, −29, −28 mm |
| +30 mm | +28, +29, +30, +31, +32 mm |

The two sets are disjoint. Even a solver that knew both sets in advance would have to distinguish the beams to pass both lifts. A lift passed if the beam stayed within 10° of level throughout. During the final 250 ms the carriage also had to maintain at least 50 mm of rise and both lower corners had to clear 30 mm. [Full clamp sweep](author/clamp-map.csv) · [Lift simulator](author/fixture.py)

## What the probes told the solver

Before each lift, the fixture probed upward directly over each support, 100 mm to either side of the midpoint. It increased force until the probed end rose 0.5 mm, recording elapsed time, force and displacement. On the right-heavy nominal beam, the final force was **2.865 N on the left and 5.250 N on the right**. The mirrored beam exchanged those values. [Solver instructions](solver/INSTRUCTIONS.md) · [Probe traces](solver/cases.json)

The ideal static relationship explains how much information the two measurements carry. At the onset of lift-off, the probe takes up the reaction previously carried by that support. With supports at $-L$ and $+L$, moment balance gives the horizontal center of mass as

$$
x = L\frac{F_{\mathrm{right}}-F_{\mathrm{left}}}{F_{\mathrm{right}}+F_{\mathrm{left}}}.
$$

The reference estimates the two forces at the first sample where local displacement reaches 0.08 mm and rounds the resulting coordinate to the nearest millimeter. The final samples occur later and give a slightly different estimate. For the right-heavy beam, using just those two endpoints gives +29 mm, inside its measured passing interval.

## What happened when we reversed the evidence?

The evaluation covered six mirrored pairs, including the nominal pair, with masses from 0.62 to 1.16 kg and center-of-mass offsets from 11 to 38 mm in magnitude. Each row below uses the same 12 lift conditions.

| How the coordinate was chosen | Successful lifts |
|---|---:|
| Always clamp at the midpoint | 0/12 |
| Reference after exchanging the left and right traces | 0/12 |
| Reference with the recorded side labels | 12/12 |
| Moment balance using only the two final forces | 12/12 |
| GPT-6.2 Astra, first submission | 12/12 |

Exchanging the traces reversed the reference’s command while leaving the physical load in place. Every previously successful lift failed. Astra received only the instructions and the probe traces and reported estimating support reactions at lift-off. Its submitted coordinate matched the simulated center of mass to the millimeter in all 12 cases. [Reference and controls](author/audit.json) · [Final-force baseline](author/final-force-baseline.json) · [Astra submission](astra/predictions.json) · [Grader output](astra/score.json)

The socket and beam illustrate two distinct experimental outcomes. In the socket, one motion succeeded on both sides. In the beam, measuring the load mattered, but the fixture had already chosen where to probe, how to ramp the force, and when to stop. Two numbers per beam were enough. A future test of measurement selection would have to give the controller that decision too.

## Scope and reproduction

These are deterministic, noiseless planar simulations. Each beam probe starts from a settled state. Clamp engagement and support retraction are idealized, and the lift runs in a separate simulation phase. We tested one fresh Astra session on the beam with local computation allowed and file access restricted by instruction in a shared filesystem. These results describe the listed simulated cases and a single submission.

Use Python 3.13, MuJoCo 3.8.0 and NumPy 2.4.4. From this directory, run the following in a disposable checkout. The first and last commands regenerate data files in place.

```sh
python author/pilot.py
python author/pilot.py astra/predictions.json
python author/endpoint.py > /tmp/beam-endpoint-predictions.json
python author/pilot.py /tmp/beam-endpoint-predictions.json
python socket-control/pilot.py
```

The beam generator writes the nominal sweep, test conditions, solver traces and reference controls. The grading commands rerun MuJoCo for the supplied clamp coordinates. The socket script reproduces all 54 rollouts across three controllers. Both pilots were run locally outside the assignment submission harness.
