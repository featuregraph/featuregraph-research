# Concealed socket pilot

Can axial force and pin depth guide insertion into a socket with unknown lateral offset? This standalone planar contact experiment compares straight insertion, a programmed lateral sweep, and probing with feedback. The pin translates in x and z with fixed orientation. The model represents the socket as a slot between two rigid walls above a rigid floor. The pin tip starts 3 mm above the rim. All policies use the same low-level x-position servo and 0.32 N downward preload. The sweep's lateral target depends only on elapsed time. The feedback controller detects contact from axial load and holds its measured lateral position once depth indicates entry.

## Protocol and results

A rollout passes after the tip stays at least 11 mm below the rim for 100 ms within 4 s. Axial load may never exceed 4 N before success. The nominal pair has socket offsets of ±4 mm and friction of 0.25. The full factorial comparison combines signed offsets of ±3.5, ±4 and ±5 mm with friction coefficients of 0.15, 0.25 and 0.35. Each case is deterministic. The stiffness, preload, force cap, time budget and sweep schedule are common across cases.

| Controller | Nominal successes | All successes | Worst peak axial load (N) |
|---|---:|---:|---:|
| Straight | 0/2 | 0/18 | 1.359 |
| Fixed sweep | 2/2 | 18/18 | 1.393 |
| Feedback probe | 2/2 | 18/18 | 1.359 |

Every fixed sweep seated within 1.959 s. The nominal straight-insertion traces agree sample for sample at the logged rate across mirrored offsets. A lateral scan covers both possible openings. Constant preload seats the pin when the scan crosses the opening. The feedback policy also succeeded, but success under these criteria did not require a controller to identify the side. The stop condition for the pilot was reached. No fresh model trial was run.

## Reproduction

Run `python pilot.py` from an environment with Python 3.13, MuJoCo 3.8.0, and NumPy 2.4.4. The pilot was run locally with assignment-lock wheels, outside the assignment grading harness. The simulation step is 0.5 ms. The solver checks the force cap and seat condition each step. The nominal trace file contains 10 ms snapshots, and results.csv contains full-step peak forces, final depths, outcomes, and termination times for all 54 rollouts. These simulated force limits and performance figures apply to this fixture.
