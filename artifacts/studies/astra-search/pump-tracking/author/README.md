# Two-pump tracking prototype

Run these commands from the pump-tracking directory with Python 3. The scripts use its standard library.

    python author/build.py
    python author/track.py solver > predictions.json
    python author/grade.py predictions.json author/answers.json

build.py selects the first seeded recording satisfying the fixed criteria in its build function, before any model trial. It writes a single synthetic trace, the A-only calibration list, both simulated stroke trains, and the expected held-out A ticks.

track.py reads only the solver files when run as a standalone solver. For a noiseless additive trace the leading nonzero coefficient of the known pulse fixes the stroke multiplicity successively. For each recovered tick, the tracker tries all ways of assigning its multiplicity to the pumps and prunes histories that violate interval, interval-change, or continuation bounds. The two histories before calibration ends are determined from the complete A labels and the decoded multiplicities. The enumerator retains complete paths so that distinct answers cannot be accidentally merged. build.py checks that its unique result agrees independently with the simulated schedules.

The local ambiguity diagnostic compares raw sample slices including eight ticks of context on either side of a crest pair. The intervals are near local reversals of the pumps' relative period order. The greedy baseline takes the admissible assignment with the smallest change in its assigned pump's period at each observation, breaking ties in favor of assigning to A. It can reach a dead end because it discards other candidates. The longest observed false prefix measures the elapsed ticks from first disagreement with the scheduled A identity through the last observation at which that competing assignment was still feasible. Only retrospective tracking of this fixed trace is scored.
