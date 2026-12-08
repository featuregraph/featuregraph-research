# What made the search small?

*A research note on four first-attempt trials with GPT-6.2 Astra · December 7, 2026*

We wanted to design a problem that a frontier model would fail for an interesting reason. In one attempt, we gave it a signal from two simulated pumps. We could point to two stretches of the recording, identical sample for sample, where the correct labels were reversed. A person looking at either stretch in isolation had insufficient information to identify the pump. Astra labeled every stroke correctly.

Our last experiment started with an open problem in mathematics. Astra solved the finite task we gave it there, too. Looking back across the four trials, the most informative measurement was how many possibilities survived once the solver found a useful way to describe the problem.

## A finite question about an open problem

Can nine distinct positive perfect squares form a 3×3 grid whose three rows, three columns, and two diagonals all have the same sum? The existence of such a grid remains open. [Wolfram MathWorld, “Magic Square of Squares”](https://mathworld.wolfram.com/MagicSquareofSquares.html)

We kept the equal-sum condition and required the center and four corners to be squares. We bounded the center at 5,000² and let the four remaining cells be positive integers. Each incurred a penalty equal to its distance from the nearest perfect square. We asked for the minimum total penalty, a grid attaining it, and the number of admissible grids before minimization, counting rotations and reflections as equivalent. Zero would give an example resolving the open question.

Astra returned this grid. Bold entries are perfect squares.

| | | |
|---:|---:|---:|
| **27,889** | 9,265 | **25,921** |
| 19,057 | **21,025** | 22,993 |
| **16,129** | 32,785 | **14,161** |

Every line sums to 63,075. The upper middle entry, 9,265, is 49 above 96². The other three edge entries miss by 13, 111, and 24. That gives **197**, the lowest total penalty among **859** admissible grids up to symmetry. Our exhaustive reference search reproduced both numbers and found one minimizing grid up to symmetry. The positive minimum rules out a square of nine squares throughout the specified range of centers. Larger centers remain outside the search.

Why was the search manageable? Call the center *c* and the common line sum *S*. Adding the four lines through the center counts each outer cell once and the center four times. The three rows together count each cell once. Subtracting gives *4S − 3S = 3c*, so *S = 3c*. Opposite cells therefore sum to *2c*. If one corner is *r²*, its opposite must be *2c − r²*, which we can test for squareness with integer arithmetic. Two such corner pairs determine every remaining entry. Astra gave this reduction in its submission. It explains how the model could certify a global minimum with a short program.

## Three earlier attempts at making inference difficult

| Task | What we made difficult | What the trial showed |
|---|---|---|
| Hidden Tiles | Infer the hidden shapes from two examples, then assign each occupied cell to a tile. In the test grids, 56 of 63 colored markers admitted multiple local placements. | Astra inferred L-shaped and zigzag four-cell tiles and matched all three grids exactly. Once the shapes were known, requiring each cell to belong to exactly one tile made a direct search possible. |
| Single-signal cycles | Decide whether two nearby crests mark separate cycles or belong to one cycle. We included both interpretations at the same crest spacing. | All 357 tested combinations of moving-average width and peak prominence failed. Astra reported using the decay between crests. It found all 95 held-out cycles, with 88 marks exact and seven one sample off, within the two-sample tolerance. |
| Two-pump tracking | Recover pump A from one combined recording as the pumps changed speed. Two identical 29-sample windows assigned the first crest to opposite pumps. | A greedy tracker reached a dead end. Under the supplied timing bounds, at most two assignment histories remained feasible at once. Astra matched all 71 held-out strokes exactly, including four simultaneous strokes. |

The smoothing experiment changed how we interpreted baseline failure. Our calibration-selected detector found every true cycle and added 28 extra ones. Adjusting its window gave it different peaks, but it still treated every detected peak as an event. The demonstrations also showed how long the signal stayed near its floor between crests. A reference using that measurement passed. Sweeping 357 settings had tested one assumption about what constitutes a cycle.

The pump experiment exposed a different gap. One wrong assignment remained plausible for 60 ticks, or 0.6 seconds. That is a meaningful delay for a tracker making an immediate decision. Our task allowed the solver to read the whole recording. Carrying two candidate histories forward and eliminating one later was enough. The delay and the number of competing histories measured different aspects of the problem.

## What the trials establish

Each task received one fresh Astra attempt with local computation available. The solver received the task inputs and any supplied demonstrations or calibration. We checked the submission against held-out answers or an exhaustive reference. Access restrictions on the shared filesystem were delivered as instructions. We selected and revised tasks during development, so these four passes describe these instances. They do not estimate Astra’s success rate on a population of tasks. The mathematical reduction is visible in the submission; the signal-processing strategies are the solver’s own descriptions.

For a follow-up, I would test one variable before adding another rule. Give fresh model sessions matched sets of pump recordings with the same pulse shape, timing bounds, and output requirements. Vary how many competing histories survive and how long the wrong ones remain viable. Verify a unique answer for each recording before the trial. We could then locate the first stroke where the solver loses track of a pump and ask what evidence was available to recover its identity.

## Reproduce the trials

| Trial | Solver inputs | Reference | First submission and score |
|---|---|---|---|
| Hidden Tiles | [Grid pairs](hidden-tiles/arc-packing-solver/) | [Generator and grader](hidden-tiles/arc-packing-author/) | [Predictions and score](hidden-tiles/astra/) |
| Single-signal cycles | [Recording and labels](signal-cycles/solver/) | [Generation, grading, and window sweep](signal-cycles/author/) | [Predictions and timing audit](signal-cycles/astra/) |
| Two-pump tracking | [Recording and calibration](pump-tracking/solver/) | [Generator, tracker, and grader](pump-tracking/author/) | [Predictions and score](pump-tracking/astra/) |
| Bounded magic square | [Problem statement](magic-square/task.txt) | [Exhaustive search](magic-square/reference.py) | [Submitted grid, count, and penalty](magic-square/astra-submission.json) |

Run the magic-square search with `python magic-square/reference.py` from this directory. The other three reference folders contain their reproduction commands.

## Follow-up in MuJoCo

[When the load changes where the clamp must go](balance-point-lift/README.md) compares a concealed socket that a fixed sweep could seat with a sealed beam that required different clamp coordinates. It includes the force traces, the full nominal clamp sweep, and the scored Astra submission.
