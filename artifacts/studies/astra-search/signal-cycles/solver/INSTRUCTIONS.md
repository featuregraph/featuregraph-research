# Mark completed cycles in one instrument recording

The CSV contains one synthetic signal sampled at 100 Hz. Each integer sample index is global. The JSON stretch list uses inclusive start and exclusive stop. All cycles in a stretch are complete.

Return one timestamp per completed cycle. Place it at the **last positive crest belonging to that cycle**. The first three stretches have demonstration labels. Infer how the instrument's cycles are grouped from these labels and predict the final seven stretches. You may use any method.

Submit one JSON object keyed by the seven test stretch IDs. Each value is a strictly increasing list of integer sample indices. To pass, every stretch must have the correct number of marks and every mark must be within two samples of its target. Extra or missing marks fail the task.
