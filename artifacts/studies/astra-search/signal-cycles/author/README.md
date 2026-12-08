# Reproducing the signal-cycle prototype

Run these commands from the signal-cycles directory using Python with NumPy, SciPy and Matplotlib.

    python author/generate.py
    python author/evaluate.py
    python author/grade.py author/reference-predictions.json author/answers.json
    python author/plot.py

The generator labels the last crest of each scheduled event before adding drift and noise. Both shoulders of a double and consecutive independent cycles can reach the local floor. Independent cycles spend longer there. The signal represents an invented instrument.

The reference extracts candidate crests using a three-sample moving average and prominence of 0.35. Between successive crests it measures the fraction of raw samples within the lowest quarter of the excursion from the valley floor to the smaller crest. It fits one threshold halfway between the two empirical class bounds on the three calibration stretches. The last crest is labeled because every stretch ends with a complete cycle. The generator, schedule and hidden labels supply no features to this estimator. The matched-pair audit uses the schedule after prediction.

The baseline submits peaks of a centered boxcar moving average. The sweep covers every odd width from 1 through 101 samples and seven prominence thresholds. Its extra and missing columns use one-to-one event matching within two samples. A misplaced peak can count once in each column. The calibration-selected setting minimizes extra plus missing calibration marks, with ties broken by smaller width then lower prominence.

The test stretches are later parts of the same simulated recording. The constructed gap patterns span a small set of spacings. This checks the proposed ambiguity under controlled conditions. Generalization to new instruments, the need for adaptive smoothing, and difficulty for frontier models require separate tests.
