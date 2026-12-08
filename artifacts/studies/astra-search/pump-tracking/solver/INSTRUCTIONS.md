# Identify pump A's strokes

Two continuously running pumps share a fixture. A sensor on the fixture records their combined response in one channel. Report the center tick of every stroke of pump A strictly after calibration, through last_tick inclusive. Submit a single JSON array of increasing integer ticks. The grader requires all timestamps exactly, including strokes simultaneous with pump B.

One tick is 10 ms. Each pump's strokes lie on integer ticks. The minimum and maximum intervals between its successive strokes and the maximum absolute change between two consecutive intervals are given in instrument.json. These bounds are inclusive and apply throughout the recording. The segment begins during operation. Both pumps continue to run past its end. calibration.json lists every pump A stroke center from tick 0 through calibration_end inclusive.

Each stroke adds the same calibrated response in instrument.json, centered on its stroke tick. Responses add linearly, including overlaps. The digitized signal is noiseless and has zero baseline. The recorded segment contains the full response of every stroke centered from tick 0 through last_tick and no contribution from strokes outside that interval. The three extra samples at the end capture the response tail. Use any computational method.
