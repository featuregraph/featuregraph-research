# Hidden Tiles

Each nonzero cell belongs to one four-cell piece. The catalog consists of
L and S tetrominoes, including rotated and reflected copies. Each piece
contains exactly one colored marker. Recolor the other three cells in each
piece using that marker's color. Keep background cells at zero. The same
marker color may occur in adjacent pieces.

The demonstration with two touching same-color pieces admits several
catalogs when considered alone. The other demonstration constrains the
catalog differently. The reference tests every singleton and pair of the
five free tetrominoes for compatibility with both input/output pairs.
Only L+S fits both. This is uniqueness within that specified hypothesis
family.

With the inferred catalog, the reference independently enumerates exact
covers of each test input. Every test has one partition. The generator
selects boards where minimum-option cell search still branches and validates
the recovered boards against independently planted answers. Node counts
include proving uniqueness and are specific to the traversal implemented here.

Run these commands from the hidden-tiles directory.

    python arc-packing-author/build.py
    python arc-packing-author/score.py arc-packing-author/reference-predictions.json arc-packing-author/answers.json

The solver packet contains the two demonstration pairs and three test
inputs. The first Astra submission and exact-match score are in the sibling astra directory.
