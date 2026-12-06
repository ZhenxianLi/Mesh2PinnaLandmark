"""Acoustic validation of the remaining landmark error with boundary-element simulations on HUTUBS heads.

The head of a subject is meshed for the solver (`mesh`), the pinna is displaced by a smooth field built from
landmark displacements (`warp`), every variant is solved with NumCalc of Mesh2HRTF (`numcalc`) on the
directions of `grid`, and the results are compared with each other and with the measured and simulated HRTFs
of HUTUBS (`sofa`, `spectra`). The ears of the study are chosen by the registered rule of `design`.
Everything inside the package is in mm, except the inputs of NumCalc and the SOFA positions, which are in
metres.
"""
