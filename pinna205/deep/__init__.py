"""The surface line: DiffusionNet members on the ear mesh that refine the stage-A prior.

A network reads geometric features of the cropped ear surface, and for some members the stage-A prior as one
heatmap channel per landmark, and places every landmark on the surface. Several members, trained with
different recipes and seeds, are combined per landmark with a weighted geometric median.

    operators  Laplacian eigenbasis, masses and tangent gradients of a mesh, computed once and cached
    model      the network and its two heads
    data       per-ear tensors, augmentation, canonical pose, prior repair, the synthetic pool
    registry   the families of training recipes and the members built from them
    ensemble   combination of the members and the bundle used at inference
"""
