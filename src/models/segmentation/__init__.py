"""Campus path segmentation: detect walkable paths in aerial imagery (docs/models/segmentation.md).

prepare (imagery mosaic, OSM labels, block splits) -> baseline (LightGBM, own process) and
train (U-Net) -> evaluate (held-out blocks) -> vectorize (candidate lines) -> augment (a
separate graph copy with unconfirmed candidate edges) and audit (crops for a visual check).
"""
