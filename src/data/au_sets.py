"""
Canonical AU orderings for each dataset. The index a given AU occupies in
`au_labels` (in the manifest CSV) MUST match the order below, since the
classification head output dimension and per-AU reporting depend on it.

Edit / extend these lists if your label source uses a different AU subset.
"""

# 12 core AUs, standard for DISFA (intensity-derived occurrence via >=2 thresh)
DISFA_AUS = [1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26]

# 12 core AUs commonly reported for BP4D
BP4D_AUS = [1, 2, 4, 6, 7, 10, 12, 14, 15, 17, 23, 24]

# 9 driving-relevant AUs used for the naturalistic driving dataset in the paper
DRIVING_AUS = [4, 6, 7, 9, 12, 24, 26, 43, 45]

AU_SETS = {
    "disfa": DISFA_AUS,
    "bp4d": BP4D_AUS,
    "driving": DRIVING_AUS,
}


def get_au_set(name: str):
    try:
        return AU_SETS[name]
    except KeyError as e:
        raise ValueError(
            f"Unknown AU set '{name}'. Available: {list(AU_SETS.keys())}. "
            "Add a new entry to AU_SETS if you're using a custom AU subset."
        ) from e
