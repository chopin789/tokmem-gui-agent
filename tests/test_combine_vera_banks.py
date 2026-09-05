from scripts.combine_vera_banks import normalized_feature_layout


def test_normalizes_legacy_candidate_layout():
    legacy = {
        "proposal": [0, 512],
        "action": [1536, 1581],
        "ui_geometry": [1581, 1597],
    }
    explicit = {
        **legacy,
        "disagreement": [1597, 1605],
        "source_identity": [1605, 1613],
    }
    assert normalized_feature_layout(legacy, 1613) == explicit
    assert normalized_feature_layout(explicit, 1613) == explicit
