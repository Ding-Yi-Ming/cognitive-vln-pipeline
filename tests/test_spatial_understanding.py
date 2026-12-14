from cognitive_vln.semantic.spatial_understanding import PROMPT

def test_joint_prompt_uses_program_leaf_ids_and_separate_validators():
    assert "scope_0000.r001" in PROMPT
    assert "threshold_pixels" in PROMPT
    assert "portal_allowed_refs" in PROMPT
    assert "Do not assert traversability or motion" in PROMPT
