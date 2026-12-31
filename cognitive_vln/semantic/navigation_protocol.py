"""Export identifiers shared with the training reader without simulator dependencies."""

NAVIGATION_PROTOCOL = "navigation_only_geometry_semantics_v1"
REGION_POLICY = "bound_nodes_then_geometry_v1"
PRUNING_POLICY = "bounded_reflectors_and_nearby_names_v1"
OFFICIAL_PROTOCOL = "official_mp3d_training_map_v8"
OFFICIAL_PRUNING_POLICY = "landmarks_without_background_surfaces_v2"

NAVIGATION_POLICIES = dict(
    navigation_map_protocol=NAVIGATION_PROTOCOL,
    navigation_region_policy=REGION_POLICY,
    navigation_pruning_policy=OFFICIAL_PRUNING_POLICY,
)
