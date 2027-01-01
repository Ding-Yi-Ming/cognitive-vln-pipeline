"""Export identifiers shared with the training reader without simulator dependencies."""

NAVIGATION_PROTOCOL = "navigation_only_geometry_semantics_v1"
REGION_POLICY = "bound_nodes_then_geometry_v1"
PRUNING_POLICY = "bounded_reflectors_and_nearby_names_v2"
OFFICIAL_PROTOCOL = "official_mp3d_training_map_v9"
OFFICIAL_SEMANTIC_POLICY = "mp3d_object_ground_surface_v10"
OFFICIAL_LANDING_METHOD = "measured_surface_same_floor_no_wall"
OFFICIAL_PRUNING_POLICY = "instance_surface_directional_landings_v3"

NAVIGATION_POLICIES = dict(
    navigation_map_protocol=NAVIGATION_PROTOCOL,
    navigation_region_policy=REGION_POLICY,
    navigation_pruning_policy=OFFICIAL_PRUNING_POLICY,
)
