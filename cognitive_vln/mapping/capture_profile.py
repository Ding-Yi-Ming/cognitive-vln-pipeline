"""Independent mapping RGB profile; navigation sensors remain the official profile."""

def capture_sensors(cfg):
    """Return actual mapping sensor settings without mutating navigation settings."""
    sensors = dict(cfg["sensors"])
    mapping = cfg["mapping"]
    size = mapping.get("capture_rgb_resolution", sensors.get("rgb_resolution", 224))
    if type(size) is not int or size <= 0:
        # Preserve historical rectangular profiles when no override was requested.
        if "capture_rgb_resolution" in mapping:
            raise ValueError("mapping.capture_rgb_resolution must be a positive integer")
    if "capture_rgb_resolution" in mapping:
        depth = sensors.get("depth_resolution", 256)
        if not isinstance(depth, int) and depth[0] != depth[1]:
            raise ValueError("square capture RGB requires square depth for normalized projection")
    sensors["rgb_resolution"] = size
    sensors["panoramic"] = mapping.get("capture_panoramic", sensors.get("panoramic", False))
    sensors["mapping_range"] = mapping.get("range_sensor", {})
    return sensors

def image_tile(cfg):
    """Native square mapping RGB side length for evidence sheets."""
    size = capture_sensors(cfg)["rgb_resolution"]
    return size if isinstance(size, int) else max(size)
