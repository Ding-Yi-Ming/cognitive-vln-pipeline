"""Material/shape risk routing for acquired RGB-D observations.

Attribute prompts are open-vocabulary SAM queries, not new canonical object
classes, and are not generated from test-scene annotations. The raw category
inventory is an offline audit only. Geometry must use measured sensor points.
"""
GLASS_TABLE_PROMPTS = {
    "glass table": "table",
    "glass coffee table": "coffee table",
    "glass dining table": "dining table",
}

# Whole object prompts only. Never promote a glass pane to a second cabinet,
# or a tabletop to a second table. Canonical names are unchanged.
MATERIAL_PROMPTS = {
    **{k:(v,"glass","horizontal") for k,v in GLASS_TABLE_PROMPTS.items()},
    "glass side table":("side table","glass","horizontal"),
    "glass desk":("desk","glass","horizontal"),
    "glass shelf":("shelf","glass","horizontal"),
    "glass countertop":("counter","glass","horizontal"),
    "glass cabinet":("cabinet","glass","vertical"),
    "glass display cabinet":("cabinet","glass","vertical"),
    "glass door cabinet":("cabinet","glass","vertical"),
    "glass wardrobe":("wardrobe","glass","vertical"),
    "glass shower enclosure":("shower","glass","vertical"),
    "glass aquarium":("aquarium","glass","vertical"),
    "glass display case":("cabinet","glass","vertical"),
    "glass picture frame":("picture frame","glass","vertical"),
    "glass vase":("vase","glass","compact"),
    "glass bottle":("bottle","glass","compact"),
    "glass jar":("jar","glass","compact"),
    "glass cup":("cup","glass","compact"),
    "glass bowl":("bowl","glass","compact"),
    "glass plate":("plate","glass","compact"),
    "glass pitcher":("pitcher","glass","compact"),
    "glass candle holder":("candle holder","glass","compact"),
    "glass ornament":("ornament","glass","compact"),
    "glass sculpture":("sculpture","glass","compact"),
    "glass trophy":("trophy","glass","compact"),
    "glass flowerpot":("flowerpot","glass","compact"),
    "transparent plastic jar":("jar","transparent_plastic","compact"),
    "transparent shower curtain":("shower curtain","transparent_plastic","thin"),
    "transparent plastic bottle":("bottle","transparent_plastic","compact"),
    "transparent plastic box":("box","transparent_plastic","compact"),
    "clear plastic cup":("cup","transparent_plastic","compact"),
    "glass chandelier":("chandelier","glass","thin"),
    "glass lamp":("lamp","glass","thin"),
    "glass ceiling light":("ceiling light","glass","thin"),
    "glass floor lamp":("floor lamp","glass","thin"),
    "glass table lamp":("table lamp","glass","thin"),
    "crystal chandelier":("chandelier","glass","thin"),
    "polished metal faucet":("faucet","specular","thin"),
    "stainless steel sink":("sink","specular","compact"),
    "stainless steel refrigerator":("refrigerator","specular","vertical"),
    "stainless steel dishwasher":("dishwasher","specular","vertical"),
    "reflective metal kettle":("kettle","specular","compact"),
}
# These categories intrinsically warrant review, but their name does not
# prove that every pixel is transparent or that a plane is the whole object.
INTRINSIC = {
    "mirror":("specular","vertical"),
    "aquarium":("glass","vertical"),
    "drinking glass":("glass","compact"),
    "chandelier":("unknown","thin"),
    "faucet":("unknown","thin"),
    "shower head":("unknown","thin"),
    "bird cage":("unknown","thin"),
    "clothes hanger":("unknown","thin"),
    "curtain":("unknown","thin"),
    "shower curtain":("unknown","thin"),
    "blind":("unknown","thin"),
    "blinds":("unknown","thin"),
    "bicycle":("unknown","thin"),
    "ladder":("unknown","thin"),
}
# Generic official labels omit material (notably table, cabinet, vase).
# Shape is a review cue only. It cannot replace a measured surface.
POTENTIAL = {
    **{k:"horizontal" for k in ("table","coffee table","dining table","side table","desk","shelf","counter")},
    **{k:"vertical" for k in ("cabinet","wardrobe","dresser","shower","picture frame","refrigerator","dishwasher","oven","microwave")},
    **{k:"compact" for k in ("cup","bottle","vase","jar","pitcher","bowl","plate","box","sink","kettle",
                               "candle holder","ornament","trophy","sculpture","flowerpot")},
    **{k:"thin" for k in ("lamp","floor lamp","table lamp","wall lamp","ceiling light","light fixture")},
}
# Structural glazing remains in the exploration hazard layer, not the object
# inventory; a raised window must pass native floor-reaching safety checks.
STRUCTURAL_GLASS=("glass shower door","glass shower partition","glass railing","glass window")
TABLE_FAMILY = {"table", "coffee table", "dining table", "side table"}


def _alternative_labels(item):
    return [a.get("category") for field in ("proposal_alternatives", "alternative_categories")
            for a in item.get(field, []) if isinstance(a, dict)]


def reflection_surface_types(item):
    """Potential reflectors on one mask, including labels suppressed by SAM."""
    from ..mapping.object_vocabulary import known_object_category, normalize_label

    types = set(item.get("reflection_surface_types", []))
    labels = [item.get(k) for k in ("category", "raw_category", "proposal_hint", "material_prompt")]
    for raw in labels + _alternative_labels(item):
        label = normalize_label(raw)
        if not label:
            continue
        name = known_object_category(label) or label
        if name in {"mirror", "television", "monitor"}:
            types.add(name)
        material = MATERIAL_PROMPTS[label][1] if label in MATERIAL_PROMPTS else INTRINSIC.get(name, (None,))[0]
        if "glass" in label.split() or material == "glass":
            types.add("glass")
        elif material == "specular" and name != "mirror":
            types.add("specular")
    material = item.get("material_hint")
    if material == "glass" or (material == "specular" and "mirror" not in types):
        types.add(material)
    return sorted(types)


def point_material(category, material):
    return category == "mirror" or material in {"glass", "transparent_plastic"}


def reviewed_point_allowed(category, observations):
    """A correction invalidates material inferred for a different object class."""
    if point_material(category, INTRINSIC.get(category, (None,))[0]):
        return True
    for obs in observations:
        values = obs["values"]
        hint = values.get("proposal_hint") or values.get("discovery_category")
        if hint != category and not {hint, category} <= TABLE_FAMILY:
            return False
        if not point_material(category, values.get("material_hint")):
            return False
    return bool(observations)

def active_material_prompts(base):
    allowed=set(base)
    return {p:v for p,v in MATERIAL_PROMPTS.items() if v[0] in allowed}

def risk_proposal(raw, base):
    """Keep material evidence across same-mask NMS, not across other objects."""
    item={**raw}
    prompts=active_material_prompts(base)
    primary=item.get("proposal_hint") or item.get("category")
    labels=[primary, *_alternative_labels(item)]
    # Only labels converted to canonical names can lose their material here.
    # Preserve the optical cue separately from point localization eligibility.
    if any(p in prompts for p in labels) or raw.get("material_hint"):
        surfaces = reflection_surface_types(raw)
        if surfaces:
            item["reflection_surface_types"] = surfaces
    canonical=prompts.get(primary,(primary,None,None))[0]
    # A specific table subtype and generic table are a compatible family;
    # don't transfer a glass cup's attributes to the table carrying it.
    candidates=[p for p in labels if p in prompts and
                (prompts[p][0]==canonical or {prompts[p][0],canonical}<=TABLE_FAMILY)]
    if candidates:
        p=next((p for p in candidates if prompts[p][0]==canonical),candidates[0])
        _,material,profile=prompts[p]
        item.update(material_hint=material,material_prompt=p,surface_risk_profile=profile)
    elif canonical in INTRINSIC:
        material,profile=INTRINSIC[canonical]
        item.update(material_hint=material,surface_risk_profile=profile)
    elif canonical in POTENTIAL:
        item.update(material_hint="unknown",surface_risk_profile=POTENTIAL[canonical])
    for key in ("proposal_hint","category"):
        if item.get(key) in prompts:
            item[key]=prompts[item[key]][0]
    for key in ("proposal_alternatives","alternative_categories"):
        if key in item:
            item[key]=[{**a,"category":prompts[a["category"]][0]}
                       if isinstance(a,dict) and a.get("category") in prompts else a
                       for a in item[key]]
    return item
