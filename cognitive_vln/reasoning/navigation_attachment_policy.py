"""Allowed semantic carrier/detail pairs for shared navigation, not identity.

The vocabulary is not modified: every child, including a core landmark,
remains independently searchable. Membership only permits geometry and
visibility verification; it does not infer attachment from category.
"""
from collections import defaultdict

from ..mapping.object_vocabulary import BASE_OBJECTS


TABLES = frozenset({"table", "coffee table", "dining table", "side table", "nightstand"})
SEATS = frozenset({"sofa", "chair", "armchair", "bench", "recliner", "rocking chair",
                   "office chair", "stool", "bar stool", "ottoman"})
BEDS = frozenset({"bed", "bunk bed", "crib"})
STORAGE = frozenset({"cabinet", "dresser", "shelf", "bookshelf", "stand"})
WORKTOPS = frozenset({"desk", "counter", "vanity"})
SURFACES = TABLES | STORAGE | WORKTOPS
KITCHEN = TABLES | STORAGE | {"counter"}
WASH = {"sink", "vanity", "counter", "cabinet", "shelf", "bathtub"}

# Ordinary supported objects, fitted components, and containers. Explicit
# fine labels in the official full vocabulary keep their original semantics.
# Standing lamps, wall pictures, separate devices, etc. can only share when
# their actual measured geometry establishes the specified relationship.
ATTACHMENT_GROUPS = (
    ("bedding", {"pillow", "cushion", "blanket"}, BEDS | SEATS),
    ("table textiles", {"tablecloth"}, TABLES | {"altar", "desk", "counter"}),
    ("tabletop decoration",
     {"vase", "flower", "plant", "potted plant", "flowerpot", "lamp", "table lamp",
      "sculpture", "picture", "painting", "picture frame", "ornament", "candle",
      "candle holder", "globe", "trophy", "clock", "alarm clock"},
     SURFACES | {"altar", "piano", "fireplace"}),
    ("plants and containers", {"flower", "plant"}, {"vase", "flowerpot", "potted plant"}),
    ("plant container", {"flowerpot"}, {"potted plant", "plant"}),
    ("electronics",
     {"television", "monitor", "computer", "laptop", "keyboard", "computer mouse",
      "tablet", "printer", "speaker", "telephone", "router", "projector", "camera",
      "microphone", "headphone", "remote control"}, SURFACES),
    ("portable electronics", {"remote control", "tablet", "laptop", "headphone"}, BEDS | SEATS),
    ("reading and desk objects",
     {"book", "paper", "folder", "pen", "stapler", "envelope", "calculator",
      "paper cutter", "scissors", "calendar"}, SURFACES | {"piano"}),
    ("reading on seating", {"book", "paper"}, BEDS | SEATS),
    ("kitchenware",
     {"bowl", "plate", "cup", "bottle", "drinking glass", "pot", "pan", "cutting board",
      "basket", "teapot", "pitcher", "jar", "box", "tray", "knife", "fork", "spoon",
      "chopstick", "spatula", "ladle", "colander", "fruit", "cutlery", "napkin",
      "tin can", "food", "paper towel"}, KITCHEN),
    ("cookware on stove", {"pot", "pan", "kettle"}, {"stove", "grill"}),
    ("small kitchen appliances",
     {"microwave", "coffee machine", "kettle", "toaster", "blender", "rice cooker",
      "food processor", "mixer", "grinder"}, KITCHEN),
    ("fitted sink", {"sink"}, {"counter", "vanity"}),
    ("fitted stove", {"stove"}, {"counter"}),
    ("kitchen storage", {"bottle", "jar", "tin can"}, {"wine rack", "spice rack"}),
    ("dishes and food on a tray",
     {"bowl", "plate", "cup", "drinking glass", "bottle", "fruit", "food", "cutlery",
      "fork", "knife", "spoon", "chopstick", "napkin"}, {"tray"}),
    ("washroom supplies",
     {"towel", "soap dispenser", "soap", "toothbrush", "toothpaste", "hair dryer",
      "comb", "razor", "facial tissue holder", "dispenser", "paper towel",
      "bottle", "cup", "scrubbing brush"}, WASH),
    ("plumbing components", {"faucet"}, {"sink", "bathtub", "counter", "vanity"}),
    ("shower components", {"shower head", "shower curtain", "towel"}, {"shower", "bathtub"}),
    ("toilet supplies", {"toilet paper", "facial tissue holder"}, {"toilet", "vanity", "dispenser"}),
    ("hanging textiles", {"towel", "bathrobe"}, {"towel rack", "coatrack", "wardrobe"}),
    ("personal items",
     {"toy", "shoe", "bag", "backpack", "hat", "clothing", "glove", "scarf",
      "belt", "wallet", "key", "mask", "cloth", "bathrobe", "suitcase"},
     SURFACES | BEDS | SEATS | {"wardrobe"}),
    ("clothes storage",
     {"clothes hanger", "clothing", "hat", "scarf", "bathrobe", "bag", "umbrella"},
     {"wardrobe", "coatrack"}),
    ("laundry", {"clothing", "towel", "blanket", "basket", "box"}, {"washing machine", "ironing board"}),
    ("ironing", {"iron"}, {"ironing board", "counter", "table"}),
    ("games and hobbies", {"ball"}, {"pool table", "table tennis table", "foosball"}),
    ("small tools", {"hammer", "screwdriver", "tape measure", "scissors"}, SURFACES),
)


def _carrier_index():
    index = defaultdict(set)
    for name, children, parents in ATTACHMENT_GROUPS:
        unknown = (set(children) | set(parents)) - set(BASE_OBJECTS)
        if unknown:
            raise ValueError(f"Unknown navigation attachment categories in {name}: {sorted(unknown)}")
        for child in children:
            index[child].update(parents - {child})
    return {child: frozenset(parents) for child, parents in index.items() if parents}


DETAIL_CARRIERS = _carrier_index()
CARRIER_CATEGORIES = frozenset().union(*DETAIL_CARRIERS.values())
