"""Fixed high-value indoor landmark shortlist, drawn from training frequencies.

Families are ordered by the equally weighted R2R-CE, RxR-English and REVERIE
training instruction incidence in docs/object_vocabulary_stats.csv. These are
historical language categories, not measured frequencies of individual fine
detector labels. The small list is a selectable detection experiment, not a
new semantic equivalence or an automatic second inference pass.
"""

# Large furniture/fixtures and highly frequent, visible mid-sized landmarks.
# No room categories (kitchen, bathroom, bedroom, etc.): GPT owns regions.
# sink/toilet/stove/shower denote physical fixtures, not rooms or area types.
# Keep visually useful chair/table/stool subtypes; avoid structural surfaces.
# Include every R2R-CE training top-30 family: sign, vase and flower are
# additionally selected even though they may be small or movable.
# Pool table is explicitly retained as a distinctive large navigation landmark
# despite its lower aggregate frequency. No held-out instructions used.
CORE_LANDMARK_FAMILIES = (
    ("table", ("table", "coffee table", "dining table")),
    ("chair", ("chair", "armchair")),
    ("sofa", ("sofa",)),
    ("picture", ("picture",)),
    ("bed", ("bed",)),
    ("sink", ("sink",)),
    ("cabinet", ("cabinet",)),
    ("mirror", ("mirror",)),
    ("counter", ("counter",)),
    ("plant", ("plant",)),
    ("shelf", ("shelf", "bookshelf")),
    ("television", ("television",)),
    ("lamp", ("lamp",)),
    ("rug", ("runner carpet", "mat")),
    ("toilet", ("toilet",)),
    ("fireplace", ("fireplace",)),
    ("bathtub", ("bathtub",)),
    ("desk", ("desk",)),
    ("curtain", ("curtain",)),
    ("stool", ("stool", "bar stool")),
    ("shower", ("shower",)),
    ("stove", ("stove",)),
    ("bench", ("bench",)),
    ("refrigerator", ("refrigerator",)),
    ("sculpture", ("sculpture",)),
    ("washing machine", ("washing machine",)),
    ("piano", ("piano",)),
    ("pool table", ("pool table",)),
    ("sign", ("sign",)),
    ("vase", ("vase",)),
    ("flowers", ("flower",)),
)

CORE_OBJECTS = tuple(prompt for _, labels in CORE_LANDMARK_FAMILIES for prompt in labels)
