from cognitive_vln.mapping.processing_ledger import ProcessingLedger
from cognitive_vln.semantic.review_ledger import review_fingerprint,reuse,remember,restrict_context

def test_same_masks_reuse_review_and_added_mask_changes_revision(tmp_path):
    image=tmp_path/"overlay.jpg";image.write_bytes(b"overlay")
    row={"attributes":[{"frame":"f:front","values":{"raw_mask_id":"mask1","polygon":[[0,0],[1,0],[1,1]]}}],"position":[0,0,0]}
    context={"image_layout":[{"image":1,"ref":"f:front"}]}
    def key(r):return review_fingerprint(r,["f:front"],[image],context,"qwen_mask_category","prompt",{"model":"test"},{})
    ledger=ProcessingLedger(tmp_path/"ledger")
    first=key(row)
    remember(ledger,first,{"status":"confirmed","category":"sofa"},review_type="qwen_mask_category",model="test",refs=["f:front"])
    assert reuse(ledger,key(row))["category"]=="sofa"
    changed={**row,"attributes":row["attributes"]+[{"frame":"g:front","values":{"raw_mask_id":"mask2","polygon":[[0,0],[1,0],[1,1]]}}]}
    assert key(changed)!=first and reuse(ledger,key(changed)) is None
    image.write_bytes(b"different overlay")
    assert key(row)!=first

def test_restrict_context_drops_reused_images_and_reindexes():
    context={"a":{"image_layout":[{"image":1}]},"b":{"image_layout":[{"image":3}],"identity_conflicts":[{"reference_image_layout":[{"image":2}]}]}}
    actual,images=restrict_context(context,["a","ref","b"],["b"])
    assert images==["ref","b"]
    assert actual["b"]["image_layout"][0]["image"]==2
    assert actual["b"]["identity_conflicts"][0]["reference_image_layout"][0]["image"]==1
