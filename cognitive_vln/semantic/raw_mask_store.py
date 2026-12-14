"""Immutable SAM observations, stored transactionally with detection coverage."""
import hashlib
import json

def encode(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)

def identity(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()

def raw_records(evidence_id,artifact_id,detector_id,batch_id,response,source):
    """Preserve suppressed/overflow masks too; only accepted rows are replayed."""
    records={}
    for field in ("detections","max_detections_excluded","same_mask_suppressed"):
        for row in response.get(field,[]):
            category=row.get("proposal_hint",row.get("category"))
            if not row.get("polygon"):continue
            mask_id=identity([evidence_id,artifact_id,detector_id,category,row["polygon"]])
            record={"raw_mask_id":mask_id,"evidence_id":evidence_id,"artifact_id":artifact_id,
                    "detector_fingerprint":detector_id,"detection_batch_id":batch_id,
                    "category":category,"source":source,"mask":row,
                    "status":"failed_category" if category in response.get("failed_categories",[]) else "active" if field!="same_mask_suppressed" else "suppressed",
                    "projection_ref":None}
            records.setdefault(mask_id,record)
    return list(records.values())
