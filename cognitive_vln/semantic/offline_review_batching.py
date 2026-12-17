"""Keep all measured review evidence; bound only simultaneous image count."""
def local_batches(frozen,pending,cfg,batch_size):
    budget=cfg.get("landmark_local_max_images")
    batches=[];batch=[];cost=0
    for eid in pending:
        rec=frozen["evidence"][eid]
        # Match _batch_evidence(..., survey=True): preserve every survey,
        # projected context and primary outlined mask; never truncate one.
        n=2*min(len(rec.get("views",[])),cfg["review_views"]) if rec.get("view_images") else int(bool(rec.get("views")))
        n+=len(rec.get("survey_pages",[]))+len(rec.get("projected_contexts",[]))
        if batch and (len(batch)>=batch_size or (budget is not None and cost+n>budget)):
            batches.append(batch);batch=[];cost=0
        batch.append(eid);cost+=n
    if batch:batches.append(batch)
    return batches
