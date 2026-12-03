"""Select unused genuine instruction tasks, using only starts, text and acquired evidence."""
import re
import numpy as np

IGNORE=set("a an the to of in on at and then you your is are it go walk move turn take past through into stop by from with until right left straight forward toward towards around".split())


def words(text):
    return set(re.findall(r"[a-z]+",text.lower()))-IGNORE


def choose_mapping_task(pool,traces,audit=None,revisit=()):
    used={t["episode_id"] for t in traces}
    remaining=[r for r in pool if r["id"] not in used]
    if not remaining: return None,[]
    if not traces: return remaining[0],[{"id":remaining[0]["id"],"reason":"initial reserved task"}]
    visited=np.asarray([s["position"] for t in traces for s in t["steps"]])
    prior_words=set().union(*(words(t["instruction"]) for t in traces))
    frontiers=[p["approach_position"] for p in (audit or {}).get("actionable_frontiers",[])]
    targets=[r["position"] for r in revisit if "position" in r]
    def distance(p,points):
        return float(np.min(np.linalg.norm(np.asarray(points)-np.asarray(p),axis=1))) if len(points) else None
    ranking=[]
    for r in remaining:
        start=r["start"]
        novelty=distance(start,visited)
        frontier=distance(start,frontiers)
        review=distance(start,targets)
        terms=words(r["instruction"])
        text_novelty=len(terms-prior_words)/max(1,len(terms))
        # Euclidean distance is a ranking proxy, never proof of reachability.
        score=.6*min(novelty/5,1)+.4*text_novelty
        if frontier is not None: score+=1/(1+frontier)
        if review is not None: score+=2/(1+review)
        ranking.append({"id":r["id"],"score":score,"start_novelty_m":novelty,
                        "nearest_observed_frontier_m":frontier,"nearest_review_request_m":review,
                        "instruction_novelty":text_novelty})
    ranking.sort(key=lambda r:-r["score"])
    return next(r for r in remaining if r["id"]==ranking[0]["id"]),ranking
