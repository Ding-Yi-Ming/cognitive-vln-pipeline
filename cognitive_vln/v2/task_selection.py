"""The mapping tasks are fixed, randomly sampled and executed in manifest order."""
def next_random_task(pool,traces):
    ids=[r["id"] for r in pool]
    executed=[t["episode_id"] for t in traces]
    if executed!=ids[:len(executed)]:
        raise ValueError("capture must follow the original random mapping task order")
    return pool[len(executed)] if len(executed)<len(pool) else None
