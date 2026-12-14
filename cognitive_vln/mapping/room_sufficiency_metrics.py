"""Independent sufficiency evaluation, with missing labels reported explicitly."""
from collections import Counter

def evaluate_room_sufficiency(rooms,labels):
    if any(type(v) is not bool for v in labels.values()):raise ValueError("independent room sufficiency labels must be booleans")
    if set(labels)-set(rooms):raise ValueError("labels reference unknown room IDs")
    counts=Counter(row.get("status","unknown") for row in rooms.values())
    matrix=Counter()
    for rid,truth in labels.items():
        predicted=rooms[rid].get("status")=="sufficient"
        matrix[("true_" if predicted==truth else "false_")+("positive" if predicted else "negative")]+=1
    tp,fp,fn,tn=(matrix[k] for k in ("true_positive","false_positive","false_negative","true_negative"))
    def ratio(n,d):return n/d if d else None
    return {"room_count":len(rooms),"independently_labeled_rooms":len(labels),
        "label_coverage":ratio(len(labels),len(rooms)),"all_rooms_labeled":set(labels)==set(rooms),
        "status_counts":dict(counts),"true_positive":tp,"false_positive":fp,"false_negative":fn,"true_negative":tn,
        "sufficiency_precision":ratio(tp,tp+fp),"sufficiency_recall":ratio(tp,tp+fn),
        "false_sufficient_rate":ratio(fp,tp+fp),"false_sufficient_denominator":tp+fp,
        "sufficient_rooms_without_independent_label":sum(row.get("status")=="sufficient" for rid,row in rooms.items() if rid not in labels),
        "blocked_rate":ratio(counts["blocked"],len(rooms)),"partial_rate":ratio(counts["partial"],len(rooms))}
