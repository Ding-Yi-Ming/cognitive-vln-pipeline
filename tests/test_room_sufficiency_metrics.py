from cognitive_vln.mapping.room_sufficiency_metrics import evaluate_room_sufficiency
import pytest

def test_false_sufficient_rate_is_independently_labeled_and_missing_not_zero():
    rooms={"a":{"status":"sufficient"},"b":{"status":"sufficient"},"c":{"status":"partial"},
           "d":{"status":"blocked"},"unlabeled":{"status":"sufficient"}}
    report=evaluate_room_sufficiency(rooms,{"a":True,"b":False,"c":True,"d":False})
    assert report["false_sufficient_rate"]==.5
    assert report["sufficiency_recall"]==.5
    assert report["sufficient_rooms_without_independent_label"]==1 and not report["all_rooms_labeled"]
    assert evaluate_room_sufficiency(rooms,{})["false_sufficient_rate"] is None
    with pytest.raises(ValueError):evaluate_room_sufficiency(rooms,{"a":"yes"})
