import pytest
from cognitive_vln.reasoning.external_instance_review import validate_external,REVIEW_PROTOCOL


def fixture():
    f={"identity":{"scene":"test"},"metadata":{"refs":["f0:front"]},
       "instances":{"s1":{"views":["f0:front"],"attributes":[{"frame":"f0:front",
            "values":{"polygon":[[0.,0.],[1.,0.],[1.,1.]]}}]}},
       "evidence":{"s1":{"views":["f0:front"]}}}
    a={"protocol":REVIEW_PROTOCOL,"identity":f["identity"],"input_sha256":"example",
        "objects":{"s1":{"status":"confirmed","category":"chair",
            "evidence_refs":["f0:front"],"reason":"visible chair"}}}
    return f,a


def test_external_verdict_contract():
    f,a=fixture()
    assert validate_external(f,a,"example")["counts"]=={"confirmed":1}
    with pytest.raises(ValueError):
        validate_external(f,a,"wrong")
    a["objects"]["s1"]["evidence_refs"]=["not:acquired"]
    with pytest.raises(ValueError):
        validate_external(f,a,"example")
    a["objects"].clear()
    with pytest.raises(ValueError):
        validate_external(f,a,"example")
