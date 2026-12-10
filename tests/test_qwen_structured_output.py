"""Exercise the actual XGrammar matcher when the model dependency is installed."""
import importlib.util
import json
import unittest

from cognitive_vln.reasoning.landmark_mapping import validation_response_schema, VALIDATION_REASON_MAX_CHARS


@unittest.skipUnless(importlib.util.find_spec("xgrammar"), "XGrammar model dependency unavailable")
class StructuredOutputTests(unittest.TestCase):
    def test_real_grammar_accepts_only_bounded_review_json(self):
        import xgrammar as xgr
        # A small raw byte vocabulary tests the same compiled JSON grammar on
        # CPU; the GPU worker uses its actual HF tokenizer/output vocabulary.
        info = xgr.TokenizerInfo([bytes([i]) for i in range(32,127)]+[b"<eos>"],stop_token_ids=[95])
        schema=validation_response_schema({"s001":["f0001:front"],"s002":["f0002:left"]})
        compiler=xgr.GrammarCompiler(info)
        compiled=compiler.compile_json_schema(schema,any_whitespace=False,separators=(",",":"),strict_mode=True)
        a={"reason":"Sofa seat visible; mask crosses wall.","category":"sofa",
           "mask_correct":False,"instance_consistent":None,"suspect_refs":["f0001:front"]}
        b={"reason":"Independent chair.","category":"chair","mask_correct":True,
           "instance_consistent":True,"suspect_refs":[]}
        payload={"s001":a,"s002":b}
        def accepts(value):
            text=value if isinstance(value,str) else json.dumps(value,separators=(",",":"))
            matcher=xgr.GrammarMatcher(compiled)
            return matcher.accept_string(text) and matcher.is_completed()
        self.assertTrue(accepts(payload))
        self.assertFalse(accepts("Let's review the masks. "+json.dumps(payload)))
        self.assertFalse(accepts({"s001":a}))
        self.assertFalse(accepts({**payload,"extra":b}))
        self.assertFalse(accepts({**payload,"s001":{**a,"reason":"x"*(VALIDATION_REASON_MAX_CHARS+1)}}))
        self.assertFalse(accepts({**payload,"s001":{**a,"suspect_refs":["f0002:left"]}}))
        self.assertFalse(accepts({**payload,"s001":{**a,"mask_correct":"false"}}))
        self.assertFalse(accepts({**payload,"s001":{**a,"category":"not a selected object"}}))


if __name__ == "__main__":
    unittest.main()
