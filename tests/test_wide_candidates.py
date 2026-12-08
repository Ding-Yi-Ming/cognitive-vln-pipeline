"""Coverage and label tests require neither simulator nor GPU."""
import unittest
from string import ascii_uppercase
from cognitive_vln.v3.wide_candidates import action_labels, append_wide_options, wide_node_ids


class ToyTokenizer:
    def __init__(self):
        words=list(ascii_uppercase)+[a+b for a in ascii_uppercase for b in ascii_uppercase]
        self.vocab={word:i+1 for i,word in enumerate(words)}
        self.inverse={v:k for k,v in self.vocab.items()}
        self.all_special_ids=[self.vocab["AA"]]
        # Force AB to be a duplicate and AC a multi-token identifier.
    def encode(self,word,add_special_tokens=False):
        if word=="AB":
            return [self.vocab["A"]]
        if word=="AC":
            return [self.vocab["A"],self.vocab["C"]]
        return [self.vocab[word]] if word in self.vocab else [0,0]
    def decode(self,tokens,skip_special_tokens=False):
        return "".join(self.inverse.get(i,"?") for i in tokens)


class WideCandidatesTest(unittest.TestCase):
    def setUp(self):
        self.labels=action_labels(ToyTokenizer(),170)
        self.proposals={k:{"goal":k,"kind":"known"} for k in
                        ("high_far","high_local","near","boundary","far","unreachable")}
        self.goals={"high_far":(17.,),"high_local":(1.,),"near":(2.9,),
                    "boundary":(3.,),"far":(3.01,)}
        self.high={"high_far","high_local","unreachable","blocked"}
    def test_label_bank(self):
        self.assertEqual(self.labels[:16],list("ABCDEFGHIJKLMNOP"))
        self.assertEqual(len(self.labels),170)
        self.assertEqual(len(set(self.labels)),170)
        self.assertFalse({"AA","AB","AC"} & set(self.labels))
    def test_coverage(self):
        self.assertEqual(wide_node_ids(self.proposals,self.goals,self.high,{"high_local"},3.),
                         ["near","boundary","high_far"])
    def test_original_actions_unchanged(self):
        base=[{"goal":"high_local","id":"A","kind":"known"},
              {"goal":"STOP","id":"B","kind":"stop"},
              {"goal":"REPLAN","id":"C","kind":"replan"}]
        after,audit=append_wide_options(base,self.proposals,self.goals,self.high,3.,
                                       self.labels,lambda row:dict(row))
        self.assertEqual(after[:3],base)
        self.assertEqual([x["goal"] for x in after[3:]],["near","boundary","high_far"])
        self.assertEqual([x["id"] for x in after],list("ABCDEF"))
        self.assertEqual(audit["added_high"],1)
        self.assertEqual(audit["added_local_only"],2)
    def test_no_topk(self):
        proposals={str(i):{"goal":str(i)} for i in range(100)}
        goals={k:(float(i),) for i,k in enumerate(proposals)}
        result,audit=append_wide_options([],proposals,goals,set(proposals),3.,
                                         self.labels,lambda row:dict(row))
        self.assertEqual(len(result),100)
        self.assertEqual(len(set(x["id"] for x in result)),100)
        self.assertEqual(audit["high_available"],100)
    def test_invalid_radius(self):
        for r in (0.,-1.,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                wide_node_ids(self.proposals,self.goals,self.high,set(),r)
    def test_insufficient_labels_fail_instead_of_truncate(self):
        proposals={str(i):{"goal":str(i)} for i in range(30)}
        with self.assertRaises(ValueError):
            append_wide_options([],proposals,{k:(1.,) for k in proposals},set(proposals),
                                3.,self.labels[:16],lambda row:dict(row))


if __name__=="__main__":
    unittest.main()
