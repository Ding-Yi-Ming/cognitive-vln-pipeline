"""Run in the pinned SAM environment; no checkpoint or GPU required."""
import unittest
try:
    import torch
    from cognitive_vln.sam31_lazy import selected_queries,sparse_masks
except ImportError as error:
    raise unittest.SkipTest("pinned SAM environment required") from error

class Head:
    no_dec=False
    aux_masks=False
    use_encoder_inputs=True
    def __call__(self,backbone_feats,obj_queries,encoder_hidden_states,prompt,prompt_mask):
        # Per-class context and per-query computation, matching the relevant
        # independent axes of UniversalSegmentationHead.
        a=obj_queries[-1].sum(-1)
        b=encoder_hidden_states.sum((0,2))+prompt.sum((0,2))+prompt_mask.sum(1)
        c=backbone_feats[0].sum((1,2,3))
        return {"pred_masks":(a+b[:,None]+c[:,None])[...,None,None].expand(-1,-1,3,3)}

class LazyTests(unittest.TestCase):
    def test_sparse_preserves_nms_order_and_context(self):
        torch.manual_seed(7)
        b,q,d=4,6,8
        hs=torch.randn(2,b,q,d); enc=torch.randn(5,b,d)
        p=torch.randn(3,b,d); pm=torch.zeros(b,3,dtype=torch.bool)
        f={"backbone_fpn":[torch.randn(1,d,2,2).expand(b,-1,-1,-1)]}
        head=Head()
        dense=head(f["backbone_fpn"],hs,enc,p,pm)["pred_masks"]
        pairs=torch.tensor([[3,5],[0,2],[3,1],[1,4],[0,0]])
        actual=sparse_masks(head,f,enc,p,pm,hs,pairs)
        torch.testing.assert_close(actual,dense[pairs[:,0],pairs[:,1]])
        self.assertIsNone(sparse_masks(head,f,enc,p,pm,hs,pairs[:0]))
    def test_original_score_and_classwise_nms(self):
        logits=torch.tensor([[[5.],[4.],[-5.]],[[5.],[-5.],[-5.]]])
        boxes=torch.tensor([[[.5,.5,.4,.4],[.5,.5,.4,.4],[.2,.2,.1,.1]],
                            [[.5,.5,.4,.4],[.2,.2,.1,.1],[.8,.8,.1,.1]]])
        out={"pred_logits":logits,"presence_logit_dec":torch.ones(2,1)*10,"pred_boxes":boxes}
        pairs,result=selected_queries(out,.5,.7,False)
        self.assertEqual(set(map(tuple,pairs.tolist())),{(0,0),(1,0)})
        self.assertEqual(len(result),2)
        pairs,_=selected_queries(out,.5,.7,True)
        self.assertEqual(len(pairs),1)
        pairs,_=selected_queries(out,.99999,.7,False)
        self.assertEqual(len(pairs),0)
if __name__=="__main__": unittest.main()
