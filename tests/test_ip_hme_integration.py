import copy
import json
import pytest

torch = pytest.importorskip("torch")
from test_ip_hme import data, threads
from cognitive_vln.ip_hme.schema7 import tensorize, recorded_semantic_fact
from cognitive_vln.ip_hme.compression import target_sets, vocabulary
from cognitive_vln.ip_hme.query import prepare_query
from cognitive_vln.ip_hme.dataset import load_manifest
from cognitive_vln.ip_hme.prepare_manifest import prepare


def test_compact_navigation_contract(data):
    data=copy.deepcopy(data)
    data['source']['navigation_map_protocol']='navigation_only_geometry_semantics_v1'
    sem=data['semantic']; sem['entities'].pop('bad')
    for row in [*sem['entities'].values(),*sem['regions'].values()]:
        row.pop('status',None); row.pop('views',None)
    data['geometry']['nodes']['isolated']['navigation_attributes']={'can_traverse':False}
    sem['region_groups']={'group':{'category':'area','nodes':['a','b']}}
    sem['regions']['r1']['parent_region']='group'
    g=tensorize(data); chair=g.lookup['object','chair']; region=g.lookup['region','r1']
    assert 'status' not in g.records[chair] and recorded_semantic_fact(g.records[chair])
    assert recorded_semantic_fact(g.records[region]) and ('region','group') in g.lookup
    assert ('view','chair:0') not in g.lookup and g.lookup['geometry','isolated'] not in g.adjacency
    q=prepare_query(g,'go to chair',[0,0,0],0.)
    t=target_sets({'graph':g,'query':q,'known':set(), 'positive':set()},vocabulary([g]))
    assert chair in t['global']['ids'] and region in t['global']['ids']
    assert not t['task']['valid']


def test_official_conversion_manifest(tmp_path,data):
    manifest={'protocol':'official_mp3d_training_map_v1','split':'train','scenes':{}}
    for scene in ('s','t','u'):
        payload=copy.deepcopy(data); payload['source']={'scene':f'mp3d/{scene}/{scene}.glb','official_training_only':True,'uses_reference_geometry':True,'dataset_split':'train'}
        path=tmp_path/scene/'map.json'; path.parent.mkdir(); path.write_text(json.dumps(payload))
        manifest['scenes'][scene]={'map':f'{scene}/map.json'}
    source=tmp_path/'conversion.json'; source.write_text(json.dumps(manifest)); out=tmp_path/'split.json'
    result=prepare(source,out,1,1,1)
    assert len({v['scene'] for rows in result.values() for v in rows})==3
    with pytest.raises(ValueError,match='privileged'): load_manifest(out)
    assert all(len(rows)==1 for rows in load_manifest(out,official_proxy_holdout=True).values())
    with pytest.raises(FileExistsError): prepare(source,out,1,1,1)


def test_navigation_features_ignore_mapping_metadata(data):
    from cognitive_vln.ip_hme.schema7 import collate_maps, check_checkpoint_features, FEATURE_VERSION
    from cognitive_vln.ip_hme.query import node_text
    from cognitive_vln.ip_hme import IPHME
    from cognitive_vln.ip_hme.dataset import collate_samples, generate_samples
    legacy=copy.deepcopy(data)
    chair=legacy['semantic']['entities']['chair']
    chair.update(confidence=.01, evidence_refs=['secret'], requires_instance_review=True,
                 vlm_annotation={'requires_external_review': True})
    chair['attributes']={'color':'red', 'review_status':'pending', 'evidence_ref':'secret'}
    chair['targets'][0].update(confidence=.1, requires_visual_confirmation=True)
    legacy['semantic']['regions']['r1']['status']='uncertain'
    compact=copy.deepcopy(legacy)
    compact['source']['navigation_map_protocol']='navigation_only_geometry_semantics_v1'
    compact['semantic']['entities'].pop('bad')
    for row in [*compact['semantic']['entities'].values(), *compact['semantic']['regions'].values()]:
        for key in ('status','views','confidence','evidence_refs','requires_instance_review','vlm_annotation'):
            row.pop(key,None)
    compact['semantic']['entities']['chair']['attributes']={'color':'red'}
    for target in compact['semantic']['entities']['chair']['targets']:
        target.pop('confidence',None); target.pop('requires_visual_confirmation',None)
    a,b=map(tensorize,(legacy,compact))
    assert a.records==b.records and a.lookup==b.lookup
    for key,value in collate_maps([a]).items():
        assert torch.equal(value,collate_maps([b])[key])
    assert [node_text(r) for r in a.records]==[node_text(r) for r in b.records]
    model=IPHME(dim=32,dropout=0).eval()
    with torch.no_grad():
        assert torch.equal(model.encode_static(**collate_maps([a])),model.encode_static(**collate_maps([b])))
    for g in (a,b):
        q=prepare_query(g,'chair',[0,0,0],0.)
        targets=target_sets({'graph':g,'query':q,'known':set(),'positive':set()},vocabulary([g]))
        assert g.lookup['object','chair'] in targets['global']['ids']
        assert g.lookup['region','r1'] in targets['global']['ids']
    with pytest.raises(ValueError,match='feature version'):
        check_checkpoint_features({})
    check_checkpoint_features({'feature_version':FEATURE_VERSION})
