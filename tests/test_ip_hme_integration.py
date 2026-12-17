import copy
import json
import pytest

torch = pytest.importorskip("torch")
from test_ip_hme import data, threads
from cognitive_vln.ip_hme.schema7 import tensorize, recorded_semantic_fact
from cognitive_vln.ip_hme.compression import target_sets, vocabulary
from cognitive_vln.ip_hme.query import prepare_query
from cognitive_vln.ip_hme.dataset import load_manifest
from cognitive_vln.ip_hme.prepare_manifest import prepare, partition


def test_holdout_across_area_bins():
    areas={f's{i}':float(i+1) for i in range(13)}
    data={'scenes':dict.fromkeys(areas),'sampling':{'selected':list(areas),
          'method':'largest_island_area_rank_bins','areas_m2':areas}}
    order=partition(data,(10,3,0),173)
    assert set(order)==set(areas) and len(order)==13
    assert order==partition(data,(10,3,0),173)
    for i,s in enumerate(order[10:]):
        assert int(s[1:]) in range(i*13//3,(i+1)*13//3)
    del data['scenes']['s0']
    with pytest.raises(ValueError,match='exactly'):
        partition(data,(9,3,0),173)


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


def test_official_converter_to_navigation_encoder(tmp_path):
    """Run the real conversion code on an analytical NavMesh test double."""
    from test_official_training_map import FlatPathfinder, HOUSE
    from cognitive_vln.semantic.official_training_map import convert, read_house
    from cognitive_vln.ip_hme.schema7 import NODE_DIM, collate_maps
    from cognitive_vln.ip_hme.query import node_text
    from cognitive_vln.ip_hme.dataset import generate_samples, collate_samples
    from cognitive_vln.ip_hme import IPHME
    house = tmp_path / 'fixture.house'
    house.write_text(HOUSE)
    payload, audit = convert(read_house(house), FlatPathfinder(), 'mp3d/fixture/fixture.glb')
    path = tmp_path / 'map.json'
    path.write_text(json.dumps(payload))
    conversion = tmp_path / 'conversion.json'
    conversion.write_text(json.dumps({'protocol':'official_mp3d_training_map_v1', 'split':'train',
                                     'scenes':{'fixture':{'map':'map.json'}}}))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'train':[{'scene':'fixture','map':'map.json'}]}))
    buildings = load_manifest(manifest)
    g = buildings['train']['fixture']['graph']
    chair = g.lookup['object','s00000']
    assert g.features.shape == (len(g.records), NODE_DIM)
    assert g.features[chair, 27:30].tolist() == [1.,1.,1.]
    assert g.geometry_bindings[chair]
    assert all(r['kind'] != 'view' for r in g.records)
    assert all('confidence' not in r and 'evidence_refs' not in r for r in g.records)
    assert node_text(g.records[chair]).startswith('object chair')
    start = min(g.adjacency)
    end = next(i for i,_ in g.adjacency[start])
    a,b = [list(g.records[i]['position']) for i in (start,end)]
    ann, refs = tmp_path/'train.json', tmp_path/'refs.json'
    ann.write_text(json.dumps({'episodes':[{'scene_id':'mp3d/fixture/fixture.glb','episode_id':1,
        'start_position':a,'start_rotation':[0,0,0,1],'instruction':{'instruction_text':'go to chair'}}]}))
    refs.write_text(json.dumps({'1':{'locations':[a,b]}}))
    rows,_ = generate_samples(buildings['train'],ann,refs,stride=1)
    assert rows and rows[0]['goal_node'] == end
    targets = target_sets(rows[0], vocabulary([g]))
    assert chair in targets['global']['ids']
    batch,pos,known,_,_ = collate_samples(rows[:1])
    fast,fast_pos,fast_known,pairs,labels = collate_samples(rows[:1],graph_targets=False)
    assert not pairs.numel() and not labels.numel()
    assert torch.equal(pos,fast_pos) and torch.equal(known,fast_known)
    assert all(torch.equal(v,fast[k]) for k,v in batch.items())
    batch['instruction_tokens'] = torch.zeros(1,4,384)
    batch['instruction_mask'] = torch.zeros(1,4,dtype=torch.bool)
    model = IPHME(dim=32, dropout=0).eval()
    with torch.no_grad():
        tokens = model(**batch)['map_tokens']
    assert tokens.shape == (1,48,32) and torch.isfinite(tokens).all()
    assert audit['visual_visibility_verified'] is False


def test_repeated_poses_share_geometry_only(tmp_path, data):
    from cognitive_vln.ip_hme.dataset import generate_samples
    buildings={s:{'graph':tensorize(data)} for s in ('a','b')}
    ann,refs=tmp_path/'ann.json',tmp_path/'ref.json'
    episodes=[]; paths={}
    for i,(scene,text,rot) in enumerate([('a','chair',[0,0,0,1]),('a','bedroom',[0,0,0,1]),
                                        ('a','chair',[0,1,0,0]),('b','chair',[0,0,0,1])]):
        episodes.append(dict(episode_id=i,scene_id=scene,start_position=[0,0,0],start_rotation=rot,
                             instruction={'instruction_text':text}))
        paths[str(i)]={'locations':[[0,0,0],[2,0,0]]}
    ann.write_text(json.dumps({'episodes':episodes}))
    refs.write_text(json.dumps(paths))
    rows,_=generate_samples(buildings,ann,refs)
    a,b,c,d=[r['query'] for r in rows]
    assert a['relative_node_features'] is b['relative_node_features']
    assert a['graph_distances'] is b['graph_distances']
    assert not torch.equal(a['task_node_mask'],b['task_node_mask'])
    assert not torch.equal(a['position_features'],c['position_features'])
    assert a['graph_distances'] is not d['graph_distances']
    for row in rows:
        expected=prepare_query(row['graph'],row['instruction'],row['position'],row['heading'])
        for key,value in expected.items():
            actual=row['query'][key]
            assert torch.equal(value,actual) if torch.is_tensor(value) else value==actual
