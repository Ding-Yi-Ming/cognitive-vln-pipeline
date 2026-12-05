"""The comparison measures historical evidence, never labels alternatives as failures."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from compare_candidate_rankers import summarize


def test_exact_and_near_proxy_and_sink_coverage():
    tasks=[{'episode':'10154','historical_success_3m':1,'historical_first':'a',
            'pool':[{'goal':n} for n in ('a','b','g00130')],
            'within_1m_historical_endpoint':['a','b']},
           {'episode':'10155','historical_success_3m':0,'historical_first':'a',
            'pool':[{'goal':'a'}],'within_1m_historical_endpoint':['a']}]
    rows=[{'episode':'10154','ordered':['b','g00130'],'seconds':1.},
          {'episode':'10155','ordered':['a'],'seconds':3.}]
    m=summarize(tasks,rows)
    assert m['historical_successful_tasks']==1 and m['historical_first_in_pool']==1
    assert m['exact_top8']==0 and m['near_endpoint_top8']==1
    assert m['sink_top8']==1 and m['mean_seconds']==2.
    with pytest.raises(ValueError): summarize(tasks,rows[:1])


def test_subclauses_preserve_shared_object_phrase_and_stop_destination():
    from compare_hybrid_candidates import split_instruction
    ins='Walk past the stools and chairs, then turn right and go into the bathroom. Stop near the sink.'
    assert split_instruction(ins)==['Walk past the stools and chairs','turn right','go into the bathroom','Stop near the sink']
    assert split_instruction('Walk forward. Wait here.')==['Walk forward']
    assert split_instruction('Walk into the next room. Stop next to the chair.')==['Walk into the next room','Stop next to the chair']


def test_rule_hybrid_and_clause_endpoint_budget():
    from compare_hybrid_candidates import merge_rules, endpoint_order, round_robin
    assert merge_rules(['a','b','c','d'],['b','e','f','g'],2,4)==['a','b','e','f']
    assert merge_rules(['a'],['a','b','c'],6,3)==['a','b','c']
    assert merge_rules(['a','b','c'],['a','x'],3,4)==['a','b','c','x']
    ranks=[['first','x'],['middle','x'],['last','x']]
    assert endpoint_order(ranks)==['first','last','middle','x']
    assert round_robin(ranks)==['first','middle','last','x']
