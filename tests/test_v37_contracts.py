"""V37 proposal and trace contracts. No diagnostic driver IDs in production."""
import copy,json,itertools,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from e16.model import Budget,ResourceLimit,validate,read_json,with_drivers,digest
from e16.design import make_edge
from e16.algebra import mandatory
from e16.v37_search import portfolio,neighborhood,feedback_cycles,neighborhood_config,stage,event
from e16.v30_solver import minimum
from e16.v30_verify import min_replay
from run_v37_benchmark import roster,assess
CFG=read_json(Path(__file__).resolve().parents[1]/'configs/v37_formal.json')

def small():
    return validate(dict(n=6,drivers=[0,1],durations=['1','1'],snapshots=[
      [make_edge([0],[2],'a',1),make_edge([1,2],[3,4],'b',1),make_edge([3],[5],'c',1)],
      [make_edge([5],[3],'d',1),make_edge([0,1],[4],'e',1)]]))

class V37Contracts(unittest.TestCase):
    def test_shallow_portfolio(self):
        z=portfolio(small(),[8,12,16,24,4],2,0,{'max_jet_trials':4},Budget())
        self.assertEqual(z[0],(4,4,0));self.assertEqual(len(z),len(set(z)));self.assertIn((4,5,1),z)
    def test_deep_portfolio_keeps_high_order(self):
        c=validate(dict(n=5,drivers=[0,1],durations=['1'],snapshots=[[make_edge([0,1],[2],'a',1),make_edge([1,2],[3],'b',1),make_edge([2,3],[4],'c',1)]]))
        self.assertEqual(portfolio(c,[8,12,16,24,4],2,0,{'max_jet_trials':4},Budget())[:4],[(q,2,0) for q in (8,12,16,24)])
    def test_neighborhood_valid_deterministic(self):
        c=small();D=list(range(6));lo=len(mandatory(c));a=list(neighborhood(c,D,lo,31,Budget()));b=list(neighborhood(c,D,lo,31,Budget()))
        self.assertEqual(a,b);self.assertEqual(len(a),len({tuple(x) for x in a}));self.assertTrue(any(len(x)==4 for x in a))
        self.assertTrue(all(lo<=len(x)<len(D) and mandatory(c)<=set(x) for x in a))
    def test_neighborhood_no_pair_flag(self):
        c=small();a=list(neighborhood(c,list(range(6)),2,2,Budget(),paired=False));self.assertTrue(a);self.assertTrue(all(len(x)==5 for x in a))
    def test_interruption_not_proof(self):
        with self.assertRaises(ResourceLimit):list(neighborhood(small(),list(range(6)),2,1,Budget(operations=0)))
    def test_feedback_cycles(self):
        c=validate(dict(n=3,drivers=[],durations=['1'],snapshots=[[make_edge([0],[1],'a',1),make_edge([1],[0],'b',1),make_edge([1],[2],'c',1)]]))
        self.assertEqual(feedback_cycles(c,[],Budget()),2);self.assertEqual(feedback_cycles(c,[0],Budget()),0)
    def test_focus_config_isolated(self):
        before=copy.deepcopy(CFG);q=neighborhood_config(CFG,3,1);self.assertEqual(CFG,before);self.assertEqual(q['candidate_seconds'],3);self.assertEqual(q['certificate']['v32_high_order']['witness_attempt'],1)
    def test_ledger_stage(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'events.jsonl'
            with patch.dict(os.environ,{'E16_V37_LEDGER':str(p)}):
                with stage('test'):event('candidate',drivers=[1])
                event('after')
            a,b=map(json.loads,p.read_text().splitlines());self.assertEqual(a['stage'],'test');self.assertEqual(b['stage'],'candidate')
    def test_minimum_trace_and_replay(self):
        c=small();p=minimum(c,CFG,Budget(seconds=3),1,'point',lambda _:None);min_replay(c,p,CFG,Budget(seconds=5));g=minimum(c,CFG,Budget(seconds=3),1,'generic',lambda _:None,point_parent=p);min_replay(c,g,CFG,Budget(seconds=5))
        for z in (p,g):
            self.assertEqual((z['trace'][-1]['lower'],z['trace'][-1]['upper']),(z['lower'],z['upper']))
            self.assertTrue(all(a['lower']<=b['lower'] and a['upper']>=b['upper'] for a,b in zip(z['trace'],z['trace'][1:])))
    def test_attempt_ledger_revisits(self):
        from e16.v37_search import AttemptLedger
        a=AttemptLedger();k=('D','witness');self.assertTrue(a.available(k,1));a.record(k,1,False);self.assertFalse(a.available(k,1));self.assertTrue(a.available(k,3));a.record(k,3,True);self.assertFalse(a.available(k,10));self.assertTrue(a.available(('D','new witness'),1))
    def test_witness_cache_never_caches_interruption(self):
        from e16.v37_search import jet_cached,_witness_cache
        c=small();w=[[{'length':'1','amplitudes':['1','1']}]];calls=[];_witness_cache.clear()
        def fail(b):calls.append('fail');raise ResourceLimit('test')
        def ok(b):calls.append('ok');return {'rank_lower':2,'kind':'test'}
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(ResourceLimit):jet_cached(c,w,4,4096,True,Budget(),fail)
            z=jet_cached(c,w,4,4096,True,Budget(),ok);z['rank_lower']=99
            self.assertEqual(jet_cached(c,w,4,4096,True,Budget(),ok)['rank_lower'],2)
            self.assertEqual(calls,['fail','ok'])
            jet_cached(c,w,8,4096,True,Budget(),ok);self.assertEqual(calls,['fail','ok','ok'])
        _witness_cache.clear()
    def test_activation_continuation_replay(self):
        from e16.activation_minimum import activation_bounds,replay_activation_bounds
        from e16.v37_search import continue_activation_bounds
        c=small();prior=activation_bounds(c,Budget(),1);target=c['n']
        z=continue_activation_bounds(c,prior,Budget(),1000000,target)
        self.assertGreaterEqual(z['lower'],prior['lower']);self.assertLessEqual(z['upper'],prior['upper']);self.assertEqual(z['lower'],z['upper']);self.assertEqual(replay_activation_bounds(c,z,Budget()),z['lower'])
        q=continue_activation_bounds(c,prior,Budget(),1,target);self.assertEqual(q['lower'],prior['lower']);self.assertEqual(replay_activation_bounds(c,q,Budget()),q['lower'])
        bad=copy.deepcopy(prior);bad['case_sha256']='bad'
        with self.assertRaises(ValueError):continue_activation_bounds(c,bad,Budget(),1000,target)
    def test_roster_unchanged(self):
        specs=roster('full')
        self.assertEqual(len(specs),226)
        self.assertEqual(len({digest(s) for s in specs}),226)
        self.assertEqual(sum(s.get('mode')=='static' for s in specs),24)
        self.assertFalse(assess([],'full',.1))
    def test_reverse_generic_trace(self):
        from run_v37_benchmark import model
        c=model(dict(family='reverse',n=20,seed=123,scope='point'));p=minimum(c,CFG,Budget(seconds=3),123,'point',lambda _:None);g=minimum(c,CFG,Budget(seconds=3),123,'generic',lambda _:None,point_parent=p);min_replay(c,g,CFG,Budget(seconds=5));self.assertEqual((g['trace'][-1]['lower'],g['trace'][-1]['upper']),(g['lower'],g['upper']))

if __name__=='__main__':unittest.main()
