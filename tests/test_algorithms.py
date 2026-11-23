"""Independent mathematical fixtures and invariant checks."""
import unittest
import numpy as np
from lab1.main import objective,run as run1
from lab2.main import metrics,generate as generate2,run as run2,repair,Evaluator
from lab3.main import fronts,crowding,environmental,objectives,run as run3
from lab4.main import ox,decode,validate,risk_violation,generate as generate4,run as run4

class MathematicalTests(unittest.TestCase):
    def test_variant(self):
        self.assertEqual(1+(17*13+7+26)%20,15)
        self.assertEqual(5+15%6,8)
    def test_weighted_sphere(self):
        self.assertEqual(objective(np.zeros(8)),0)
        self.assertEqual(objective(np.ones(8)),36)
        self.assertEqual(objective(np.arange(1,9)),1296)  # sum i^3 = (8*9/2)^2
    def test_lab1_budget_replay_elitism(self):
        a,trace,x=run1(17,'ga_sigma015',600)
        b,other,y=run1(17,'ga_sigma015',600)
        self.assertEqual(a['evaluations'],600); np.testing.assert_array_equal(x,y)
        self.assertEqual(trace,other); self.assertTrue(np.all(np.diff([t['best'] for t in trace])<=0))
        self.assertTrue(np.all(abs(x)<=10)); self.assertAlmostEqual(objective(x),a['objective'])
    def test_station_constraints_on_hand_example(self):
        data=dict(cover=np.eye(3,dtype=bool),costs=np.array([2,3,5]),weights=np.array([1,2,1]),budget=5,minimum_coverage=.75)
        self.assertTrue(metrics([1,1,0],data)['feasible'])
        self.assertFalse(metrics([0,0,0],data)['feasible'])
        self.assertFalse(metrics([1,1,1],data)['feasible'])
        self.assertEqual(metrics([1,1,0],data)['coverage'],.75)
    def test_repair_budget_and_replay(self):
        data=generate2()
        for method in ('penalty_uniform','repair_uniform'):
            a,trace,x=run2(19,method,data,600)
            b,other,y=run2(19,method,data,600)
            self.assertEqual(a['evaluations'],600); self.assertEqual(trace,other)
            if x is not None: np.testing.assert_array_equal(x,y); self.assertTrue(metrics(x,data)['feasible'])
        e=Evaluator(data,6000); bits,info=repair(np.ones(36,bool),e)
        self.assertLessEqual(info['cost'],data['budget']); self.assertGreater(e.used,1)
    def test_pareto_known_fronts_and_duplicates(self):
        f=np.array([[1,4],[2,2],[4,1],[3,3],[5,5],[2,2]],float)
        result=fronts(f)
        self.assertEqual(set(result[0]),{0,1,2,5})
        self.assertEqual(set(result[1]),{3}); self.assertEqual(set(result[2]),{4})
    def test_crowding_and_survival(self):
        f=np.array([[0,3],[1,2],[2,1],[3,0]],float)
        c=crowding(f); self.assertTrue(np.isinf(c[0]) and np.isinf(c[-1]))
        x,y=environmental(np.arange(4)[:,None],f,2)
        self.assertEqual(set(x[:,0]),{0,3})
        self.assertTrue(np.all(np.isfinite(crowding(np.ones((5,3))))))
    def test_nsga_replay_budget(self):
        ref=objectives([[0,0,0],[1,1,1]])
        for method in ('nsga2','weighted_sum'):
            a,_,x,f=run3(20,method,ref,180); b,_,y,g=run3(20,method,ref,180)
            np.testing.assert_array_equal(x,y); np.testing.assert_array_equal(f,g)
            self.assertEqual(a['evaluations'],180); self.assertTrue(np.all((x>=0)&(x<=1)))
            self.assertEqual(len(fronts(f)),1)
    def test_risk_constraint(self):
        data=dict(risk_deadline=52,max_late_fraction=1/6)
        self.assertEqual(risk_violation(np.array([40,41,42,43,44,53]),data),0)
        self.assertAlmostEqual(risk_violation(np.array([40,41,42,43,53,54]),data),1/6)
    def test_ox_is_permutation(self):
        rng=np.random.default_rng(4)
        for _ in range(100):
            child=ox(rng.permutation(24),rng.permutation(24),rng)
            self.assertEqual(sorted(child),list(range(24)))
    def test_schedule_exact_small_case(self):
        data=dict(horizon=30,capacity=np.array([1,1]),demands=np.ones((3,2),int),predecessors=[[],[0],[0]],work_period=7,work_slots=5)
        dur=np.array([2,2,2]); value,s,e=decode(np.array([2,1,0]),dur,data)
        np.testing.assert_array_equal(s,[0,7,2]); self.assertEqual(value,9)
        self.assertTrue(validate(s,e,dur,data))
        bad=s.copy(); bad[1]=4
        self.assertFalse(validate(bad,bad+dur,dur,data))
    def test_all_schedule_scenarios_and_replay(self):
        data=generate4(); rng=np.random.default_rng(5)
        for _ in range(3):
            order=rng.permutation(24)
            for dur in np.concatenate((data['train'],data['test'])):
                _,s,e=decode(order,dur,data); self.assertTrue(validate(s,e,dur,data))
        for method in ('ga','memetic'):
            a,t,x,_,_=run4(21,method,data,60); b,u,y,_,_=run4(21,method,data,60)
            self.assertEqual(a['evaluations'],60); self.assertEqual(t,u); np.testing.assert_array_equal(x,y)

if __name__=='__main__': unittest.main()
