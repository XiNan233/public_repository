"""Synthetic method tests plus small frozen-output checks; no real-data refitting."""
from copy import deepcopy
from fractions import Fraction as F
import math
from pathlib import Path
import sys
import unittest

from delayed_readouts import opportunity_selection as opportunity
from delayed_readouts import score_information as information
from delayed_readouts.reference_checks import rows, rate, check_references


class Context:
    stage_seconds = {}
    @staticmethod
    def check_time():
        pass
    check = check_time
    @staticmethod
    def require(condition,message):
        if not condition:
            raise ValueError(message)


def toy_grid():
    grid={}
    endpoints={}
    for domain in opportunity.DOMAINS:
        for family in opportunity.METHODS:
            for index,lam in enumerate(opportunity.LAMBDAS):
                for seed in opportunity.SEEDS[domain]:
                    for delay in opportunity.DELAYS:
                        key=(domain,family,lam,seed,delay)
                        success=index+10
                        classes={label:dict(successes=success,q=F(success,8*(12-delay))) for label in (0,1)}
                        cell=dict(id=str(key),domain=domain,method=family,seed=seed,delay=delay,
                                  Q=F(success,96),mean_state=F(1000),peak=1200,classes=classes,
                                  raw=dict(availability_json="{}"))
                        grid[key]=cell
                        endpoints[cell["id"]]={"primary":dict(value=cell["Q"],raw=dict(n=str(success),d="96",
                             percent="0",missing_type="defined",own_Em_available="True",own_Em_json="[]",
                             historical_secondary_eligible_json="[]"))}
    return grid,endpoints


def analyze(grid,endpoints):
    return opportunity.analyze(opportunity,Context(),grid,endpoints,["primary"])


class OpportunityTests(unittest.TestCase):
    def test_evaluation_outcomes_cannot_select_policy(self):
        grid,endpoints=toy_grid()
        _,before=analyze(grid,endpoints)
        changed=deepcopy(grid)
        for key,cell in changed.items():
            domain,_,_,seed,delay=key
            if seed in opportunity.SEEDS[domain][2:]:
                for c in cell["classes"].values():
                    c.update(successes=0,q=F(0))
                cell["Q"]=F(0)
        _,after=analyze(changed,endpoints)
        self.assertEqual(before,after)

    def test_four_rule_normalization_fixture(self):
        grid,endpoints=toy_grid()
        for (domain,_,lam,seed,delay),cell in grid.items():
            if seed not in opportunity.SEEDS[domain][:2]:
                continue
            success=40 if lam==F(".001") and delay==4 else 30 if lam==F(".01") and delay==8 else 0
            for c in cell["classes"].values():
                c.update(successes=success,q=F(success,8*(12-delay)))
            cell["Q"]=F(success,96)
        _,choices=analyze(grid,endpoints)
        for domain in opportunity.DOMAINS:
            for family in opportunity.METHODS:
                self.assertEqual([choices[domain,family,r] for r in opportunity.RULES],
                                 [F(".001"),F(".01"),F(".001"),F(".01")])

    def test_global_worst_is_not_average_cohort_worst(self):
        grid,endpoints=toy_grid()
        domain,family="Image",opportunity.METHODS[0]
        # Only one of four evaluation cohorts has a class-regret tail.
        for lam in opportunity.LAMBDAS:
            cell=grid[domain,family,lam,64513,4]
            success=32 if lam==F(".001") else 0
            for c in cell["classes"].values():
                c.update(successes=success,q=F(success,64))
            cell["Q"]=F(success,96)
        # Equal evaluation candidates elsewhere remove the other tails.
        for key,cell in grid.items():
            d,m,_,seed,delay=key
            if d==domain and m==family and seed in (64513,64514) and (seed,delay)!=(64513,4):
                for c in cell["classes"].values():c.update(successes=10,q=F(10,8*(12-delay)))
                cell["Q"]=F(10,96)
        tables,_=analyze(grid,endpoints)
        record=next(r for r in tables["evaluation_domain_results.csv"] if
                    r["domain"]==domain and r["method"]==family and r["rule"]=="raw_mean_Q")
        self.assertEqual(rate(record,"raw_global_worst_regret"),F(1,3))
        self.assertEqual(rate(record,"raw_cohort_worst_regret"),F(1,12))


class ScoreInformationTests(unittest.TestCase):
    def test_transition_export_preserves_measured_zeros(self):
        pop=dict(domain="Image",pair_index=0,seed=1,delay=4,total=1,finite_represented=1,
                 NULL_represented=0,headout=0,routes={},represented_ties={},headout_ties={},
                 represented_gate_vs_U={"both_correct":1},represented_gate_vs_R={},
                 headout_gate_vs_U={},headout_gate_vs_R={})
        learned=[dict(pair_index=0,class_label=2,support=3,
                      fitting_mean_delta_g_R_minus_U=F(1,7),route="R")]
        tables=information.public_tables(dict(selected={},pairs=[]),[pop],learned)
        rule=tables["score_information_gate_rules.csv"][0]
        self.assertEqual((rule["fitting_mean_delta_margin_n"],rule["fitting_mean_delta_margin_d"]),(1,7))
        records=[r for r in tables["score_information_transitions.csv"]
                 if r["comparison"]=="represented_gate_vs_U"]
        self.assertEqual(len(records),6)
        self.assertEqual(next(r["count"] for r in records if r["cell"]=="reference_only_correct"),0)

    def test_strict_zero_and_selection_separation(self):
        pairs={}
        classes={}
        for pair,(seed,delay) in enumerate((s,d) for s in (64511,64512,64513,64514) for d in (4,8)):
            pairs["nominal_anchor_geometry",pair]=dict(domain="Image",seed=seed,delay=delay)
            for label in (0,1):
                c=information.class_accumulator();c["n"]=1
                c["strict_U"],c["strict_R"]=(1,0) if label==0 else (0,1)
                c["events"][F(1,2)]=[0,1] if label==0 else [1,0]
                classes[pair,label]=c
        split={"Image":dict(selection=[64511,64512],evaluation=[64513,64514])}
        before=information.select_theta("Image",classes,pairs,split,Context())
        self.assertEqual(before["theta"],0)
        root=next(r for r in before["curve"] if r["theta"]==F(1,2))
        self.assertEqual(root["value"],0)  # zero is not positive
        changed=deepcopy(classes)
        for (pair,_),c in changed.items():
            if pairs["nominal_anchor_geometry",pair]["seed"] in (64513,64514):
                c["strict_U"]=99;c["events"].clear()
        after=information.select_theta("Image",changed,pairs,split,Context())
        self.assertEqual(before,after)

    def test_router_never_uses_truth_or_margin_and_headout_is_not_NULL(self):
        row=dict(truth="1",g_U="1",g_R="-1",population_status="headout",
                 U_status_name="TRUTH_HEADOUT",R_status_name="TRUTH_HEADOUT")
        table={(0,7):dict(effect=F(1),route_R=True)}
        first=information.choose_gate(row,0,table,7,8,1,1)
        changed=dict(row,truth="8",g_U="-100",g_R="100")
        self.assertEqual(first,information.choose_gate(changed,0,table,7,8,1,1))
        self.assertEqual(first[:2],("R",8))

    def test_winner_envelope_and_latent_competitor_counterexample(self):
        r=math.sqrt(21);c=(r-3)/12;d=(r+3)/12;e=-r/6
        first=((c,d,e,0),(c,e,d,0))
        t=(math.sqrt(42)-6)/24
        second=((t,t+.5,t+.25,-3*t-.75),(t,t+.25,t+.5,-3*t-.75))
        def margin(vector):return vector[0]-max(vector[1:])
        def blend(pair):return tuple((x+y)/2 for x,y in zip(*pair))
        for pair in (first,second):
            for expected,vector in zip((1,2),pair):
                self.assertAlmostEqual(sum(vector),0)
                self.assertAlmostEqual(sum(x*x for x in vector),1)
                self.assertAlmostEqual(margin(vector),-.5)
                self.assertEqual(max(range(4),key=vector.__getitem__),expected)
        self.assertAlmostEqual(margin(blend(first)),c)  # zero competitor matters
        self.assertAlmostEqual(margin(blend(second)),-3/8)
        self.assertEqual(information.sharp_wrong_winner_gap(-.5,-.5,.5),-.5)
        self.assertGreater(information.sharp_wrong_winner_gap(-1.4,-1.4,.5),-1.4)


class FrozenReferenceTests(unittest.TestCase):
    def test_known_archived_four_policy_choices_and_Q(self):
        directory=Path(__file__).resolve().parents[1]/"reference_results"
        archive=rows(directory,"opportunity_selection_evaluation_domain_results.csv")
        expected={
            ("Image","Exact ridge"):([100,100,10,100],[F(1037,7680),F(1037,7680),F(3031,23040),F(1037,7680)]),
            ("Image","Robust Frequent Directions ridge"):([10,100,100,100],[F(509,3840),F(619,4608),F(619,4608),F(619,4608)]),
            ("Audio","Exact ridge"):([100]*4,[F(2069,11520)]*4),
            ("Audio","Robust Frequent Directions ridge"):([100,100,10,10],[F(2069,11520)]*2+[F(353,1920)]*2),
            ("Text","Exact ridge"):([10,100,10,10],[F(59,384),F(701,4608),F(59,384),F(59,384)]),
            ("Text","Robust Frequent Directions ridge"):([10]*4,[F(241,1536)]*4)}
        for key,(lambdas,values) in expected.items():
            group={r["rule"]:r for r in archive if (r["domain"],r["method"])==key}
            self.assertEqual([F(group[rule]["lambda"]) for rule in opportunity.RULES],list(map(F,lambdas)))
            self.assertEqual([rate(group[rule],"Q") for rule in opportunity.RULES],values)

    def test_frozen_reductions_without_selection(self):
        result=check_references(Path(__file__).resolve().parents[1]/"reference_results")
        self.assertEqual(result["chosen_lambda_Q_rows"],24)
        self.assertEqual(result["own_population_endpoint_rows"],360)
        self.assertEqual(result["policy_selections"],0)


if __name__=="__main__":
    unittest.main()
