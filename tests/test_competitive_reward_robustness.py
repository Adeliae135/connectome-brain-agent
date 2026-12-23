from collections import Counter
import torch
from evaluation.competitive_reward_robustness import ORDERS, episodes, _gradient_train, _stimuli, run


def test_all_orders_balanced_and_gradient_budget():
    for i,order in enumerate(ORDERS):
        sequence=episodes(order,start_positive=i%2==0)
        assert Counter(sequence)=={(0,0):2,(0,1):2,(1,0):2,(1,1):2}
        current,reward=_stimuli([sequence])
        assert reward.count_nonzero()==8 and reward.sum()==0
        for cap in (None,4.,6.,8.):
            w=_gradient_train(episodes((0,)*4,start_positive=True)+sequence,cap)
            assert torch.isfinite(w).all() and w.min()>=0 and w.max()<=8
            if cap is not None:
                assert w.sum()<=cap+1e-12


def test_full_report_matches_controls_and_no_cap_selection():
    report=run()
    assert set(report["results"])=={"uncapped","4.0","6.0","8.0"}
    assert report["protocol"]["selection"]=="report every cap/order/seed; no held-out selection"
    for r in report["results"].values():
        assert r["gap_weights_exact"]
        assert len(r["local"])==len(r["gradient"])==8
        assert [(x["order"],x["seed"]) for x in r["local"]]==[(x["order"],x["seed"]) for x in r["gradient"]]
        for method in ("local_summary","gradient_summary"):
            assert 0<=r[method]["min"]<=r[method]["mean"]<=r[method]["max"]<=1

    assert report["results"]["uncapped"]["local_summary"]["mean"] == .75
    assert report["results"]["uncapped"]["gradient_summary"]["mean"] == 1.
    for cap in ("6.0", "8.0"):
        assert report["results"][cap]["local_summary"]["joint_perfect_cases"] == 8
        assert report["results"][cap]["gradient_summary"]["joint_perfect_cases"] == 8
