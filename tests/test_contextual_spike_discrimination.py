from evaluation.contextual_spike_discrimination import run
def test_actual_output_condition_and_frozen_context_scores():
    d=run()
    assert d["same_spike_trace"] and len(d["observed_patterns"])==160
    assert d["train_steps"]==d["test_steps"]==80
    test=d["observed_patterns"][80:]
    distinct=len({tuple(p) for p in test})
    full=sum(p==list(range(8)) for p in test)
    silent=sum(p==[8] for p in test)
    assert d["informative_trace"]==(distinct>=3 and full<80 and silent<80)
    for r in d["rows"].values():
        assert r["test_distinct_patterns"]==distinct and r["test_full_population_steps"]==full and r["test_silent_steps"]==silent
        assert 0<=r["accepted_correct"]<=r["accepted"]<=80
        assert 0<=r["forced_correct"]<=r["known"]<=80
