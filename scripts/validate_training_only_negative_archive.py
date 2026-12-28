"""Validate a nonidentifying aggregate archive of a fixed negative TRAIN-only run.

No file IDs, sweep IDs, model parameters, source hashes, private path, waveform,
or donor metadata are accepted. This guard validates archival semantics, not
model performance; it never opens NWB or runs a fit.
"""
import argparse,json,math,pathlib
def require(ok,message):
    if not ok:raise ValueError(message)
def keys(v,k):
    require(isinstance(v,dict) and set(v)==set(k.split()),'unexpected or missing archive fields')
def int_range(v,low,high):
    require(type(v) is int and low<=v<=high,'expected bounded integer')
def finite(v,lo,hi):
    require(type(v) in (int,float) and math.isfinite(v) and lo<=v<=hi,'expected bounded number')
def compute_epoch_feasibility(counts):
    """Integer interval and presence feasibility, from observed train-count aggregates."""
    require(isinstance(counts,list) and bool(counts),'missing observed count profile')
    for n in counts:int_range(n,0,10000)
    # tolerance max(2,n/5), exactly in integer fifths: avoid binary-rounding boundaries.
    intervals=[(max(0,(5*n-max(10,n)+4)//5),(5*n+max(10,n))//5) for n in counts]
    intersection=(max(lo for lo,hi in intervals),min(hi for lo,hi in intervals))
    max_overlap=max(sum(lo<=p<=hi for lo,hi in intervals) for p in range(max(hi for lo,hi in intervals)+1))
    max_presence=max(sum(n==0 for n in counts),sum(n>0 for n in counts))
    max_joint=max(sum(lo<=p<=hi and ((n==0)==(p==0)) for n,(lo,hi) in zip(counts,intervals))
                  for p in range(max(hi for lo,hi in intervals)+1))
    return {'intervals':[list(x) for x in intervals],'intersection_exists':intersection[0]<=intersection[1],
            'max_count_pass':max_overlap,'max_presence_pass':max_presence,'max_joint_presence_count_pass':max_joint}
def validate(a):
    keys(a,'schema status scope provider cells repetitions epochs candidate_selection passive actual_training model_aggregates epoch_aggregates anonymous_repeat_profiles failure_analysis resource_limits claims')
    require(a['schema']=='allen_human_noise_training_negative_aggregate_v1' and a['status']=='abstained','incorrect archive identity or result')
    require(a['scope']=='training_only_one_cell_no_heldout_or_biological_validation' and a['provider']=='Allen Institute Cell Types Database','invalid scope')
    require((a['cells'],a['repetitions'],a['epochs'])==(1,4,3),'invalid scope counts')
    c=a['candidate_selection'];keys(c,'objective_candidates full_strict_waveform_voltage_screened_candidates objective_pool_all_full_gates_claim mean_default_training_loss mean_selected_training_loss');require(c['objective_candidates']==37 and c['full_strict_waveform_voltage_screened_candidates']==1 and c['objective_pool_all_full_gates_claim'] is False,'candidate scope inflated')
    finite(c['mean_default_training_loss'],0,100);finite(c['mean_selected_training_loss'],0,100)
    require(c['mean_selected_training_loss']<c['mean_default_training_loss'],'loss mismatch')
    p=a['passive'];keys(p,'train_levels train_LOLO_passes optimizer_all_train_success bound_touched lolo_rmse_mV lolo_gain_fraction independent_passive_holdout_read')
    require(p['train_levels']==p['train_LOLO_passes']==4 and p['optimizer_all_train_success'] is True and p['bound_touched'] is False and p['independent_passive_holdout_read'] is False,'passive scope mismatch')
    require(len(p['lolo_rmse_mV'])==len(p['lolo_gain_fraction'])==4,'LOLO rows mismatch')
    for v,g in zip(p['lolo_rmse_mV'],p['lolo_gain_fraction']):finite(v,0,5);finite(g,.1,1)
    t=a['actual_training'];keys(t,'unique_training_responses noise_training_QC_passes epoch_total observed_spikes firing_epochs silent_epochs holdout_values_read predicted_holdout_written native_numerical_guard_executed actual_attempt_consumed')
    require(t=={'unique_training_responses':8,'noise_training_QC_passes':4,'epoch_total':12,'observed_spikes':51,'firing_epochs':6,'silent_epochs':6,'holdout_values_read':0,'predicted_holdout_written':False,'native_numerical_guard_executed':False,'actual_attempt_consumed':True},'training or holdout scope mismatch')
    models=a['model_aggregates'];keys(models,'default_adex passive_lif selected_objective_candidate')
    for v in models.values():
        keys(v,'observed predicted strict_pass strict_pass_firing strict_pass_silent count_mae mean_epoch_f1 firing_only_mean_f1 micro_f1 conditional_latency_mae_ms conditional_latency_pairs first_within_10ms mean_voltage_rmse_mV mean_voltage_coverage missed_firing false_firing count_fail first_fail_firing event_f1_fail voltage_fail matched_events')
        require(v['observed']==51 and v['strict_pass']==v['strict_pass_firing']+v['strict_pass_silent'],'model counts mismatch')
        for k in ('strict_pass','count_fail','event_f1_fail','voltage_fail'):int_range(v[k],0,12)
        for k in ('strict_pass_firing','strict_pass_silent','missed_firing','false_firing','first_fail_firing','first_within_10ms','conditional_latency_pairs'):int_range(v[k],0,6)
        int_range(v['predicted'],0,10000);int_range(v['matched_events'],0,min(v['predicted'],v['observed']))
        for k in ('mean_epoch_f1','firing_only_mean_f1','micro_f1','mean_voltage_coverage'):finite(v[k],0,1)
        for k in ('count_mae','conditional_latency_mae_ms','mean_voltage_rmse_mV'):finite(v[k],0,10000)
        require(abs(v['micro_f1']-2*v['matched_events']/(v['observed']+v['predicted']))<1e-12,'micro-F1 wrong')
    sel=models['selected_objective_candidate']
    require((sel['predicted'],sel['strict_pass'],sel['strict_pass_firing'],sel['missed_firing'],sel['false_firing'],sel['count_fail'],sel['first_fail_firing'],sel['event_f1_fail'],sel['voltage_fail'])==(40,7,1,2,0,3,2,5,0),'actual known negative result altered')
    require(models['default_adex']['predicted']==160 and models['passive_lif']['predicted']==596,'baseline spike counts altered')
    epochs=a['epoch_aggregates'];require(isinstance(epochs,list) and len(epochs)==3,'invalid epoch aggregate count')
    expected=[([0,0,0,0],0,0,0,4),([0,0,2,3],0,6,0,2),([9,10,13,14],40,143,10,1)]
    for j,v in enumerate(epochs):
        keys(v,'epoch observed_counts_sorted default_predicted_per_repeat lif_predicted_per_repeat selected_predicted_per_repeat selected_strict_pass selected_firing_misses selected_false_firing selected_count_fail selected_first_fail_firing selected_event_f1_fail selected_voltage_fail')
        e=expected[j];require((v['observed_counts_sorted'],v['default_predicted_per_repeat'],v['lif_predicted_per_repeat'],v['selected_predicted_per_repeat'],v['selected_strict_pass'])==e,'epoch matrix mismatch')
        require(v['epoch']==j+1,'epoch rank mismatch')
        for k in ('selected_firing_misses','selected_false_firing','selected_count_fail','selected_first_fail_firing','selected_event_f1_fail','selected_voltage_fail'):int_range(v[k],0,4)
    profiles=a['anonymous_repeat_profiles'];require(isinstance(profiles,list) and len(profiles)==4,'repeat count mismatch')
    for v in profiles:
        keys(v,'observed_spikes_by_epoch selected_predicted_spikes_by_epoch selected_strict_epoch_passes')
        require(len(v['observed_spikes_by_epoch'])==len(v['selected_predicted_spikes_by_epoch'])==3,'repeat length mismatch')
        for x in v['observed_spikes_by_epoch']+v['selected_predicted_spikes_by_epoch']:int_range(x,0,50)
        int_range(v['selected_strict_epoch_passes'],0,3)
    require(sum(sum(x['observed_spikes_by_epoch']) for x in profiles)==51 and sum(x['selected_strict_epoch_passes'] for x in profiles)==7,'repeat aggregate mismatch')
    f=a['failure_analysis'];keys(f,'same_command_shared_deterministic_initial_state epoch2_silent_repeats epoch2_firing_repeats max_epoch2_presence_correct epoch3_allowed_integer_count_intervals_sorted_observed epoch3_count_intersection_exists max_epoch3_count_pass optimistic_total_all_strict_ceiling')
    require(f=={'same_command_shared_deterministic_initial_state':True,'epoch2_silent_repeats':2,'epoch2_firing_repeats':2,'max_epoch2_presence_correct':2,'epoch3_allowed_integer_count_intervals_sorted_observed':[[7,11],[8,12],[11,15],[12,16]],'epoch3_count_intersection_exists':False,'max_epoch3_count_pass':3,'optimistic_total_all_strict_ceiling':9},'infeasibility proof incorrect')
    # Compute the contradiction independently rather than trusting stored proof values.
    observed=[compute_epoch_feasibility(v['observed_counts_sorted']) for v in epochs]
    near,high=observed[1],observed[2]
    require(f['epoch2_silent_repeats']==sum(n==0 for n in epochs[1]['observed_counts_sorted']) and
            f['epoch2_firing_repeats']==sum(n>0 for n in epochs[1]['observed_counts_sorted']) and
            f['max_epoch2_presence_correct']==near['max_presence_pass'],'computed mixed presence ceiling differs')
    require(f['epoch3_allowed_integer_count_intervals_sorted_observed']==high['intervals'] and
            f['epoch3_count_intersection_exists']==high['intersection_exists'] and
            f['max_epoch3_count_pass']==high['max_count_pass'],'computed integer count feasibility differs')
    require(f['optimistic_total_all_strict_ceiling']==sum(x['max_joint_presence_count_pass'] for x in observed),
            'computed deterministic joint ceiling differs')
    r=a['resource_limits'];keys(r,'rss_cap_KiB peak_rss_KiB CPU_cap_s CPU_s wall_cap_s wall_s completed_within_budgets')
    require(r['rss_cap_KiB']==131072 and r['CPU_cap_s']==r['wall_cap_s']==120 and r['completed_within_budgets'] is True,'resource contract altered')
    int_range(r['peak_rss_KiB'],1,131072);finite(r['CPU_s'],0,120);finite(r['wall_s'],0,120)
    q=a['claims'];keys(q,'active_model_promoted strict_square_gate_unchanged biological_validation repeat_variability_proven_biological_noise_floor distributional_metrics_replace_locked_gate no_raw_or_source_ids')
    require(q=={'active_model_promoted':False,'strict_square_gate_unchanged':True,'biological_validation':False,'repeat_variability_proven_biological_noise_floor':False,'distributional_metrics_replace_locked_gate':False,'no_raw_or_source_ids':True},'misleading validation or private-data claim')
    return True
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('aggregate',type=pathlib.Path)
    a=p.parse_args();validate(json.loads(a.aggregate.read_text()));print('PASS: sanitized training-only negative aggregate archive')
