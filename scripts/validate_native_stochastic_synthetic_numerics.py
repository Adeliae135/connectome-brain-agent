"""CPU-only synthetic native-grid historical archive guard; no waveform loading."""
import argparse,hashlib,json,math,pathlib
def require(ok,msg):
    if not ok:raise ValueError(msg)
def keys(v,k):
    require(isinstance(v,dict) and set(v)==set(k.split()),'unexpected/missing fields')
def number(v,a,b):
    require(type(v) in (int,float) and math.isfinite(v) and a<=v<=b,'invalid bounded finite value')
def integer(v,a,b):
    require(type(v) is int and a<=v<=b,'invalid bounded integer')
def close(a,b):
    return math.isclose(a,b,rel_tol=0,abs_tol=1e-12)
def validate(a):
    keys(a,'schema scope fixture_scope workload old_coarse_python new_native_compiled ratios richer_guard synthetic_selection claims')
    require(a['schema']=='native_stochastic_synthetic_resource_and_numerical_negative_aggregate_v1','wrong receipt')
    require(a['scope']=='synthetic_artificial_input_only_no_actual_fit' and a['fixture_scope']=='same_fixed_artificial_fixture_distinct_time_grids','wrong scope')
    z=a['workload'];keys(z,'duration_s folds grid_candidates lanes_per_fold positive_noise_draws_per_fold waveform_paths waveform_epoch_comparisons paired_finer_paths full_forecast_draws future_forecast_draws native_steps finer_steps')
    require(z=={'duration_s':27.27,'folds':4,'grid_candidates':9,'lanes_per_fold':52,'positive_noise_draws_per_fold':8,'waveform_paths':32,'waveform_epoch_comparisons':96,'paired_finer_paths':8,'full_forecast_draws':16,'future_forecast_draws':32,'native_steps':1363500,'finer_steps':2727000},'frozen workload changed')
    for name,dt,fine in (('old_coarse_python',.1,.02),('new_native_compiled',.02,.01)):
        d=a[name];keys(d,'primary_dt_ms finer_dt_ms wall_s CPU_s peak_RSS_KiB wall_cap_s CPU_cap_s RSS_cap_KiB resource_pass full_stages')
        require(d['primary_dt_ms']==dt and d['finer_dt_ms']==fine,'time grid changed')
        require(d['wall_cap_s']==d['CPU_cap_s']==120 and d['RSS_cap_KiB']==131072 and d['resource_pass'] is True,'resource gate altered')
        number(d['wall_s'],0,120);number(d['CPU_s'],0,120);integer(d['peak_RSS_KiB'],1,131072)
        require(d['wall_s']>0 and d['CPU_s']>0 and d['full_stages']==8,'incomplete resource benchmark')
        total=z['duration_s']*1000
        steps=round(total/dt);finer_steps=round(total/fine)
        require(close(steps*dt,total) and close(finer_steps*fine,total),'time grid alignment')
        if name=='new_native_compiled':
            require((steps,finer_steps)==(z['native_steps'],z['finer_steps']),'native step counts incorrect')
    ratio=a['ratios'];keys(ratio,'measured_end_to_end_wall_old_over_new measured_CPU_old_over_new same_dt_kernel_speedup_claim hardware_only_claim')
    old=a['old_coarse_python'];new=a['new_native_compiled']
    require(close(ratio['measured_end_to_end_wall_old_over_new'],old['wall_s']/new['wall_s']) and close(ratio['measured_CPU_old_over_new'],old['CPU_s']/new['CPU_s']),'computed ratio mismatch')
    require(ratio['same_dt_kernel_speedup_claim'] is False and ratio['hardware_only_claim'] is False,'misleading speed claim')
    g=a['richer_guard'];keys(g,'old_coarse_paired_total old_coarse_paired_pass new_paired_total new_paired_pass count_pass first_pass event_F1_pass voltage_pass first_max_ms event_match_window_ms event_F1_required voltage_RMSE_limit_mV mean_per_path_F1 first_abs_range_ms voltage_RMSE_range_mV path_aggregate_results')
    require((g['old_coarse_paired_total'],g['old_coarse_paired_pass'],g['new_paired_total'])==(8,0,8),'old or new numerical scope mismatch')
    require((g['first_max_ms'],g['event_match_window_ms'],g['event_F1_required'],g['voltage_RMSE_limit_mV'])==(.1,.1,1.,.5),'numerical tolerance changed')
    rows=g['path_aggregate_results'];require(len(rows)==8,'missing paths')
    for i,p in enumerate(rows):
        keys(p,'path_ordinal primary_count finer_count conditional_first_abs_ms event_f1_0_1ms masked_voltage_RMSE_mV masked_voltage_coverage count_pass first_pass event_pass voltage_pass failures pass')
        require(p['path_ordinal']==i+1,'path ordinal changed')
        integer(p['primary_count'],1,1000000);integer(p['finer_count'],1,1000000)
        number(p['conditional_first_abs_ms'],0,27270);number(p['event_f1_0_1ms'],0,1);number(p['masked_voltage_RMSE_mV'],0,10000);number(p['masked_voltage_coverage'],0,1)
        # Verify F1 is compatible with an integer chronological one-to-one matched event count.
        matched=p['event_f1_0_1ms']*(p['primary_count']+p['finer_count'])/2
        require(close(matched,round(matched)) and 0<=round(matched)<=min(p['primary_count'],p['finer_count']),'invalid event match count')
        outcomes={'count':p['primary_count']==p['finer_count'],'first_event':p['conditional_first_abs_ms']<=.1+1e-12,
            'event_F1':p['event_f1_0_1ms']==1.,'voltage':p['masked_voltage_RMSE_mV']<=.5}
        require((p['count_pass'],p['first_pass'],p['event_pass'],p['voltage_pass'])==tuple(outcomes.values()),'computed path gate mismatch')
        require(p['failures']==[n for n,ok in outcomes.items() if not ok] and p['pass']==all(outcomes.values()),'incorrect path failure breakdown')
    for k,tag in [('new_paired_pass','pass'),('count_pass','count_pass'),('first_pass','first_pass'),('event_F1_pass','event_pass'),('voltage_pass','voltage_pass')]:
        require(g[k]==sum(x[tag] for x in rows),'computed aggregate count mismatch')
    require((g['new_paired_pass'],g['count_pass'],g['first_pass'],g['event_F1_pass'],g['voltage_pass'])==(2,8,8,2,8),'historical numerical abstention altered')
    require(close(g['mean_per_path_F1'],sum(x['event_f1_0_1ms'] for x in rows)/8),'computed mean F1 mismatch')
    for name,k in [('first_abs_range_ms','conditional_first_abs_ms'),('voltage_RMSE_range_mV','masked_voltage_RMSE_mV')]:
        require(g[name]==[min(x[k] for x in rows),max(x[k] for x in rows)],'computed path range mismatch')
    q=a['synthetic_selection'];keys(q,'eligible_candidates synthetic_candidate_selected fixed_workload_pair_is_selected waveform_comp_count waveform_all_draw_voltage_guard prior_point_gate_unchanged')
    require(q=={'eligible_candidates':0,'synthetic_candidate_selected':False,'fixed_workload_pair_is_selected':False,'waveform_comp_count':96,'waveform_all_draw_voltage_guard':True,'prior_point_gate_unchanged':True},'candidate selection scope altered')
    require(a['claims']=={'full_resource_feasibility':True,'strict_numerical_qualification':False,'actual_fit':False,'source_or_observed_waveform_values_read':0,'holdout_response_values_read':0,'model_promotion':False,'no_source_identity_or_raw':True},'unsupported qualification or data-access claim')
    return True
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=pathlib.Path)
    q=p.parse_args();validate(json.loads(q.receipt.read_text(encoding='utf-8')));print('PASS: synthetic resource/numerical negative archive')
