"""Abstract-aligned VP8 study: historical LLM seed, midpoint preference, held-out scoring."""
from __future__ import annotations
import argparse, hashlib, json, math, random, time
from pathlib import Path
import numpy as np
from vp8sbse.data import Instance, available_pairs, load_instance
from vp8sbse.fitness import Fitness
from vp8sbse.search import run_search, _random_suite

ROOT=Path(__file__).resolve().parents[1]
METHODS={
 'random_search':'random',
 'coverage_greedy':'sampled_greedy',
 'nsga2':'nsga2',
 'matched_random_seed_nsga2':'seeded',
 'llm_seed_nsga2':'seeded',
 'interactive_llm_nsga2':'interactive',
}

def pair_id(pair): return '__'.join(pair)
def safe_value(value):
    if value is None: return None
    if isinstance(value,(float,np.floating)) and (not math.isfinite(float(value))): return None
    return float(value) if isinstance(value,(float,np.floating)) else value

def safe_metrics(values): return {k:safe_value(v) for k,v in values.items()}

def filtered(instance):
    rt=instance.feature_names.index('rtQuality'); tp=instance.feature_names.index('twoPass')
    keep=~((instance.features[:,rt]==1)&(instance.features[:,tp]==1))
    return Instance(instance.pair,instance.feature_names,instance.features[keep],
      tuple(v for v,ok in zip(instance.configuration_ids,keep) if ok),
      instance.old_runtime[keep],instance.new_runtime[keep],instance.regression_threshold)

def common_genome(a,b):
    bi={config:i for i,config in enumerate(b.configuration_ids)}
    ids=[config for config in a.configuration_ids if config in bi]
    ai={config:i for i,config in enumerate(a.configuration_ids)}
    ia=np.asarray([ai[x] for x in ids],dtype=int); ib=np.asarray([bi[x] for x in ids],dtype=int)
    def restrict(x,idx):
        return Instance(x.pair,x.feature_names,x.features[idx],tuple(x.configuration_ids[i] for i in idx),
                        x.old_runtime[idx],x.new_runtime[idx],x.regression_threshold)
    return restrict(a,ia),restrict(b,ib),len(a.configuration_ids)-len(ids),len(b.configuration_ids)-len(ids)

def load_llm_seed(pool_path,training,target,number):
    rec=json.loads(pool_path.read_text(encoding='utf8'))
    if rec.get('target_pair')!=pair_id(target.pair) or rec.get('training_pair')!=pair_id(training.pair):
        raise ValueError(f'LLM pool does not match {training.pair} -> {target.pair}: {pool_path}')
    suites=rec.get('suites',[])
    match=next((s for s in suites if s.get('suite_number')==number),None)
    if match is None: raise ValueError(f'LLM suite number {number} missing in {pool_path}')
    allowed={x:i for i,x in enumerate(training.configuration_ids)}
    indices=[allowed[x] for x in match.get('config_ids',[]) if x in allowed]
    if not indices: raise ValueError(f'LLM suite {number} empty after eligibility join: {pool_path}')
    bits=[0]*training.n
    for i in indices: bits[i]=1
    rec['_candidate_indices']=sorted(allowed[x] for x in rec.get('candidate_ids',[]) if x in allowed)
    return bits,rec,match

def matched_random_suite(n,candidates,size,target_pair,seed):
    """Size-matched control: |LLM seed| configurations drawn uniformly from the same
    candidate pool the model was shown, independently for each target and run seed."""
    rng=random.Random(f'matched|{pair_id(target_pair)}|{seed}')
    pool=candidates if len(candidates)>=size else list(range(n))
    bits=[0]*n
    for i in rng.sample(pool,size): bits[i]=1
    return bits

def preference_profile(instance,profile):
    cap=float(instance.new_runtime.sum())*float(profile['max_cost_fraction'])
    return {'max_cost':cap,'recall_weight':float(profile.get('recall_weight',0)),
            'severity_weight':float(profile.get('severity_weight',0)),
            'coverage_weight':float(profile.get('coverage_weight',.5)),
            'cost_weight':float(profile.get('cost_weight',.5))}

def utility(point,preference):
    cap=float(preference['max_cost']); cost=float(point['cost'])
    if cost>cap: return None
    return (float(preference.get('recall_weight',0))*float(point.get('recall') or 0)
            + float(preference.get('severity_weight',0))*float(point.get('severity_recall') or 0)
            + float(preference.get('coverage_weight',.5))*float(point['coverage'])
            + float(preference.get('cost_weight',.5))*max(0.,1.-cost/cap))

def choose_point(front,preference):
    feasible=[(utility(p,preference),p) for p in front]
    feasible=[x for x in feasible if x[0] is not None]
    if feasible:return max(feasible,key=lambda x:(x[0],-x[1]['cost']))[1]
    return min(front,key=lambda p:p['cost'])

def choose_detection_point(front,preference):
    """Detection-aware choice: within the same training cost cap, take the suite with the
    best training detection score (then coverage, then lower cost). Falls back to the
    coverage/cost rule when the training transition has no regressions."""
    cap=float(preference['max_cost'])
    feasible=[p for p in front if float(p['cost'])<=cap and p.get('detection_score') is not None
              and math.isfinite(float(p['detection_score']))]
    if not feasible: return choose_point(front,preference)
    return max(feasible,key=lambda p:(float(p['detection_score']),float(p['coverage']),-float(p['cost'])))

def score_holdout(suite_indices,target_fitness,target):
    bits=np.zeros(target.n,dtype=np.uint8); bits[list(suite_indices)]=1
    values=safe_metrics(target_fitness(bits.tolist()))
    values['cost_fraction']=float(values['cost'])/float(target.new_runtime.sum())
    return values

def run_one(method,seed,training,target,training_fitness,target_fitness,llm_seed,random_seed_suite,
            preference,budget,population,mutation):
    search_method=METHODS[method]
    if method in ('llm_seed_nsga2','interactive_llm_nsga2'): seed_suites=[llm_seed]
    elif method=='matched_random_seed_nsga2': seed_suites=[random_seed_suite]
    else: seed_suites=None
    first_eval={}
    def record_first(candidate,evaluations):
        if evaluations==1:first_eval.update(candidate)
    started=time.perf_counter()
    result=run_search(search_method,training_fitness,training.n,budget,seed,population_size=population,
      mutation_rate=mutation,seed_suites=seed_suites,
      preference=preference if method=='interactive_llm_nsga2' else None,
      on_evaluation=record_first)
    search_wall=time.perf_counter()-started
    # The next-release measurements are opened only after the search and suite choice are locked.
    for point in result['front']:
        point['heldout']=score_holdout(point['suite'],target_fitness,target)
        point['suite_ids']=[training.configuration_ids[i] for i in point['suite']]
    selected=choose_point(result['front'],preference)
    selected_det=choose_detection_point(result['front'],preference)
    result['method']=method; result['seed']=int(seed); result['training_pair']=pair_id(training.pair)
    result['instance']=pair_id(target.pair); result['budget']=int(budget); result['evaluations']=int(result['evaluations'])
    result['threshold']=float(training.regression_threshold); result['population_size']=int(population)
    result['mutation_rate']=float(mutation); result['search_seconds']=search_wall
    result['training_eligible_configurations']=training.n; result['heldout_eligible_configurations']=target.n
    result['training_regressions']=training_fitness.regression_count; result['heldout_regressions']=target_fitness.regression_count
    result['training_full_cost']=float(training.new_runtime.sum()); result['heldout_full_cost']=float(target.new_runtime.sum())
    result['selected_suite']=selected; result['selected_heldout']=selected['heldout']
    result['selected_detection_suite']=selected_det; result['selected_detection_heldout']=selected_det['heldout']
    result['initial_first_suite']=first_eval.get('suite',[])
    result['initial_first_suite_ids']=[training.configuration_ids[i] for i in result['initial_first_suite']]
    result['initial_first_training']={k:first_eval.get(k) for k in ('detection_score','recall','severity_recall','coverage','cost','severity')}
    result['initial_first_heldout']=score_holdout(result['initial_first_suite'],target_fitness,target)
    if method in ('llm_seed_nsga2','interactive_llm_nsga2'):
        result['initial_llm_seed_ids']=[training.configuration_ids[i] for i,v in enumerate(llm_seed) if v]
        result['initial_llm_seed_training']=safe_metrics(training_fitness(llm_seed))
        result['initial_llm_seed_heldout']=score_holdout([i for i,v in enumerate(llm_seed) if v],target_fitness,target)
    if method=='matched_random_seed_nsga2':
        result['matched_random_seed_ids']=[training.configuration_ids[i] for i,v in enumerate(random_seed_suite) if v]
        ids=[i for i,v in enumerate(random_seed_suite) if v]
        result['matched_random_seed_training']=safe_metrics(training_fitness(random_seed_suite))
        result['matched_random_seed_heldout']=score_holdout(ids,target_fitness,target)
    result['fixed_preference_profile']=dict(preference)
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',default='experiments/abstract_aligned_main.json')
    ap.add_argument('--output',default='results/abstract_aligned_study/main')
    ap.add_argument('--max-targets',type=int,default=None,help='Optional pilot cap, in chronological target transitions')
    ap.add_argument('--max-runs',type=int,default=None,help='Optional pilot cap on newly executed runs')
    ap.add_argument('--only-targets',nargs='+',default=None,help='Run only these target pairs (for parallel workers); finished run files are skipped')
    args=ap.parse_args()
    cfg_path=Path(args.config)
    if not cfg_path.is_absolute(): cfg_path=ROOT/cfg_path
    config=json.loads(cfg_path.read_text(encoding='utf8'))
    def resolve_cfg(value):
        path=Path(value)
        return path if path.is_absolute() else (cfg_path.parent/path).resolve()
    out=Path(args.output)
    if not out.is_absolute(): out=ROOT/out
    run_dir=out/'runs';run_dir.mkdir(parents=True,exist_ok=True)
    data_dir=resolve_cfg(config['data_dir']); pool_dir=resolve_cfg(config['pool_dir'])
    adjacent=available_pairs(data_dir); targets=list(zip(adjacent,adjacent[1:]))
    if config.get('target_pairs')!='all_after_first':
        requested=set(config['target_pairs']); targets=[x for x in targets if pair_id(x[1]) in requested]
    if args.max_targets is not None:targets=targets[:args.max_targets]
    if args.only_targets:targets=[x for x in targets if pair_id(x[1]) in set(args.only_targets)]
    design={**config,'study':'abstract-aligned chronological holdout','targets':[{'training_pair':pair_id(a),'target_pair':pair_id(b)} for a,b in targets],
      'llm_seed_source':'first accepted suite (suite_number 1) of the cached gpt-5.6-luna response for the training pair (seeds/<A>__<B>.json); the model saw the release-pair name and the encoded features of 128 sampled eligible configurations, no runtimes or labels',
      'same_suite_evaluation_budget':True,'initial_population_evaluations_counted':True,
      'primary_methods':{'random_search':'random independent suites','coverage_greedy':'sampled greedy, 16 candidate additions scanned per step, each objective call charged','nsga2':'standard random initialization and NSGA-II','matched_random_seed_nsga2':'same seeded engine; slot 1 holds a random suite of the same size as the LLM suite, drawn from the same 128-candidate pool','llm_seed_nsga2':'one LLM-proposed suite in slot 1 plus 39 random initial members','interactive_llm_nsga2':'same LLM initialization; reveal training Pareto front at half budget; continue under fixed preference'},
      'preference_policy':'hard cap at 10% of training full-suite measured cost; within the cap, equal weight to feature-pair coverage and cost reduction; fitness objectives remain unchanged',
      'suite_choice_rules':{'selected':'preference rule above (coverage + cost saving under the cap); ignores detection','selected_detection':'best training detection score under the same cap; falls back to the preference rule when training has no regressions'},
      'exclusion_rule':'rtQuality=1 and twoPass=1 rows removed from every revision (conservative; the dataset README documents the defect from v1.4.0 on), so every transition has the same 2,256 configurations',
      'statistics_unit':'paired stochastic run seed within a target transition; LLM response pool is fixed per transition and inference is conditional on that cached pool',
      'heldout_protocol':'search and choose a suite using only previous transition measurements; score on next transition after search completion'}
    out.mkdir(parents=True,exist_ok=True); (out/'design.json').write_text(json.dumps(design,indent=2),encoding='utf8')
    run_count=0
    for train_pair,target_pair in targets:
      for threshold in config['thresholds']:
        raw_train=filtered(load_instance(data_dir,*train_pair,float(threshold)))
        raw_target=filtered(load_instance(data_dir,*target_pair,float(threshold)))
        train,target,drop_train,drop_target=common_genome(raw_train,raw_target)
        if train.n==0:raise ValueError(f'No common eligible configurations: {train_pair} -> {target_pair}')
        manifest_path=out/'instances'/f'{pair_id(target_pair)}_t{threshold:.4g}.json'
        manifest_path.parent.mkdir(parents=True,exist_ok=True)
        manifest={'training_pair':pair_id(train_pair),'target_pair':pair_id(target_pair),'threshold':threshold,
          'configuration_count':train.n,'training_configurations_dropped_to_intersection':drop_train,
          'target_configurations_dropped_to_intersection':drop_target,
          'configuration_ids':list(train.configuration_ids),'feature_names':list(train.feature_names)}
        manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf8')
        trfit=Fitness(train); tefit=Fitness(target)
        pool_path=pool_dir/f'{pair_id(target_pair)}.json'
        llm_seed,pool,seed_record=load_llm_seed(pool_path,train,target,int(config['llm_seed_suite_number']))
        pref=preference_profile(train,config['preference'])
        for search_seed in config['search_seeds']:
          random_seed_suite=matched_random_suite(train.n,pool['_candidate_indices'],sum(llm_seed),target_pair,int(search_seed))
          for method in config['methods']:
            name=f"{pair_id(target_pair)}_t{threshold:.4g}_{method}_s{search_seed}.json"
            path=run_dir/name
            if path.exists():continue
            if args.max_runs is not None and run_count>=args.max_runs:
              print(f'Pilot cap reached after {run_count} new runs',flush=True); return
            record=run_one(method,search_seed,train,target,trfit,tefit,llm_seed,random_seed_suite,pref,
              int(config['evaluation_budget']),int(config['population_size']),float(config['mutation_rate']))
            record['seed_suite_number']=int(config['llm_seed_suite_number'])
            record['llm_pool_file']=str(pool_path.relative_to(ROOT))
            record['llm_pool_model']=pool.get('model')
            record['llm_pool_candidate_count']=int(pool.get('candidate_count',0))
            record['llm_pool_generation_seconds']=float(pool.get('api_seconds',0.0))
            record['llm_suite_profile']=seed_record.get('profile')
            tmp=path.with_suffix('.json.tmp');tmp.write_text(json.dumps(record,separators=(',',':'),allow_nan=False),encoding='utf8');tmp.replace(path)
            run_count+=1
            print(f"{run_count}: {pair_id(target_pair)} t={threshold:g} {method} seed={search_seed} evals={record['evaluations']} heldout_R={record['selected_heldout']['recall']} Q={record['selected_heldout']['coverage']:.3f} C={record['selected_heldout']['cost_fraction']:.3f} sec={record['search_seconds']:.2f}",flush=True)
    total=len(list(run_dir.glob('*.json')))
    summary={'run_files':total,'new_runs_this_invocation':run_count,'targets':len(targets),'thresholds':config['thresholds'],'methods':config['methods'],'budget':config['evaluation_budget']}
    (out/'run_manifest.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print('Complete:',summary,flush=True)

if __name__=='__main__':main()
