"""Live interactive demo: show the midpoint Pareto front, record a person’s choice, continue."""
import argparse,json,random
from pathlib import Path
import numpy as np
from vp8sbse.data import load_instance
from vp8sbse.fitness import Fitness
from vp8sbse.search import run_search, _random_suite
from experiments.abstract_aligned_study import ROOT,filtered,common_genome,preference_profile,choose_point,choose_detection_point,score_holdout,pair_id
from experiments.llm8_comparison import load_llm_suites, POOL_DIR

DATA=ROOT/'data'/'VP8'
DEFAULT_TRAIN=('v1.2.0','v1.3.0')
DEFAULT_TARGET=('v1.3.0','v1.4.0')
POOL=POOL_DIR
BUDGET=640

def representatives(front,limit=10):
    chosen=[]; seen=set()
    keys=[('detection_score',True),('recall',True),('severity_recall',True),('coverage',True),('cost',False)]
    for key,high in keys:
        valid=[p for p in front if p.get(key) is not None]
        if not valid:continue
        p=(max if high else min)(valid,key=lambda x:x[key]); ident=tuple(p['suite'])
        if ident not in seen:chosen.append(p);seen.add(ident)
    for p in sorted(front,key=lambda x:x['cost']):
        ident=tuple(p['suite'])
        if ident not in seen:chosen.append(p);seen.add(ident)
        if len(chosen)>=limit:break
    return chosen[:limit]

def make_profile(choice,cap_fraction,training):
    profile={'max_cost_fraction':cap_fraction,'recall_weight':0.,'severity_weight':0.,'coverage_weight':.5,'cost_weight':.5}
    if choice==2:profile.update({'recall_weight':.5,'severity_weight':.5,'coverage_weight':0.,'cost_weight':0.})
    elif choice==3:profile.update({'coverage_weight':0.,'cost_weight':1.})
    return preference_profile(training,profile),profile

def run(auto=False,output=None):
    training,target,_,_=common_genome(
        filtered(load_instance(DATA,*DEFAULT_TRAIN,.05)),
        filtered(load_instance(DATA,*DEFAULT_TARGET,.05)))
    llm_suites,pool=load_llm_suites(POOL/f'{pair_id(DEFAULT_TARGET)}.json',DEFAULT_TARGET,training,target)
    rng=random.Random(f'common|{pair_id(DEFAULT_TARGET)}|901')
    common=[_random_suite(training.n,rng) for _ in range(40)]
    initial=[s['bits'] for s in llm_suites]+common[8:]
    evaluator=Fitness(training); holder={}; auto_profile={'max_cost_fraction':.10,'recall_weight':0.,'severity_weight':0.,'coverage_weight':.5,'cost_weight':.5}
    def show_and_ask(front):
        print('\n=== Engineer review at evaluation 320 ===')
        print('All values below come from the prior transition and are training scores.')
        print('ID | detection | recall | severity recall | pair coverage | cost/full cost | suite size')
        for i,p in enumerate(representatives(front),1):
            print(f"{i:02d} | {(p.get('detection_score') or 0.0):.3f} | {p.get('recall') if p.get('recall') is not None else 'NA'} | {p.get('severity_recall') if p.get('severity_recall') is not None else 'NA'} | {p['coverage']:.3f} | {p['cost']/training.new_runtime.sum():.3%} | {len(p['suite'])}")
        if auto:
            pref,raw=make_profile(1,.10,training);holder.update(raw_profile=raw,participant_choice='automated default',participant_choice_text='balanced coverage and cost (automated default)',max_cost_fraction=.10)
            return pref
        print('\nChoose how the next 320 evaluations should rank candidates:')
        print('1. Balance feature-pair coverage and test cost (default)')
        print('2. Prioritize recall and severity')
        print('3. Prioritize the smallest feasible suite')
        choice=input('Preference [1]: ').strip() or '1'
        if choice not in ('1','2','3'):choice='1'
        rawcap=input('Maximum suite cost as % of full prior test cost [10]: ').strip() or '10'
        try:cap_fraction=min(.50,max(.01,float(rawcap)/100))
        except ValueError:cap_fraction=.10
        pref,raw=make_profile(int(choice),cap_fraction,training)
        holder.update(raw_profile=raw,participant_choice=choice,participant_choice_text={'1':'balance coverage and test cost','2':'prioritize regression recall and severity','3':'prioritize the smallest feasible suite'}[choice],max_cost_fraction=cap_fraction)
        print(f"Preference saved. Continuing with cost cap {cap_fraction:.0%}.")
        return pref
    def progress(row):
        print(f"evaluations={row['evaluations']} pareto_suites={len(row['front'])}",flush=True)
    print(f"Training pair: {pair_id(DEFAULT_TRAIN)}. Target performance is scored only after the suite is locked.")
    print(f"LLM model: {pool.get('model')} | eligible configurations: {pool.get('candidate_count')} | cached LLM suites: {[s['suite_number'] for s in llm_suites]}")
    result=run_search('interactive',evaluator,training.n,BUDGET,seed=901,population_size=40,mutation_rate=.0004,
      initial_population=initial,review=show_and_ask,progress=progress)
    if 'raw_profile' not in holder:
        raw={'max_cost_fraction':.10,'recall_weight':0.,'severity_weight':0.,'coverage_weight':.5,'cost_weight':.5}
        holder.update(raw_profile=raw,participant_choice_text='balanced coverage and cost (automated default)',max_cost_fraction=.10)
    choice = int(holder.get('participant_choice', 1)) if not auto else 1
    pref,_=make_profile(choice,float(holder['max_cost_fraction']),training)
    # Use only the preference supplied at the midpoint to select the returned suite.
    chosen=(choose_detection_point(result['front'],pref) if choice == 2
            else choose_point(result['front'],pref))
    chosen_ids=[training.configuration_ids[i] for i in chosen['suite']]
    # The suite is locked before measuring the next release pair.
    target_fitness=Fitness(target)
    actual=score_holdout(chosen['suite'],target_fitness,target)
    saved={'training_pair':pair_id(DEFAULT_TRAIN),'heldout_pair':pair_id(DEFAULT_TARGET),'threshold':.05,
      'budget':BUDGET,'review_evaluation':result['review']['evaluations'],'participant_choice':holder['participant_choice_text'],
      'preference_profile':result['review']['preference'],'shown_front':result['review']['front'],
      'selected_suite_ids':chosen_ids,'training_selected_objectives':{k:chosen.get(k) for k in ['detection_score','recall','severity_recall','coverage','cost']},
      'heldout_metrics_after_lock':actual,'evaluations':result['evaluations'],'search_seconds':result['elapsed_seconds'],
      'llm_model':pool.get('model'),'llm_pool_file':str((POOL/f'{pair_id(DEFAULT_TARGET)}.json').relative_to(ROOT)),
      'limitation':'One live preference demonstration, not a human-subject evaluation.'}
    path=Path(output) if output else ROOT/'results'/'abstract_aligned_study'/'live_demo.json'
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(saved,indent=2,allow_nan=False),encoding='utf8')
    print('\n=== Search complete ===')
    print(f"Selected suite size: {len(chosen_ids)}")
    print(f"Held-out recall: {actual['recall']}")
    print(f"Held-out severity recall: {actual['severity_recall']}")
    print(f"Held-out feature-pair coverage: {actual['coverage']:.3f}")
    print(f"Held-out cost fraction: {actual['cost_fraction']:.3%}")
    print(f"Saved: {path}")

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--auto',action='store_true',help='Use the documented profile for a non-interactive smoke run');ap.add_argument('--output')
    args=ap.parse_args();run(auto=args.auto,output=args.output)
