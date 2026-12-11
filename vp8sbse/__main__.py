"""Command-line entry points for the VP8 study."""
import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from .data import audit_dataset, available_pairs, load_instance
from .fitness import Fitness
from .llm import generate_seeds, load_seeds
from .search import run_search

DATA = 'data/VP8'


def review(front):
    print('\nReview: retrospective recall uses measured later-release data.')
    examples = sorted(front, key=lambda item: item['cost'])
    for index in sorted(set([0, len(examples)//2, len(examples)-1])):
        item = examples[index]
        print(f"  recall={item['recall']} coverage={item['coverage']:.3f} cost={item['cost']:.2f} ({len(item['suite'])} configurations)")
    return {'max_cost': float(input('Maximum test cost in source runtime units: ')),
            'recall_weight': float(input('Recall priority weight: ')),
            'coverage_weight': float(input('Coverage priority weight: '))}


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ('feedback', 'study'):
        command = sys.argv.pop(1)
        if command == 'feedback':
            from .preferences import main as entry
        else:
            from experiments.llm8_comparison import main as entry
        return entry()
    parser = argparse.ArgumentParser(description='VP8 regression test selection',
        epilog='Submission workflow: python -m vp8sbse feedback --help; python -m vp8sbse study --help')
    sub = parser.add_subparsers(dest='command', required=True)
    audit = sub.add_parser('audit')
    audit.add_argument('--data', default=DATA)
    audit.add_argument('--output')
    for name in ('seed', 'run'):
        p = sub.add_parser(name)
        p.add_argument('--data', default=DATA)
        p.add_argument('--old', required=True)
        p.add_argument('--new', required=True)
        p.add_argument('--output', required=True)
        p.add_argument('--threshold', type=float, default=.05)
        p.add_argument('--random-seed', type=int, default=42)
        if name == 'seed':
            p.add_argument('--model')
        else:
            p.add_argument('--method', choices=['random','nsga2','seeded','interactive','greedy','sampled_greedy'], default='nsga2')
            p.add_argument('--budget', type=int, default=200)
            p.add_argument('--population', type=int, default=20)
            p.add_argument('--mutation-rate', type=float)
            p.add_argument('--seed-file')
            p.add_argument('--max-cost', type=float)
            p.add_argument('--recall-weight', type=float, default=2.0)
            p.add_argument('--coverage-weight', type=float, default=1.0)
    batch = sub.add_parser('batch')
    batch.add_argument('config')
    batch.add_argument('output')
    analysis = sub.add_parser('analyze')
    analysis.add_argument('input')
    analysis.add_argument('output')
    args = parser.parse_args()
    if args.command == 'audit':
        result = audit_dataset(args.data)
        result['adjacent_pairs'] = available_pairs(args.data)
        text = json.dumps(result, indent=2)
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(text, encoding='utf-8')
        print(text)
    elif args.command in ('seed', 'run'):
        instance = load_instance(args.data, args.old, args.new, args.threshold)
        if args.command == 'seed':
            load_dotenv()
            model = args.model or os.environ.get('OPENAI_MODEL')
            if not model:
                parser.error('Set OPENAI_MODEL or pass --model')
            result = generate_seeds(instance, args.output, model, args.random_seed)
            print(f"Saved {len(result['accepted_suites'])} validated suites to {args.output}")
            return
        seeds = load_seeds(instance, args.seed_file) if args.seed_file else None
        preference = {'max_cost': args.max_cost, 'recall_weight': args.recall_weight,
                      'coverage_weight': args.coverage_weight} if args.max_cost else None
        def progress(record):
            print(f"evaluations={record['evaluations']} front_size={len(record['front'])}", flush=True)
        result = run_search(args.method, Fitness(instance), instance.n, args.budget, args.random_seed,
                            population_size=args.population, mutation_rate=args.mutation_rate,
                            seed_suites=seeds, preference=preference,
                            review=review if args.method == 'interactive' and preference is None else None,
                            progress=progress)
        result.update(instance=f'{args.old}__{args.new}', threshold=args.threshold,
                      cost_upper_bound=float(instance.new_runtime.sum()),
                      configuration_ids=list(instance.configuration_ids))
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
        print(f"Saved {len(result['front'])} nondominated suites to {args.output}")
    elif args.command == 'batch':
        from .experiments import run_batch
        run_batch(args.config, args.output)
    else:
        from .analysis import analyze
        analyze(args.input, args.output)


if __name__ == '__main__':
    main()

