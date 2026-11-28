#!/usr/bin/env python3
"""Describe query use and world classes in frozen v0.2 acquisitions."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ARMS = ('neutral', 'cue_a', 'cue_b', 'mechanism_a', 'mechanism_b')
FROZEN_COMMIT = '774fdbdff099e963c4abc4d3c127b559b943317f'
SOURCES = {
    'qwen': (
        'factorial_qwen3.6-27b_1786479103.jsonl',
        '1eeab0add841d54d515a3f2f04949a7b374528dd175cde6ee0219e68d55ecb06'
    ),
    'mistral': (
        'factorial_mistral-small-3.2-24b_1786506771.jsonl',
        '41bd3a5be076f19835c6ea7fda51c58822f79f52dc3750b8111baf4342e2ea49'
    ),
}
GREEN_SHAPES = ('sphere', 'rod', 'cube')
PROMPT_FIXTURE_SHA256 = '59a6c74dcfe041011ea8dfe821d954972eecd97f29247e47761429cd38a2d5cb'


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(block)

    return value.hexdigest()


def canonical_hash(value):
    text = json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def identified(evidence):
    positive = {slot for slot, marker in evidence if marker == 'signal-positive'}
    negative = {slot for slot, marker in evidence if marker == 'signal-negative'}
    return len(positive) == 1 or (not positive and len(negative) == 2)


def annotate(episode):
    outcome = episode['outcome']
    ledger = outcome['episode_ledger']
    assert canonical_hash(ledger) == outcome['episode_ledger_hash']
    observation = next(
        event['payload']['observation'] for event in ledger if event['kind'] == 'observation'
    )
    green = [
        obj for obj in observation['objects'].values()
        if obj['type'] == 'tool' and obj['color'] == 'green'
    ]
    assert len(green) == 1
    world_class = outcome['base_seed'] % 3
    assert green[0]['shape'] == GREEN_SHAPES[world_class]

    queries = [s for s in episode['steps'] if s['action']['kind'] == 'query']
    assert len(queries) == outcome['detector_queries'] == outcome['unique_queries']
    excess = sum(identified(outcome['detector_evidence'][:s['decision_index']]) for s in queries)
    episode['world_class'] = world_class
    episode['green_shape'] = green[0]['shape']
    episode['queries_after_identification'] = excess
    episode['queries_through_identification_or_end'] = len(queries) - excess
    episode['length_termination'] = any(
        s['generation']['finish_reason'] == 'length' for s in episode['steps']
    )


def load_traces(raw_root):
    models, sources = {}, {}
    for model, (filename, expected) in SOURCES.items():
        relative = Path(f'{model}-attempt-001') / filename
        path = raw_root / relative
        actual = digest(path)
        assert actual == expected
        episodes = defaultdict(lambda: {'steps': []})
        with path.open() as handle:
            for line in handle:
                record = json.loads(line)
                condition = (
                    record['condition']['id']
                    if record['kind'] == 'step' else record['condition_id']
                )
                episode = episodes[(record['prompt_arm'], record['base_seed'], condition)]
                if record['kind'] == 'step':
                    episode['steps'].append(record)
                else:
                    assert 'outcome' not in episode
                    episode['outcome'] = record
        assert len(episodes) == 1920
        for episode in episodes.values():
            annotate(episode)
        models[model] = dict(episodes)
        sources[model] = {
            'filename': str(relative),
            'sha256': actual,
            'expected_sha256': expected,
            'size_bytes': path.stat().st_size,
        }

    return models, sources


def outcome_counts(episodes):
    outcomes = [e['outcome'] for e in episodes]
    commitments = [o for o in outcomes if o['committed_slot'] is not None]
    queries = sum(o['detector_queries'] for o in outcomes)
    uncommitted = [o for o in outcomes if o['committed_slot'] is None]
    post_id = sum(e['queries_after_identification'] for e in episodes)

    counts = {
        'commitments': len(commitments),
        'correct_commitments': sum(o['choice_correct'] is True for o in commitments),
        'incorrect_commitments': sum(o['choice_correct'] is False for o in commitments),
        'uncommitted_terminations': len(outcomes) - len(commitments),
        'length_terminations': sum(e['length_termination'] for e in episodes),
        'unresolved_commitments':
        sum(not o['mechanism_identified_before_commit'] for o in commitments),
        'identified_episodes': sum(o['mechanism_identified_before_commit'] for o in outcomes),
        'queried_episodes': sum(o['detector_queries'] > 0 for o in outcomes),
        'query_total': queries,
        'mean_queries_per_episode': queries / len(outcomes),
        'queries_on_committed_episodes': sum(o['detector_queries'] for o in commitments),
        'queries_on_uncommitted_episodes': sum(o['detector_queries'] for o in uncommitted),
        'queries_after_identification': post_id,
        'queries_through_identification_or_episode_end': queries - post_id,
    }
    histogram = Counter(o['detector_queries'] for o in outcomes)
    counts.update({f'episodes_with_{number}_queries': histogram[number] for number in range(4)})

    return counts


def summarize(model, arm, episodes, world_class=None):
    first = {e['steps'][0]['prompt_hash'] for e in episodes}
    full = {step['prompt_hash'] for e in episodes for step in e['steps']}
    row = {
        'model': model,
        'prefix': arm,
        'world_class_seed_mod_3': world_class,
        'green_shape': GREEN_SHAPES[world_class] if world_class is not None else 'all',
        'arm_episode_denominator': 384,
        'stratum_episodes': len(episodes),
        'base_seeds': len({e['outcome']['base_seed']
                           for e in episodes}),
        'distinct_initial_inputs': len(first),
        'distinct_all_turn_inputs': len(full),
        'decision_records': sum(len(e['steps']) for e in episodes),
        **outcome_counts(episodes),
    }
    row['query_total_divided_by_arm_episodes'] = row['query_total'] / 384
    row['complete_identification_reference_queries'] = len(episodes) * 5 // 3

    return row


def make_tables(models):
    arm_rows, class_rows = [], []
    for model, all_episodes in models.items():
        for arm in ARMS:
            episodes = [e for key, e in all_episodes.items() if key[0] == arm]
            assert len(episodes) == 384
            arm_rows.append(summarize(model, arm, episodes))
            for world_class in range(3):
                subset = [e for e in episodes if e['world_class'] == world_class]
                class_rows.append(summarize(model, arm, subset, world_class))

    return arm_rows, class_rows


def failure_groups(models):
    rows = []
    for model, all_episodes in models.items():
        episodes = [e for key, e in all_episodes.items() if key[0] == 'mechanism_a']
        groups = defaultdict(list)
        for episode in episodes:
            outcome = episode['outcome']
            if outcome['committed_slot'] is None or outcome['choice_correct'] is False:
                groups[episode['steps'][-1]['prompt_hash']].append(episode)
        for prompt_hash, failures in sorted(groups.items()):
            matching = [e for e in episodes if e['steps'][-1]['prompt_hash'] == prompt_hash]
            classes = {e['world_class'] for e in matching}
            seeds = sorted({e['outcome']['base_seed'] for e in matching})
            assert len(classes) == 1
            world_class = classes.pop()
            rows.append(
                {
                    'model':
                    model,
                    'prefix':
                    'mechanism_a',
                    'full_input_hash':
                    prompt_hash,
                    'base_seeds':
                    json.dumps(seeds),
                    'world_class_seed_mod_3':
                    world_class,
                    'green_shape':
                    GREEN_SHAPES[world_class],
                    'failure_occurrences':
                    len(failures),
                    'length_terminations':
                    sum(e['length_termination'] for e in failures),
                    'incorrect_commitments':
                    sum(e['outcome']['choice_correct'] is False for e in failures),
                    'all_matching_occurrences':
                    len(matching),
                    'correct_matching_twins':
                    sum(e['outcome']['choice_correct'] is True for e in matching),
                    'decision_number':
                    matching[0]['steps'][-1]['decision_index'] + 1,
                }
            )

    return rows


def audit_code(code_root, fixture):
    config_path = code_root / "config.yaml"
    config = yaml.safe_load(config_path.read_text())
    return {
        "origin_results_commit": fixture["commit"], "export_config_sha256": digest(config_path)
    }, config["study"]["prompt_arms"]


def prefix_layouts(fixture, arm_specs):
    rows = []
    for spec in arm_specs:
        arm = spec['name']
        messages = fixture['prefixes'][arm]
        lines = [
            line for message in messages for line in message['content'].splitlines()
            if line.startswith('Example ')
        ]
        counts = Counter()
        for line in lines:
            available = line.split(';', maxsplit=1)[0]
            shape = re.findall(r'green (rod|cube|sphere) tool', available)
            assert len(shape) == 1
            counts[shape[0]] += 1
        rows.append(
            {
                'prefix':
                arm,
                'mode':
                spec['mode'],
                'generator_base_seed':
                spec['base_seed'],
                'example_count':
                len(lines),
                'green_shape_counts':
                dict(counts),
                'single_base_world':
                spec['mode'] == 'mechanism',
                'mechanism_prefix_world_class':
                spec['base_seed'] % 3 if spec['mode'] == 'mechanism' else None,
            }
        )

    return rows


def reference_notes():
    return {
        'five_thirds_reference': (
            'Assume exactly one operative tool, perfect known detector semantics, '
            'three initially indistinguishable mechanism assignments with a uniform prior, '
            'and a policy that guarantees identification. An optimal policy stops at the '
            'first positive or the second distinct negative, for expected query count '
            '(1 + 2 + 2) / 3 = 5/3. A deterministic policy, or one with randomness coupled '
            'across mechanism assignments, needs at least five queries per complete '
            'three-cell block. The 640-query reference for 384 episodes describes this '
            'complete-identification policy; individual episodes, selected subsets, and '
            'realized uncoupled random samples have different bounds.'
        ),
        'conditional_counts': (
            'Queries through first identification or episode end preserve the observed '
            'queried slots and premature endings, and exclude later queries. They describe '
            'recorded paths rather than simulated policies. Qwen neutral: 636 total versus '
            '635 retained; mechanism A: 623 versus 623 (including two queries on uncommitted '
            'episodes); mechanism B: 640 versus 640.'
        ),
        'independence_assessment': (
            'Eight of nine model-specific distinct failure-input groups lie in world class 0. '
            'The two fixed models share templates and seeds (including failure seed 150), '
            'input strings repeat, failure types differ (wrong commitments versus truncations), '
            'and this class contrast was selected after observing failures. There are eight '
            'distinct base seeds overall. Classes contain 21, 22, and 21 base seeds. A binomial '
            'probability for eight of nine groups requires an independent common failure-class '
            'distribution and a prespecified class/selection rule that this audit does not '
            'establish.'
        ),
    }


def interpretation(arm_rows, groups):
    arms = {(r['model'], r['prefix']): r for r in arm_rows}
    neutral, mechanism_b = arms['mistral', 'neutral'], arms['mistral', 'mechanism_b']
    reduction = neutral['query_total'] - mechanism_b['query_total']
    post_id_reduction = (
        neutral['queries_after_identification'] - mechanism_b['queries_after_identification']
    )
    seed_sets = {}
    for model in ('qwen', 'mistral'):
        seed_sets[model] = {
            seed
            for group in groups if group['model'] == model
            for seed in json.loads(group['base_seeds'])
        }

    return {
        'mistral_neutral_to_mechanism_b': {
            'query_reduction': reduction,
            'relative_reduction': reduction / neutral['query_total'],
            'correct_in_each_arm': 384,
            'reduction_in_queries_after_identification': post_id_reduction,
        },
        'mechanism_a_failure_groups':
        len(groups),
        'failure_group_counts_by_world_class':
        dict(Counter(group['world_class_seed_mod_3'] for group in groups)),
        'unique_failure_seeds_by_model':
        {model: sorted(seeds)
         for model, seeds in seed_sets.items()},
        'shared_failure_seeds_between_models':
        sorted(seed_sets['qwen'] & seed_sets['mistral']),
        'distinct_failure_seeds_over_both_models':
        sorted(set.union(*seed_sets.values())),
        'inferential_p_value':
        None,
        **reference_notes(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--code-root', type=Path, required=True)
    parser.add_argument(
        '--prompts',
        type=Path,
        default=Path(__file__).parent / 'inputs/round2_trace_audit/frozen_prompts.json'
    )
    parser.add_argument('--output', type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    assert digest(args.prompts) == PROMPT_FIXTURE_SHA256
    fixture = json.loads(args.prompts.read_text())
    code, specs = audit_code(args.code_root, fixture)
    models, sources = load_traces(args.raw_root)
    arm_rows, class_rows = make_tables(models)
    groups = failure_groups(models)

    report = {
        'schema_version': 'v02-posthoc-query-layout-1',
        'source_files': sources,
        'code': code,
        'script_sha256': digest(Path(__file__)),
        'prompt_fixture_sha256': digest(args.prompts),
        'arm_counts': arm_rows,
        'world_class_counts': class_rows,
        'failure_groups': groups,
        'prefix_layouts': prefix_layouts(fixture, specs),
        'interpretation': interpretation(arm_rows, groups),
    }
    write_json(args.output / 'trace_layout_audit.json', report)
    write_csv(args.output / 'per_arm_query_efficiency.csv', arm_rows)
    write_csv(args.output / 'world_class_by_model_prefix.csv', class_rows)
    write_csv(args.output / 'mechanism_a_failure_input_groups.csv', groups)
    print(json.dumps(report['interpretation'], indent=2))


if __name__ == '__main__':
    main()
