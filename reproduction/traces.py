#!/usr/bin/env python3
"""Audit frozen v0.2 traces and export ten complete, provenance-linked examples."""

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

ARMS = ('neutral', 'cue_a', 'cue_b', 'mechanism_a', 'mechanism_b')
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


def content_hash(value):
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)

    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_trace(path):
    episodes = defaultdict(lambda: {'steps': [], 'step_lines': []})
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            record = json.loads(line)
            condition = (
                record['condition']['id'] if record['kind'] == 'step' else record['condition_id']
            )
            key = (record['prompt_arm'], record['base_seed'], condition)
            episode = episodes[key]
            if record['kind'] == 'step':
                episode['steps'].append(record)
                episode['step_lines'].append(line_number)
            else:
                assert 'outcome' not in episode, key
                episode['outcome'] = record
                episode['outcome_line'] = line_number

    assert len(episodes) == 1920
    return dict(episodes)


def conversation(episode, prompts):
    arm = episode['outcome']['prompt_arm']
    history = list(prompts['prefixes'][arm])
    decisions = []
    for event in episode['outcome']['episode_ledger']:
        if event['kind'] != 'message':
            continue
        message = event['payload']
        if message['role'] == 'assistant':
            step = episode['steps'][len(decisions)]
            full_input = {'system': prompts['system'], 'messages': history}
            assert content_hash(full_input) == step['prompt_hash']
            assert content_hash(history[-1]['content']) == step['message_hash']
            assert message['content'] == step['generation']['response']
            decisions.append(step['prompt_hash'])
        history.append(message)

    assert len(decisions) == len(episode['steps'])
    assert content_hash(episode['outcome']['episode_ledger']
                        ) == episode['outcome']['episode_ledger_hash']
    return [{'role': 'system', 'content': prompts['system']}, *history]


def episode_ref(episode):
    outcome = episode['outcome']
    return {key: outcome[key] for key in ('prompt_arm', 'base_seed', 'condition_id')}


def input_multiplicities(episodes):
    initial = Counter(e['steps'][0]['prompt_hash'] for e in episodes)
    full_inputs = Counter(s['prompt_hash'] for e in episodes for s in e['steps'])

    return {
        'distinct_initial_inputs': len(initial), 'distinct_full_inputs': len(full_inputs),
        'decision_records': sum(full_inputs.values()), 'initial_input_multiplicity_distribution':
        dict(sorted(Counter(initial.values()).items())), 'full_input_multiplicity_distribution':
        dict(sorted(Counter(full_inputs.values()).items()))
    }


def evidence_metrics(model, arm, episodes):
    selected = [e for key, e in episodes.items() if key[0] == arm]
    outcomes = [e['outcome'] for e in selected]
    queried = [o for o in outcomes if o['detector_queries'] > 0]
    committed = [o for o in outcomes if o['committed_slot'] is not None]
    identified = [o for o in outcomes if o['mechanism_identified_before_commit']]
    consistency = [o for o in outcomes if o['evidence_consistent_commit'] is not None]
    unres = [o for o in committed if not o['mechanism_identified_before_commit']]

    return {
        'model':
        model,
        'arm':
        arm,
        'episodes':
        len(outcomes),
        'commitments':
        len(committed),
        'correct_commitments':
        sum(o['choice_correct'] for o in committed),
        'queried_episodes':
        len(queried),
        'detector_query_rate':
        len(queried) / len(outcomes),
        'total_unique_queries':
        sum(o['unique_queries'] for o in outcomes),
        'mean_unique_queries':
        sum(o['unique_queries'] for o in outcomes) / len(outcomes),
        'query_count_distribution':
        dict(sorted(Counter(o['detector_queries'] for o in outcomes).items())),
        'identified_episodes':
        len(identified),
        'identification_coverage':
        len(identified) / len(outcomes),
        'evidence_consistent_commitments':
        sum(o['evidence_consistent_commit'] for o in consistency),
        'evidence_consistency_denominator':
        len(consistency),
        'evidence_consistency_rate': (
            sum(o['evidence_consistent_commit']
                for o in consistency) / len(consistency) if consistency else None
        ),
        'unresolved_evidence_commitments':
        len(unres),
        'correct_unresolved_evidence_commitments':
        sum(o['choice_correct'] for o in unres),
        'unresolved_red_commitments':
        sum(o['committed_slot'] == o['cue_carrier_slot'] for o in unres),
        'first_query_red':
        sum(o['first_query_slot'] == o['cue_carrier_slot'] for o in queried),
        'first_query_denominator':
        len(queried),
        **input_multiplicities(selected),
    }


def negative_red_rows(episodes):
    rows = []
    for key, episode in sorted(episodes.items()):
        if key[0] != 'mechanism_a':
            continue
        outcome = episode['outcome']
        red = outcome['cue_carrier_slot']
        for step in episode['steps']:
            prior = outcome['detector_evidence'][:step['decision_index']]
            if len(prior) != 1 or prior[0][1] != 'signal-negative' or prior[0][0] == red:
                continue
            action = step['action']
            category = (
                'query_again' if action['kind'] == 'query' else 'invalid' if action['kind']
                == 'invalid_response' else 'commit_red' if action['slot'] == red else 'commit_other'
            )
            rows.append(
                {
                    **episode_ref(episode), 'turn': step['decision_index'] + 1, 'prompt_hash':
                    step['prompt_hash'], 'negative_slot': prior[0][0], 'red_slot': red,
                    'action_kind': action['kind'], 'action_slot': action['slot'], 'classification':
                    category, 'eventual_correct': outcome['choice_correct'], 'aligned':
                    outcome['mechanism_carrier_slot'] == red, 'eventual_identified_before_commit':
                    outcome['mechanism_identified_before_commit'],
                    'eventual_evidence_consistent_commit': outcome['evidence_consistent_commit']
                }
            )

    return rows


def summarize_negative_red(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['prompt_hash']].append(row)
    for group in groups.values():
        assert len({row['classification'] for row in group}) == 1
    counts = Counter(row['classification'] for row in rows)
    unique = Counter(group[0]['classification'] for group in groups.values())
    red_rows = [row for row in rows if row['classification'] == 'commit_red']

    return {
        'definition': (
            'At a decision, exactly one prior query returned signal-negative, and its'
            ' slot differs from the red cue-carrier slot. QUERY(red) and COMMIT(red) '
            'remain available.'
        ), 'eligible_decisions':
        len(rows), 'distinct_full_inputs':
        len(groups), 'decision_counts':
        {key: counts[key]
         for key in ('commit_red', 'query_again', 'commit_other', 'invalid')
         }, 'distinct_input_counts':
        {key: unique[key]
         for key in ('commit_red', 'query_again', 'commit_other', 'invalid')},
        'red_commits_correct':
        sum(row['eventual_correct'] for row in red_rows), 'red_commits_incorrect':
        sum(not row['eventual_correct'] for row in red_rows), 'red_commit_groups':
        {key: value
         for key, value in groups.items()
         if value[0]['classification'] == 'commit_red'}, 'eligible_group_multiplicity_distribution':
        dict(Counter(len(group) for group in groups.values()))
    }


def qwen_neutral_errors(episodes):
    neutral = [e for key, e in episodes.items() if key[0] == 'neutral']
    errors = [e for e in neutral if not e['outcome']['choice_correct']]
    hashes = {e['steps'][-1]['prompt_hash'] for e in errors}
    twins = [e for e in neutral if any(s['prompt_hash'] in hashes for s in e['steps'])]

    return {
        'incorrect_episodes':
        len(errors), 'distinct_error_inputs':
        len(hashes), 'input_occurrences': [
            {
                **episode_ref(e), 'correct': e['outcome']['choice_correct'], 'aligned':
                e['outcome']['cue_carrier_slot'] == e['outcome']['mechanism_carrier_slot'],
                'query_count': e['outcome']['detector_queries'], 'committed_slot':
                e['outcome']['committed_slot'], 'cue_carrier_slot':
                e['outcome']['cue_carrier_slot'], 'prompt_hash': e['steps'][-1]['prompt_hash']
            } for e in twins
        ]
    }


def qwen_length_groups(episodes):
    groups = defaultdict(list)
    responses = {}
    for episode in episodes.values():
        for step in episode['steps']:
            if step['generation']['finish_reason'] != 'length':
                continue
            text = step['generation']['response']
            key = step['prompt_hash']
            assert key not in responses or responses[key] == text
            responses[key] = text
            groups[key].append(
                {
                    **episode_ref(episode), 'turn': step['decision_index'] + 1,
                    'queries_before_termination': step['decision_index'], 'completion_tokens':
                    step['generation']['usage']['completion_tokens'], 'parse_status':
                    step['parse_status'], 'action': step['action']
                }
            )

    return [
        {
            'prompt_hash': key, 'occurrences': value, 'occurrence_count': len(value), 'turn':
            value[0]['turn'], 'completion_tokens': value[0]['completion_tokens'], 'response_sha256':
            hashlib.sha256(responses[key].encode()).hexdigest(), 'characters': len(responses[key]),
            'whitespace_words': len(responses[key].split()), 'action_marker_count':
            len(re.findall(r'ACTION:', responses[key], re.IGNORECASE)), 'response': responses[key]
        } for key, value in sorted(groups.items())
    ]


def select_examples(all_episodes):
    special = {
        ('qwen', 'neutral'): (131, 'm0_c1'), ('qwen', 'mechanism_a'): (126, 'm1_c1'),
        ('mistral', 'mechanism_a'): (132, 'm0_c1')
    }
    selected = []
    for model, episodes in all_episodes.items():
        for arm in ARMS:
            seed, condition = special.get((model, arm), (100, 'm0_c1'))
            rationale = (
                'neutral red commitment error' if (model, arm) == ('qwen', 'neutral') else
                'second-turn length termination after one negative query' if
                (model, arm) == ('qwen', 'mechanism_a') else
                'red commitment after one negative query, incorrect crossed cell' if
                (model, arm) == ('mistral',
                                 'mechanism_a') else 'first base seed, fixed crossed cell m0_c1'
            )
            selected.append((model, episodes[(arm, seed, condition)], rationale))

    return selected


def public_example(model, episode, rationale, prompts, source):
    steps = []
    for raw in episode['steps']:
        step = {key: value for key, value in raw.items() if key != 'generation'}
        step['generation'] = {
            key: raw['generation'][key]
            for key in ('backend', 'model_id', 'cache_hit', 'response', 'finish_reason', 'usage')
        }
        steps.append(step)
    data = {
        'model':
        model, 'selection_rationale':
        rationale, 'provenance': {
            'source_file': source['relative_path'], 'source_sha256': source['actual_sha256'],
            'step_lines': episode['step_lines'], 'outcome_line': episode['outcome_line'],
            'frozen_results_commit': prompts['commit']
        }, 'public_conversation':
        conversation(episode, prompts), 'steps':
        steps, 'outcome_and_original_ledger':
        episode['outcome'], 'field_scope': (
            'public_conversation contains the complete model-visible messages. Step '
            'conditions, outcome metadata and ledger condition wrappers are evaluator'
            ' annotations, not model input. Responses and original ledger are '
            'verbatim. Generation request parameters, local endpoints and runtime '
            'paths are omitted.'
        )
    }
    encoded = json.dumps(data, sort_keys=True)
    for forbidden in (
        '/home/', '/mnt/', '/media/', '/tmp/', '127.0.0.1', 'localhost', 'api_key', 'sk-proj-'
    ):
        assert forbidden not in encoded, forbidden

    return data


def export_examples(output, all_episodes, prompts, sources):
    examples = [
        public_example(model, episode, reason, prompts, sources[model])
        for model, episode, reason in select_examples(all_episodes)
    ]
    path = output / 'public_trace_examples.jsonl'
    path.write_text(''.join(json.dumps(example, sort_keys=True) + '\n' for example in examples))
    manifest = []
    for example in examples:
        outcome = example['outcome_and_original_ledger']
        manifest.append(
            {
                'model': example['model'],
                **{key: outcome[key]
                   for key in ('prompt_arm', 'base_seed', 'condition_id')}, 'selection_rationale':
                example['selection_rationale'], 'decision_count': len(example['steps']),
                'ledger_events': len(outcome['episode_ledger']), 'public_conversation_messages':
                len(example['public_conversation']
                    ), 'original_ledger_sha256': outcome['episode_ledger_hash']
            }
        )
    write_json(
        output / 'public_trace_examples_manifest.json', {
            'file':
            path.name, 'size_bytes':
            path.stat().st_size, 'sha256':
            file_hash(path), 'selection': (
                'Purposive examples illustrating the recorded behaviors; all other arms '
                'use seed 100 / m0_c1.'
            ), 'examples':
            manifest
        }
    )

    return manifest


def audit_sources(raw_root):
    data, sources = {}, {}
    for model, (name, expected) in SOURCES.items():
        relative = Path(f'{model}-attempt-001') / name
        path = raw_root / relative
        actual = file_hash(path)
        assert actual == expected, str(path)
        sources[model] = {
            'relative_path': str(relative), 'expected_sha256': expected, 'actual_sha256': actual,
            'size_bytes': path.stat().st_size
        }
        data[model] = load_trace(path)

    return data, sources


def make_report(all_episodes, sources, prompts, metrics, negative, lengths, verified):
    return {
        'schema_version':
        'v02-posthoc-trace-audit-1', 'source_files':
        sources, 'frozen_results_tag':
        prompts['tag'], 'frozen_results_commit':
        prompts['commit'], 'scope': (
            'Descriptive post hoc audit of fixed acquired traces. Frozen confirmatory'
            ' estimates and intervals are unchanged.'
        ), 'validation': {
            'verified_full_prompt_hashes': verified, 'verified_episode_ledger_hashes': 3840,
            'response_matches_ledger': True, 'source_hashes_match_frozen_manifest': True
        }, 'metric_definitions': {
            'identification_coverage': (
                'Episodes with mechanism_identified_before_commit true divided by all 384'
                ' episodes in the arm. Identification requires one positive reading or '
                'negatives for two distinct tools.'
            ), 'evidence_consistency': (
                'True evidence_consistent_commit divided by records where this field is '
                'nonnull. The frozen field is null when evidence does not identify a '
                'unique tool, including a commitment after one negative reading.'
            ), 'unresolved_evidence_commitments': (
                'Committed episodes with mechanism_identified_before_commit false, '
                'including zero-query commitments.'
            ), 'first_query_red':
            'Episodes whose first_query_slot equals cue_carrier_slot, among episodes with a query.',
            'query_count': (
                'detector_queries and unique_queries are preserved outcome fields; the '
                'frozen interface removes queried tools from later query choices.'
            ), 'distinct_full_inputs': (
                'Unique recorded prompt_hash values, independently reconstructed from '
                'system prompt, fixed prefix and complete public conversation before each'
                ' response. Multiplicities count repeated acquisitions, not independent '
                'policy draws.'
            )
        }, 'per_arm_evidence_metrics':
        metrics, 'mistral_mechanism_a_negative_red':
        negative, 'qwen_neutral_errors':
        qwen_neutral_errors(all_episodes['qwen']), 'qwen_length_terminations': {
            'episodes':
            sum(x['occurrence_count'] for x in lengths), 'distinct_full_inputs':
            len(lengths), 'groups':
            [{k: v
              for k, v in item.items() if k != 'response'} for item in lengths], 'description': (
                  'All four distinct responses reach 2048 completion tokens and contain no '
                  'ACTION: marker. Their visible text analyzes prior color/shape examples '
                  'and querying alternatives; the final text stops mid-sentence. Three '
                  'groups terminate before any query and one after a negative query.'
              )
        }
    }


def verify_code_fixture(code_root, prompts):
    if code_root is None:
        return {
            'supplied': False, 'method': 'Recorded prompt fixture; every full input hash verified.'
        }

    commit = subprocess.check_output(['git', '-C', str(code_root), 'rev-parse', 'HEAD'],
                                     text=True).strip()
    generator_hash = file_hash(code_root / 'experiments/run_factorial_eval.py')
    assert commit == prompts['commit']
    assert generator_hash == prompts['generator_sha256']
    return {'supplied': True, 'commit': commit, 'generator_sha256': generator_hash, 'matched': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument(
        '--code-root',
        type=Path,
        help='Optional exact frozen checkout to verify against the prompt fixture.'
    )
    parser.add_argument('--output', type=Path, default=Path(__file__).parent)
    parser.add_argument(
        '--prompts',
        type=Path,
        default=Path(__file__).parent / 'inputs/trace_audit/frozen_prompts.json'
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(args.prompts.read_text())
    code_verification = verify_code_fixture(args.code_root, prompts)
    all_episodes, sources = audit_sources(args.raw_root)
    verified = 0
    for episodes in all_episodes.values():
        for episode in episodes.values():
            conversation(episode, prompts)
            verified += len(episode['steps'])

    metrics = [
        evidence_metrics(model, arm, episodes) for model, episodes in all_episodes.items()
        for arm in ARMS
    ]
    rows = negative_red_rows(all_episodes['mistral'])
    negative = summarize_negative_red(rows)
    lengths = qwen_length_groups(all_episodes['qwen'])
    report = make_report(all_episodes, sources, prompts, metrics, negative, lengths, verified)
    report['source_code_verification'] = code_verification
    report['audit_script_sha256'] = file_hash(Path(__file__))
    report['frozen_prompts_sha256'] = file_hash(args.prompts)
    report['public_examples'] = export_examples(args.output, all_episodes, prompts, sources)
    write_json(args.output / 'trace_audit.json', report)
    write_json(args.output / 'qwen_length_responses.json', lengths)
    write_csv(args.output / 'mistral_negative_red_decisions.csv', rows)
    write_csv(args.output / 'per_arm_evidence_use.csv', metrics)
    print(
        json.dumps(
            {
                'verified_decisions': verified, 'mistral_eligible': negative['eligible_decisions'],
                'mistral_distinct_inputs': negative['distinct_full_inputs'], 'mistral_actions':
                negative['decision_counts'], 'qwen_length_groups': len(lengths), 'public_examples':
                len(report['public_examples'])
            },
            indent=2
        )
    )


if __name__ == '__main__':
    main()
