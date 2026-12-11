"""Score frozen predictions against independently reviewed player identities."""
from collections import Counter
from pathlib import Path

from .data import METHODS, digest, load_manifest, load_trace, read_json, require, validate_annotation


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def prediction_label(row, method, mapping):
    prediction = row['methods'][method]
    owner = prediction['owner']
    if owner != -1:
        # An unmapped prediction remains an error, including on unknown frames.
        return mapping.get((row['frame_index'], owner), f'__unmapped_track_{owner}'), True
    return ('__no_owner' if prediction['state'] == 'unassigned' else '__unknown'), False


def truth_label(label):
    if label['state'] == 'controlled':
        return label['owner']
    return '__unknown' if label['state'] == 'unknown' else '__no_owner'


def classification(samples):
    """Samples are (truth, prediction, visibility, assigned, heuristic confidence)."""
    pairs = Counter((truth, predicted) for truth, predicted, *_ in samples)
    classes = sorted({value for pair in pairs for value in pair})
    f1 = {}
    for label in classes:
        true_positive = pairs[label, label]
        true_count = sum(count for (truth, _), count in pairs.items() if truth == label)
        predicted_count = sum(count for (_, prediction), count in pairs.items() if prediction == label)
        f1[label] = 2 * true_positive / (true_count + predicted_count)
    controlled = [sample for sample in samples if not sample[0].startswith('__')]
    assigned = [sample for sample in controlled if sample[3]]
    return {'labelled_frames': len(samples),
            'accuracy': ratio(sum(t == p for t, p, *_ in samples), len(samples)),
            'macro_f1': ratio(sum(f1.values()), len(f1)), 'per_class_f1': f1,
            'prediction_coverage': ratio(sum(sample[3] for sample in samples), len(samples)),
            'controlled_frames': len(controlled),
            'controlled_accuracy': ratio(sum(t == p for t, p, *_ in controlled), len(controlled)),
            'controlled_coverage': ratio(len(assigned), len(controlled)),
            'accuracy_when_controlled_and_assigned': ratio(sum(t == p for t, p, *_ in assigned), len(assigned)),
            'unmapped_predictions': sum(p.startswith('__unmapped') for _, p, *_ in samples)}


def tutorial_pass_candidates(rows, method):
    """Reproduce the tutorial counter, including its unlimited unknown-gap carry.

    These are candidates, not validated basketball events. Do not improve just one
    comparison here: the goal is to expose existing heuristic errors to scoring.
    """
    events, previous = [], None
    for index, row in enumerate(rows):
        if index and rows[index - 1]['methods'][method]['owner'] != -1:
            previous = rows[index - 1]
        owner = row['methods'][method]['owner']
        if previous is None or owner == -1:
            continue
        sender = previous['methods'][method]['owner']
        if owner == sender:
            continue
        old_team = next((p['team_id'] for p in previous['players'] if p['track_id'] == sender), -1)
        new_team = next((p['team_id'] for p in row['players'] if p['track_id'] == owner), -1)
        if old_team == new_team and old_team != -1:
            events.append({'frame_index': index, 'timestamp_seconds': row['timestamp_seconds'],
                           'sender_frame': previous['frame_index'], 'sender_track_id': sender,
                           'receiver_track_id': owner, 'team_id': new_team, 'confidence': None,
                           'event_method': 'tutorial_heuristic'})
    return events


def match_passes(predictions, truth, fps, tolerance_seconds=.5):
    """Maximum-cardinality one-to-one matching, requiring both ordered players.

    A greedy nearest match can hide a valid second match. Augmenting paths ensure
    duplicates cannot share one true event and valid matches are not lost.
    """
    edges = []
    for prediction in predictions:
        candidates = [index for index, event in enumerate(truth)
                      if prediction['sender'] == event['sender']
                      and prediction['receiver'] == event['receiver']
                      and abs(prediction['frame_index'] - event['frame_index']) / fps <= tolerance_seconds + 1e-9]
        candidates.sort(key=lambda i: abs(prediction['frame_index'] - truth[i]['frame_index']))
        edges.append(candidates)
    matched = {}

    def assign(prediction_index, visited):
        for truth_index in edges[prediction_index]:
            if truth_index in visited:
                continue
            visited.add(truth_index)
            if truth_index not in matched or assign(matched[truth_index], visited):
                matched[truth_index] = prediction_index
                return True
        return False

    for index in range(len(predictions)):
        assign(index, set())
    tp = len(matched)
    fp, fn = len(predictions) - tp, len(truth) - tp
    return {'true_positive': tp, 'false_positive': fp, 'false_negative': fn,
            'precision': ratio(tp, tp + fp), 'recall': ratio(tp, tp + fn),
            'f1': ratio(2 * tp, 2 * tp + fp + fn),
            'matches': [{'prediction_index': p, 'truth_index': t} for t, p in sorted(matched.items())]}


def evaluate(manifest_path, split='development', allow_draft=False):
    require(not (allow_draft and split == 'test'), 'Draft evaluation is allowed only on development clips.')
    manifest_path = Path(manifest_path).resolve()
    manifest = load_manifest(manifest_path)
    clips = [clip for clip in manifest['clips'] if clip['split'] == split]
    result = {'schema_version': 1, 'manifest': str(manifest_path), 'manifest_sha256': digest(manifest_path),
              'dataset_purpose': manifest.get('purpose', ''),
              'split': split, 'clip_count': len(clips),
              'status': 'draft_development_only' if allow_draft else 'reviewed',
              'notes': [
                  'Possession scores are heuristic, not calibrated probabilities.',
                  'Airborne and no_owner labels share the no-owner class; unknown is separate.',
                  'Unmapped predicted tracks count as errors, never as abstentions.',
                  'Macro F1 uses the union of true and predicted classes, computed per clip then averaged.',
                  'Passes use tutorial heuristics, ordered player pairs, and one-to-one matching within 0.5 seconds.',
                  'An unsupported direct switch has no labelled ownership boundary within 0.5 seconds; cuts are excluded.',
              ], 'clips': [], 'methods': {}}
    loaded, pending = [], []
    for clip in clips:
        rows = load_trace(manifest_path.parent / clip['trace'], clip)
        annotation = read_json(manifest_path.parent / clip['annotation'])
        mapping, labels = validate_annotation(annotation, clip, rows)
        if annotation['status'] != 'reviewed':
            pending.append(clip['id'])
        loaded.append((clip, rows, annotation, mapping, labels))
    if not clips or (pending and not allow_draft):
        result.update(status='awaiting_annotations' if clips else 'no_clips_in_split', pending_clips=pending)
        return result
    aggregate = {method: {'samples': [], 'clip_f1': [], 'switches': 0, 'minutes': 0,
                          'tp': 0, 'fp': 0, 'fn': 0, 'event_clips': 0} for method in METHODS}
    for clip, rows, annotation, mapping, labels in loaded:
        per_clip = {'id': clip['id'], 'game_id': clip['game_id'], 'annotation_status': annotation['status'],
                    'annotator': annotation['annotator'],
                    'annotation_sha256': digest(manifest_path.parent / clip['annotation']),
                    'trace_sha256': clip['trace_sha256'], 'video_sha256': clip['video_sha256'],
                    'frame_count': clip['frame_count'], 'fps': clip['fps'],
                    'label_coverage': len(labels) / clip['frame_count'], 'methods': {}}
        boundaries = [i for i in labels if i - 1 in labels and
                      truth_label(labels[i]) != truth_label(labels[i - 1])]
        for method in METHODS:
            samples = []
            for i, label in sorted(labels.items()):
                predicted, assigned = prediction_label(rows[i], method, mapping)
                samples.append((truth_label(label), predicted, label['visibility'], assigned,
                                rows[i]['methods'][method].get('confidence')))
            score = classification(samples)
            score['by_ball_visibility'] = {visibility: classification([s for s in samples if s[2] == visibility])
                                           for visibility in ('visible', 'occluded', 'uncertain')}
            # Report confidence/coverage tradeoffs only where the method supplies scores.
            score['confidence_coverage'] = []
            if method == 'enhanced':
                for threshold in (0, .25, .5, .75):
                    controlled = [s for s in samples if not s[0].startswith('__')]
                    accepted = [s for s in controlled if s[3] and s[4] is not None and s[4] >= threshold]
                    score['confidence_coverage'].append({'threshold': threshold,
                        'controlled_coverage': ratio(len(accepted), len(controlled)),
                        'accuracy_when_assigned': ratio(sum(t == p for t, p, *_ in accepted), len(accepted))})
            switches = 0
            for i in labels:
                if i - 1 not in labels or rows[i]['scene_start']:
                    continue
                before, assigned_before = prediction_label(rows[i - 1], method, mapping)
                after, assigned_after = prediction_label(rows[i], method, mapping)
                # Unknown/no-owner truth cannot establish that a switch was false.
                known = labels[i]['state'] == labels[i - 1]['state'] == 'controlled'
                if (known and assigned_before and assigned_after and before != after
                        and not any(abs(i - boundary) / clip['fps'] <= .5 for boundary in boundaries)):
                    switches += 1
            minutes = len(labels) / clip['fps'] / 60
            score.update(unsupported_direct_switches=switches,
                         unsupported_direct_switches_per_minute=ratio(switches, minutes))
            events = tutorial_pass_candidates(rows, method)
            for event in events:
                event['sender'] = mapping.get((event['sender_frame'], event['sender_track_id']),
                                              f"__unmapped_track_{event['sender_track_id']}")
                event['receiver'] = mapping.get((event['frame_index'], event['receiver_track_id']),
                                                f"__unmapped_track_{event['receiver_track_id']}")
            score['pass_candidates'] = events
            score['passes'] = match_passes(events, annotation['passes'], clip['fps']) if annotation['events_reviewed'] else None
            per_clip['methods'][method] = score
            totals = aggregate[method]
            totals['samples'].extend(samples)
            if score['macro_f1'] is not None:
                totals['clip_f1'].append(score['macro_f1'])
            totals['switches'] += switches
            totals['minutes'] += minutes
            if score['passes'] is not None:
                totals['event_clips'] += 1
                for short, key in [('tp', 'true_positive'), ('fp', 'false_positive'), ('fn', 'false_negative')]:
                    totals[short] += score['passes'][key]
        result['clips'].append(per_clip)
    for method, totals in aggregate.items():
        # Player IDs are local to a clip. Do not merge P1 from different games in macro F1.
        score = classification(totals['samples'])
        score.pop('per_class_f1')
        score['macro_f1'] = ratio(sum(totals['clip_f1']), len(totals['clip_f1']))
        score['macro_f1_aggregation'] = 'unweighted mean of per-clip macro F1'
        score.update(unsupported_direct_switches=totals['switches'],
                     unsupported_direct_switches_per_minute=ratio(totals['switches'], totals['minutes']),
                     event_reviewed_clip_count=totals['event_clips'])
        tp, fp, fn = totals['tp'], totals['fp'], totals['fn']
        score['passes'] = {'true_positive': tp, 'false_positive': fp, 'false_negative': fn,
                           'precision': ratio(tp, tp + fp), 'recall': ratio(tp, tp + fn),
                           'f1': ratio(2 * tp, 2 * tp + fp + fn)} if totals['event_clips'] else None
        result['methods'][method] = score
    return result


def render_results(result):
    """A readable research table alongside the detailed JSON, without placeholder accuracy."""
    lines = ['# Basketball benchmark results', '', f"Status: **{result['status']}**", '',
             f"Split: {result['split']}; clips: {result['clip_count']}.", '']
    if result.get('dataset_purpose'):
        lines.extend([result['dataset_purpose'].replace('\n', ' '), ''])
    if not result['methods']:
        lines.extend(['No accuracy or event metrics were calculated.', '',
                      'Review and label the selected clips before scoring. Independent games are required for final testing.', ''])
        if result.get('pending_clips'):
            lines.append('Pending review: ' + ', '.join(result['pending_clips']) + '.')
        return '\n'.join(lines) + '\n'
    if result['status'] == 'draft_development_only':
        lines.extend(['**Draft development labels only. These are not final research results.**', ''])
    lines.extend(['Annotation provenance:', ''])
    lines.extend(f"- {clip['id']}: {clip['annotator'].replace(chr(10), ' ')} ({clip['annotation_status']})."
                 for clip in result['clips'])
    lines.append('')
    lines.extend(['| Method | Accuracy | Macro F1 | Owner coverage | Controlled accuracy | Controlled coverage | Pass precision | Pass recall | Pass F1 |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])

    def number(value):
        return f'{value:.3f}' if value is not None else 'N/A'

    for method, score in result['methods'].items():
        events = score['passes'] or {}
        values = [score[key] for key in ('accuracy', 'macro_f1', 'prediction_coverage',
                                        'controlled_accuracy', 'controlled_coverage')]
        values.extend(events.get(key) for key in ('precision', 'recall', 'f1'))
        lines.append('| ' + method + ' | ' + ' | '.join(number(value) for value in values) + ' |')
    lines.extend(['', 'N/A means no eligible labels, reviewed event clips, or metric denominator.', '',
                  'The JSON report includes per-clip metrics, visibility subsets, confidence/coverage points, identity mappings in event records, and input/annotation fingerprints.', ''])
    lines.extend('- ' + note for note in result['notes'])
    return '\n'.join(lines) + '\n'
