"""Timestamp-based possession; detector observations, not predictions, confirm owners.

The tutorial and TemporalPossessionDetector remain unchanged. Scores are heuristic.
"""
from collections import Counter
import csv
import math

from .temporal_possession import PossessionConfig, TemporalPossessionDetector, prediction, valid_box


def overlap(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x2-x1)*max(0, y2-y1)
    union = ((first[2]-first[0])*(first[3]-first[1])
             + (second[2]-second[0])*(second[3]-second[1])-intersection)
    return intersection/union if union else 0.


def eligible_players(row, known_team_only=False):
    if not row['scene_usable_for_possession']:
        return {}
    players = {}
    for player in row['players']:
        if not player.get('observed', True) or not valid_box(player.get('bbox')):
            continue
        if known_team_only:
            # Exact previous robust eligibility, for a fair replay of that method.
            if player['team_id'] not in (1, 2):
                continue
        elif (player.get('role') == 'referee' or any(
                ref.get('confidence', 0) >= .5 and valid_box(ref.get('bbox'))
                and overlap(player['bbox'], ref['bbox']) > .7 for ref in row.get('referees', []))):
            continue
        players[int(player['track_id'])] = player
    return players


class RevisedPossessionDetector:
    def __init__(self, config=None, ambiguity_seconds=.13):
        self.config = config or PossessionConfig()
        if not math.isfinite(ambiguity_seconds) or ambiguity_seconds < 0:
            raise ValueError('Invalid ambiguity duration')
        self.ambiguity_seconds = ambiguity_seconds
        self.base = TemporalPossessionDetector(self.config)
        self.previous_time = None
        self.reset()

    def reset(self):
        self.owner = self.pending = -1
        self.pending_start = self.pending_last = self.last_confirmed = None
        self.pending_count = 0
        self.owner_score = 0.
        self.ambiguous_start = None

    def result(self, players, state='unknown', reason='insufficient_evidence', score=None):
        owner = self.owner if state in ('controlled', 'coasting') else -1
        result = prediction(owner, state, score, reason)
        result['team_id'] = players.get(owner, {}).get('team_id', -1) if owner != -1 else -1
        return result

    def step(self, row, sample_seconds):
        timestamp = row['timestamp_seconds']
        if (not math.isfinite(timestamp) or not math.isfinite(sample_seconds) or sample_seconds <= 0
                or self.previous_time is not None and timestamp <= self.previous_time):
            raise ValueError('Need finite increasing timestamps and positive sample duration')
        self.previous_time = timestamp
        players = eligible_players(row)
        if row.get('scene_start'):
            self.reset()
            return self.result(players, reason='scene_cut')
        if not row['scene_usable_for_possession']:
            self.reset()
            return self.result(players, reason=row.get('possession_exclusion_reason') or 'scene_not_usable')
        if self.owner != -1 and self.owner not in players:
            self.reset()
        ball = row.get('ball_filtered') or {}
        confidence = ball.get('confidence')
        reliable = (ball.get('observed') is True and valid_box(ball.get('bbox'))
                    and isinstance(confidence, (float, int)) and math.isfinite(confidence)
                    and self.config.min_ball_confidence <= confidence <= 1)
        age = timestamp-self.last_confirmed if self.last_confirmed is not None else math.inf
        if not reliable:
            if self.pending_last is not None and timestamp-self.pending_last >= self.config.max_carry_seconds-1e-9:
                self.pending, self.pending_count = -1, 0
                self.pending_start = self.pending_last = None
            ambiguity_alive = (self.ambiguous_start is None or
                               timestamp-self.ambiguous_start < self.ambiguity_seconds-1e-9)
            if self.owner in players and age < self.config.max_carry_seconds-1e-9 and ambiguity_alive:
                return self.result(players, 'coasting', 'brief_missing_or_weak_ball',
                                   self.owner_score*(1-age/self.config.max_carry_seconds))
            self.owner = -1
            return self.result(players, reason='missing_or_weak_ball')

        ranked = []
        for identity, player in players.items():
            candidate, _ = self.base.candidate({identity: player}, ball)
            if candidate:
                ranked.append((candidate[1], identity))
        ranked.sort(reverse=True)
        if not ranked:
            _, reason = self.base.candidate(players, ball)
            self.reset()
            state = 'unassigned' if reason == 'ball_away_from_players' and players else 'unknown'
            return self.result(players, state, reason)
        score, candidate = ranked[0]
        ambiguous = len(ranked) > 1 and score-ranked[1][0] < self.config.min_candidate_margin
        if ambiguous:
            scores = dict((identity, value) for value, identity in ranked)
            plausible = self.owner in scores and score-scores[self.owner] < self.config.min_candidate_margin
            if plausible and self.ambiguous_start is None:
                self.ambiguous_start = timestamp
            if (plausible and timestamp-self.ambiguous_start < self.ambiguity_seconds-1e-9
                    and age < self.config.max_carry_seconds-1e-9):
                decay = min(1-age/self.config.max_carry_seconds,
                            1-(timestamp-self.ambiguous_start)/self.ambiguity_seconds)
                return self.result(players, 'coasting', 'brief_ambiguous_overlap', self.owner_score*decay)
            self.reset()
            return self.result(players, reason='ambiguous_players')

        self.ambiguous_start = None
        if candidate != self.owner:
            # A clear competing candidate stops carry immediately.
            self.owner = -1
            if (self.pending != candidate or self.pending_last is None or
                    timestamp-self.pending_last > max(self.config.max_carry_seconds, sample_seconds)+1e-9):
                self.pending_count, self.pending_start = 0, timestamp
            self.pending, self.pending_last = candidate, timestamp
            self.pending_count += 1
            if (timestamp-self.pending_start+sample_seconds < self.config.confirmation_seconds-1e-9
                    or self.pending_count < self.config.min_confirmation_observations):
                return self.result(players, reason='confirming_candidate')
            self.owner = candidate
        self.pending, self.pending_count = -1, 0
        self.pending_start = self.pending_last = None
        self.last_confirmed, self.owner_score = timestamp, score
        return self.result(players, 'controlled', 'observed_ball', score)


class PossessionComparison:
    """Both methods consume the exact same row; previous behaviour remains selectable."""
    def __init__(self, fps, config=None):
        self.fps = fps
        self.row = None
        self.revised = RevisedPossessionDetector(config)
        self.current = TemporalPossessionDetector(config).iter_detect(self.evidence(), fps)

    def evidence(self):
        while True:
            row = self.row
            ball = row.get('ball_filtered')
            yield (eligible_players(row, known_team_only=True),
                   {1: ball} if ball and row['scene_usable_for_possession'] else {}, row['scene_start'])

    def step(self, row):
        self.row = row
        current = next(self.current)
        current['team_id'] = next((p['team_id'] for p in row['players'] if p['track_id'] == current['owner']), -1)
        return {'current': current, 'revised': self.revised.step(row, 1/self.fps)}


class PossessionReport:
    """Bounded incremental interval export. Each sample covers time until the next."""
    fields = ('start_seconds', 'end_seconds', 'duration_seconds', 'owner', 'team_id', 'state', 'reason')

    def __init__(self, path):
        self.file = open(path, 'w', newline='', encoding='utf-8')
        self.writer = csv.DictWriter(self.file, fieldnames=self.fields)
        self.writer.writeheader()
        self.pending = None
        self.interval = None
        self.seconds = Counter()
        self.teams = {1: Counter(), 2: Counter()}
        self.unknown_team_seconds = Counter()

    def update(self, timestamp, result):
        if self.pending is not None:
            self._add(timestamp)
        self.pending = (timestamp, dict(result))

    def _add(self, end):
        start, result = self.pending
        duration = end-start
        if duration <= 0:
            raise ValueError('Possession report timestamps must increase')
        state = {'controlled': 'confirmed', 'coasting': 'uncertain'}.get(result['state'], result['state'])
        self.seconds[state] += duration
        if result['owner'] != -1:
            if result['team_id'] in (1, 2):
                self.teams[result['team_id']][state] += duration
            else:
                self.unknown_team_seconds[state] += duration
        values = {k: result[k] for k in ('owner', 'team_id', 'state', 'reason')}
        if self.interval is not None and all(self.interval[k] == v for k, v in values.items()):
            self.interval['end_seconds'] = end
            self.interval['duration_seconds'] = end-self.interval['start_seconds']
        else:
            if self.interval is not None:
                self.writer.writerow(self.interval)
            self.interval = dict(start_seconds=start, end_seconds=end, duration_seconds=duration, **values)

    def close(self, end):
        try:
            if self.pending is not None:
                self._add(end)
                self.writer.writerow(self.interval)
                self.pending = self.interval = None
            total = sum(self.seconds.values())
            known = sum(v['confirmed'] for v in self.teams.values())
            return {'duration_seconds': total, 'state_seconds': dict(self.seconds),
                    'unknown_team_owner_seconds': dict(self.unknown_team_seconds),
                    'unknown_possession_fraction': self.seconds['unknown']/total if total else None,
                    'known_team_confirmed_seconds': known,
                    'known_team_confirmed_coverage': known/total if total else None,
                    'team_percentage_denominator': 'Confirmed seconds with known team only; uncertain/unknown/unassigned excluded.',
                    'teams': {str(k): {'seconds': dict(v), 'confirmed_share_percent':
                                      100*v['confirmed']/known if known else None} for k, v in self.teams.items()},
                    'limits': 'Video-time control estimates, including replays; not official game possession statistics.'}
        finally:
            self.file.close()

    def abort(self):
        self.file.close()
