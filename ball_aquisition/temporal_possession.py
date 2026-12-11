"""CPU-only possession inference. Scores are heuristics, not calibrated probabilities."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PossessionConfig:
    confirmation_seconds: float = 0.2
    max_carry_seconds: float = 0.3
    min_ball_confidence: float = 0.5
    max_distance_ratio: float = 0.25
    min_candidate_margin: float = 0.08
    min_candidate_score: float = 0.25
    min_confirmation_observations: int = 2

    def __post_init__(self):
        for name, value in vars(self).items():
            if not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f'{name} must be a finite number')
        if self.confirmation_seconds < 0 or self.max_carry_seconds < 0 or self.max_distance_ratio <= 0:
            raise ValueError('Durations must be non-negative and distance ratio must be positive')
        if any(not 0 <= value <= 1 for value in
               (self.min_ball_confidence, self.min_candidate_margin, self.min_candidate_score)):
            raise ValueError('Confidence, score and margin must be between 0 and 1')
        if not isinstance(self.min_confirmation_observations, int) or self.min_confirmation_observations < 2:
            raise ValueError('At least two real observations must confirm a new owner')


def valid_box(box):
    return (box is not None and len(box) == 4 and all(math.isfinite(x) for x in box)
            and box[2] > box[0] and box[3] > box[1])


def prediction(owner=-1, state='unknown', confidence=None, reason='insufficient_evidence'):
    return {'owner': int(owner), 'state': state, 'confidence': confidence, 'reason': reason}


class TemporalPossessionDetector:
    def __init__(self, config=None):
        self.config = config or PossessionConfig()

    def candidate(self, players, ball):
        """Rank nearby players using scale-normalised distance and containment."""
        bx1, by1, bx2, by2 = ball['bbox']
        cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
        ball_area = (bx2 - bx1) * (by2 - by1)
        ranked = []
        for player_id, info in players.items():
            box = info.get('bbox')
            if not valid_box(box):
                continue
            x1, y1, x2, y2 = box
            height = y2 - y1
            distance = math.hypot(max(x1 - cx, 0, cx - x2), max(y1 - cy, 0, cy - y2)) / height
            if distance > self.config.max_distance_ratio:
                continue
            containment = (max(0, min(x2, bx2) - max(x1, bx1))
                           * max(0, min(y2, by2) - max(y1, by1))) / ball_area
            proximity = max(0, 1 - distance / self.config.max_distance_ratio)
            centre_distance = math.hypot(cx - (x1 + x2) / 2, cy - (y1 + y2) / 2) / height
            centre_score = max(0, 1 - centre_distance / 0.75)
            score = (0.45 * proximity + 0.30 * containment + 0.25 * centre_score) * ball['confidence']
            ranked.append((score, int(player_id)))
        ranked.sort(reverse=True)
        if not ranked:
            return None, 'ball_away_from_players'
        if ranked[0][0] < self.config.min_candidate_score:
            return None, 'weak_player_association'
        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < self.config.min_candidate_margin:
            return None, 'ambiguous_players'
        score, player_id = ranked[0]
        return (player_id, float(score)), 'candidate'

    def detect(self, player_tracks, ball_tracks, fps, scene_cuts=()):
        if not math.isfinite(fps) or fps <= 0 or len(player_tracks) != len(ball_tracks):
            raise ValueError('Need a positive FPS and aligned player/ball frames')
        cuts = set(scene_cuts)
        evidence = ((players, ball_frame, index in cuts) for index, (players, ball_frame)
                    in enumerate(zip(player_tracks, ball_tracks)))
        return list(self.iter_detect(evidence, fps))

    def iter_detect(self, evidence, fps):
        """Yield the same decisions incrementally, retaining state without frame history.

        Evidence items are (player_tracks, ball_tracks, starts_new_scene). The short
        clip API above remains unchanged and shares this exact implementation.
        """
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('Need a positive FPS')
        config = self.config
        owner, pending, count = -1, -1, 0
        pending_start, pending_last = None, None
        last_observed_time, owner_score = None, 0.0
        for frame_index, (players, ball_frame, scene_start) in enumerate(evidence):
            timestamp = frame_index / fps
            if scene_start:
                owner, pending, count = -1, -1, 0
                pending_start, pending_last = None, None
                last_observed_time, owner_score = None, 0.0
            ball = ball_frame.get(1, {})
            confidence = ball.get('confidence')
            reliable = (ball.get('observed') is True and valid_box(ball.get('bbox'))
                        and isinstance(confidence, (int, float)) and math.isfinite(confidence)
                        and config.min_ball_confidence <= confidence <= 1)
            if not reliable:
                # Short gaps may separate confirming observations, but cannot themselves confirm.
                if pending_last is not None and timestamp - pending_last >= config.max_carry_seconds - 1e-9:
                    pending, count, pending_start, pending_last = -1, 0, None, None
                age = timestamp - last_observed_time if last_observed_time is not None else math.inf
                if (owner in players and valid_box(players[owner].get('bbox'))
                        and config.max_carry_seconds > 0 and age < config.max_carry_seconds - 1e-9):
                    score = owner_score * (1 - age / config.max_carry_seconds)
                    yield prediction(owner, 'coasting', float(score), 'brief_missing_or_weak_ball')
                else:
                    owner = -1
                    yield prediction(reason='missing_or_weak_ball')
                continue

            candidate, reason = self.candidate(players, ball)
            if candidate is None:
                owner, pending, count = -1, -1, 0
                pending_start, pending_last = None, None
                # Image proximity does not establish airborne versus loose-ball status.
                state = ('unassigned' if reason == 'ball_away_from_players'
                         and any(valid_box(p.get('bbox')) for p in players.values()) else 'unknown')
                yield prediction(state=state, reason=reason)
                continue
            candidate_id, score = candidate
            if candidate_id == owner:
                pending, count = -1, 0
                pending_start, pending_last = None, None
            else:
                # A conflicting observation stops carry immediately, rather than hiding a switch.
                owner = -1
                if (pending != candidate_id or pending_last is None
                        or timestamp - pending_last > max(config.max_carry_seconds, 1 / fps) + 1e-9):
                    count, pending_start = 0, timestamp
                count += 1
                pending = candidate_id
                pending_last = timestamp
                if (timestamp - pending_start + 1 / fps < config.confirmation_seconds - 1e-9
                        or count < config.min_confirmation_observations):
                    yield prediction(reason='confirming_candidate')
                    continue
                owner, pending, count = candidate_id, -1, 0
                pending_start, pending_last = None, None
            last_observed_time, owner_score = timestamp, score
            yield prediction(owner, 'controlled', score, 'observed_ball')


def temporal_ablation(baseline_owners, player_tracks, fps, max_carry_seconds=0.3, scene_cuts=()):
    """Add carry alone to tutorial predictions; do not use confidence or change candidates."""
    cuts = set(scene_cuts)
    previous, last_confirmed = -1, None
    output = []
    for index, (owner, players) in enumerate(zip(baseline_owners, player_tracks)):
        if index in cuts:
            previous, last_confirmed = -1, None
        timestamp = index / fps
        if owner != -1:
            previous, last_confirmed = owner, timestamp
            output.append(prediction(owner, 'controlled', reason='tutorial_confirmed'))
        elif (previous in players and last_confirmed is not None
              and timestamp - last_confirmed < max_carry_seconds - 1e-9):
            output.append(prediction(previous, 'coasting', reason='temporal_only_carry'))
        else:
            previous = -1
            output.append(prediction(reason='tutorial_unknown'))
    return output
