"""Bounded, CPU-only tracking policies. Scores are heuristic, not probabilities."""
from dataclasses import dataclass, asdict
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class TrackingConfig:
    image_size: int = 1280
    batch_size: int = 4
    cpu_threads: int = 8
    ball_candidate_confidence: float = .15
    ball_acquire_confidence: float = .5
    ball_prediction_seconds: float = .2
    player_prediction_seconds: float = .2
    identity_recovery_seconds: float = 3.
    appearance_interval_seconds: float = .5
    identity_similarity: float = .94
    identity_margin: float = .04
    ram_reserve_gib: float = 2.
    vram_reserve_mib: int = 512
    half: bool = True

    def __post_init__(self):
        for name, value in asdict(self).items():
            if isinstance(value, bool):
                continue
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('image_size', 'batch_size', 'cpu_threads', 'vram_reserve_mib'):
            if not isinstance(getattr(self, name), int):
                raise ValueError(f'{name} must be an integer')
        if self.image_size % 32:
            raise ValueError('image_size must be a multiple of 32')
        for name in ('ball_candidate_confidence', 'ball_acquire_confidence',
                     'identity_similarity', 'identity_margin'):
            if getattr(self, name) > 1:
                raise ValueError(f'{name} must be <= 1')
        if self.ball_candidate_confidence > self.ball_acquire_confidence:
            raise ValueError('Candidate threshold must not exceed acquisition threshold')


def center(box):
    return (np.asarray(box[:2], dtype=float) + box[2:]) / 2


def clipped_box(box, shape):
    h, w = shape[:2]
    b = np.asarray(box, dtype=float).copy()
    if b.shape != (4,) or not np.isfinite(b).all():
        return None
    b[[0, 2]] = np.clip(b[[0, 2]], 0, w)
    b[[1, 3]] = np.clip(b[[1, 3]], 0, h)
    return b.tolist() if b[2] > b[0] and b[3] > b[1] else None


def iou(a, b):
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0.


def appearance_hist(frame, box):
    x1, y1, x2, y2 = map(int, box)
    crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256]).flatten()
    return hist / max(np.linalg.norm(hist), 1e-8)


class BallFilter:
    """Multi-candidate association with bounded prediction and soft head evidence."""
    def __init__(self, config=None):
        self.config = config or TrackingConfig()
        self.reset()

    def reset(self):
        self.kf = None
        self.time = self.observed_time = None
        self.box = self.hist = None
        self.confidence = 0.
        self.head_history = {}
        self.last_reasons = []
        self.conflict = None

    def roi(self, shape):
        if self.kf is None:
            return None
        c = self.kf.statePost[:2, 0]
        radius = max(64., 4 * max(self.box[2]-self.box[0], self.box[3]-self.box[1]))
        return clipped_box([c[0]-radius, c[1]-radius, c[0]+radius, c[1]+radius], shape)

    def update(self, candidates, players, timestamp, shape, frame=None, scene_start=False, excluded_regions=()):
        if scene_start:
            self.reset()
        if self.time is not None and timestamp <= self.time:
            raise ValueError('Ball timestamps must increase')
        dt = timestamp - self.time if self.time is not None else 0.
        self.time = timestamp
        if self.kf is not None and timestamp-self.observed_time > self.config.ball_prediction_seconds + 1e-9:
            self.kf = None
            self.hist = None
        expected = None
        uncertainty = 0.
        if self.kf is not None:
            self.kf.transitionMatrix = np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]], np.float32)
            # Acceleration noise scales with image dimensions and elapsed seconds.
            g = np.array([[dt*dt/2,0],[0,dt*dt/2],[dt,0],[0,dt]], np.float32)
            self.kf.processNoiseCov = g @ g.T * (shape[1]*2.)**2 + np.eye(4, dtype=np.float32)*.01
            expected = self.kf.predict()[:2, 0].copy()
            uncertainty = math.sqrt(float(max(self.kf.errorCovPre[0,0], self.kf.errorCovPre[1,1])))
        ranked = []
        conflicts = []
        self.last_reasons = []
        heads_seen = set()
        for candidate in candidates:
            box = clipped_box(candidate['bbox'], shape)
            conf = float(candidate['confidence'])
            if box is None or not math.isfinite(conf) or not self.config.ball_candidate_confidence <= conf <= 1:
                continue
            w, h = box[2]-box[0], box[3]-box[1]
            if max(w,h) > min(shape[:2])*.15 or min(w,h) < 2 or max(w/h,h/w) > 3.5:
                continue
            # A cropped edge fragment has insufficient shape evidence to acquire a ball.
            if box[0] <= 1 or box[1] <= 1 or box[2] >= shape[1]-1 or box[3] >= shape[0]-1:
                continue
            if any(max(0,min(box[2],r[2])-max(box[0],r[0])) *
                   max(0,min(box[3],r[3])-max(box[1],r[1]))/(w*h) > .8 for r in excluded_regions):
                continue
            c = center(box)
            head_penalty = 0.
            local_scale = []
            for player in players:
                p = player['bbox']
                ph = p[3]-p[1]
                if np.linalg.norm(c-center(p)) < ph:
                    local_scale.append(ph)
                if p[0] <= c[0] <= p[2] and p[1] <= c[1] <= p[1]+.22*ph:
                    identity = player['track_id']
                    relative = (c - np.array([(p[0]+p[2])/2, p[1]]))/ph
                    old = self.head_history.get(identity)
                    duration = (old[2] + timestamp-old[0] if old is not None
                                and timestamp-old[0] < .12 and np.linalg.norm(relative-old[1]) < .06 else 0.)
                    # Only the best persistent candidate updates the head history this frame.
                    if identity not in heads_seen:
                        self.head_history[identity] = (timestamp, relative, duration)
                        heads_seen.add(identity)
                    head_penalty = max(head_penalty, .20 + .30 * min(1., duration/.2))
            scale_score = 1.
            if local_scale:
                ratio = max(w,h)/np.median(local_scale)
                if ratio > .35:
                    continue
                scale_score = max(0., 1.-abs(ratio-.08)/.25)
            distance = np.linalg.norm(c-expected) if expected is not None else 0.
            gate = max(shape[1]*.04, 4*uncertainty, shape[1]*2.5*dt)
            if expected is not None and distance > gate:
                self.last_reasons.append('motion_conflict')
                if conf >= .7 and head_penalty == 0:
                    conflicts.append((conf,c,candidate))
                continue
            motion_score = max(0., 1.-distance/gate) if expected is not None else .5
            hist = appearance_hist(frame, box) if frame is not None else None
            appearance_score = float(np.dot(hist, self.hist)) if hist is not None and self.hist is not None else .5
            shape_score = min(w,h)/max(w,h)
            score = .5*conf + .25*motion_score + .1*shape_score + .1*appearance_score + .05*scale_score - head_penalty
            ranked.append((score, candidate, box, hist, head_penalty))
        self.head_history = {k:v for k,v in self.head_history.items() if timestamp-v[0] < .3}
        ranked.sort(key=lambda x:x[0], reverse=True)
        # Two consistent strong conflicting observations can replace a stale motion
        # hypothesis. A single conflicting observation already suppresses its display.
        if conflicts:
            conf,c,candidate=max(conflicts,key=lambda x:x[0])
            old=self.conflict
            hits=(old[2]+1 if old is not None and timestamp-old[0]<.12
                  and np.linalg.norm(c-old[1])<shape[1]*.15 else 1)
            self.conflict=(timestamp,c,hits)
            if hits>=2:
                self.kf=None
                self.hist=None
                self.conflict=None
                # Re-evaluate candidates without carrying the rejected motion state.
                self.time=None
                return self.update([candidate],players,timestamp,shape,frame,False,excluded_regions)
        else:
            self.conflict=None
        accepted = None
        if ranked:
            best = ranked[0]
            threshold = self.config.ball_acquire_confidence if expected is None else .25
            ambiguous = len(ranked)>1 and best[0]-ranked[1][0] < .04 and iou(best[2],ranked[1][2]) < .3
            if best[1]['confidence'] >= threshold and best[0] >= .48 and not ambiguous:
                accepted = best
        if accepted:
            score, candidate, box, hist, penalty = accepted
            c = center(box).astype(np.float32)
            if self.kf is None:
                self.kf = cv2.KalmanFilter(4,2)
                self.kf.measurementMatrix = np.array([[1,0,0,0],[0,1,0,0]],np.float32)
                self.kf.measurementNoiseCov = np.eye(2,dtype=np.float32)*9
                self.kf.errorCovPost = np.diag([25,25,100000,100000]).astype(np.float32)
                self.kf.statePost = np.array([[c[0]],[c[1]],[0],[0]],np.float32)
            else:
                self.kf.correct(c.reshape(2,1))
            self.box, self.hist, self.observed_time = box, hist, timestamp
            self.confidence = float(candidate['confidence'])
            return {'bbox':box,'confidence':self.confidence,'association_score':float(score),
                    'observed':True,'state':'observed','source':candidate.get('source','detector'),
                    'head_penalty':float(penalty),'age_seconds':0.}
        age = timestamp-self.observed_time if self.observed_time is not None else math.inf
        if not conflicts and expected is not None and age <= self.config.ball_prediction_seconds+1e-9 and uncertainty < shape[1]*.05:
            half = (np.asarray(self.box[2:])-self.box[:2])/2
            box = clipped_box([*(expected-half),*(expected+half)],shape)
            if box is not None:
                return {'bbox':box,'confidence':None,'association_score':None,'observed':False,
                        'state':'predicted','source':'kalman','age_seconds':float(age),
                        'uncertainty_pixels':uncertainty}
        return None


class IdentityManager:
    """Conservative same-shot identities; no appearance-only matching across cuts."""
    def __init__(self, config=None):
        self.config = config or TrackingConfig()
        self.records = {}
        self.raw_map = {}
        self.next_id = 1

    def reset(self):
        self.records.clear()
        self.raw_map.clear()

    def update(self, observations, timestamp, shape, scene_start=False):
        if scene_start:
            self.reset()
        expired = {k for k,v in self.records.items() if timestamp-v['time'] > self.config.identity_recovery_seconds}
        for k in expired:
            del self.records[k]
        self.raw_map = {k:v for k,v in self.raw_map.items() if v in self.records}
        active_raw = {o['raw_track_id'] for o in observations}
        used = {self.raw_map[k] for k in active_raw if k in self.raw_map}
        output = []
        for obs in observations:
            raw = obs['raw_track_id']
            feature = obs.get('feature')
            identity = self.raw_map.get(raw)
            recovered = False
            if identity is None and feature is not None:
                candidates = []
                for key, record in self.records.items():
                    if key in used or record['feature'] is None:
                        continue
                    if obs.get('team_id',-1) != -1 and record['team'] != -1 and obs['team_id'] != record['team']:
                        continue
                    age = timestamp-record['time']
                    scale = max(obs['bbox'][3]-obs['bbox'][1],record['bbox'][3]-record['bbox'][1])
                    expected = center(record['bbox']) + record['velocity']*min(age,.5)
                    if np.linalg.norm(center(obs['bbox'])-expected) > scale*min(3.,.75+age*2):
                        continue
                    similarity = float(np.dot(feature,record['feature']))
                    hist_a, hist_b = obs.get('hist'),record.get('hist')
                    if hist_a is not None and hist_b is not None and float(np.dot(hist_a,hist_b)) < .8:
                        continue
                    candidates.append((similarity,key))
                candidates.sort(reverse=True)
                if (candidates and candidates[0][0] >= self.config.identity_similarity
                        and (len(candidates)==1 or candidates[0][0]-candidates[1][0] >= self.config.identity_margin)):
                    identity = candidates[0][1]
                    recovered = True
            if identity is None:
                identity = self.next_id
                self.next_id += 1
            # A recovered identity cannot remain attached to the retired raw track.
            self.raw_map = {k:v for k,v in self.raw_map.items() if v != identity or k == raw}
            self.raw_map[raw] = identity
            used.add(identity)
            old = self.records.get(identity)
            hits = old['hits']+1 if old else 1
            velocity = np.zeros(2)
            if old and timestamp > old['time']:
                velocity = .7*old['velocity'] + .3*(center(obs['bbox'])-center(old['bbox']))/(timestamp-old['time'])
            votes = old['votes'].copy() if old else np.zeros(2)
            # Cached classifications must not be counted as fresh independent evidence.
            if obs.get('fresh_appearance') and obs.get('team_id',-1) in (1,2):
                votes *= .95
                votes[obs['team_id']-1] += float(obs.get('team_score',0))
            team = int(np.argmax(votes))+1 if max(votes) >= 1.2 and abs(votes[0]-votes[1]) >= .6 else -1
            self.records[identity] = {'bbox':obs['bbox'],'time':timestamp,'velocity':velocity,'hits':hits,
                'feature':feature if feature is not None else (old['feature'] if old else None),
                'hist':obs.get('hist') if obs.get('hist') is not None else (old.get('hist') if old else None),
                'votes':votes,'team':team,'raw':raw}
            output.append({'track_id':identity,'raw_track_id':raw,'bbox':obs['bbox'],
                           'confidence':obs['confidence'],'team_id':team,'observed':True,
                           'identity_status':'recovered' if recovered else ('established' if hits>=3 else 'provisional')})
        observed_boxes = [p['bbox'] for p in output]
        for identity, record in self.records.items():
            age = timestamp-record['time']
            if identity in used or not 0 < age <= self.config.player_prediction_seconds:
                continue
            delta = record['velocity']*age
            box = clipped_box(np.asarray(record['bbox'])+np.tile(delta,2),shape)
            if box is None or any(iou(box,b)>.7 for b in observed_boxes):
                continue
            output.append({'track_id':identity,'raw_track_id':record['raw'],'bbox':box,'confidence':None,
                           'team_id':record['team'],'observed':False,'identity_status':'occluded',
                           'age_seconds':age})
        return output
