import csv
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from ball_aquisition.revised_possession import (RevisedPossessionDetector, PossessionComparison,
                                               PossessionReport, eligible_players)
from robust_stream import FrameReader
from stream_video import sample_plan
from evaluate_possession_revision import dense_scores


def player(identity=1, box=None, team=-1, observed=True):
    return {'track_id':identity,'bbox':box or [100,100,170,300], 'team_id':team,'observed':observed}


def row(t, players=None, ball=True, cut=False, usable=True):
    return {'timestamp_seconds':t,'players':[player()] if players is None else players,
            'ball_filtered':{'bbox':[125,185,137,197],'confidence':.9,'observed':True} if ball else None,
            'scene_start':cut,'scene_usable_for_possession':usable,'referees':[]}


class RevisedPossessionTests(unittest.TestCase):
    def confirm(self, detector, players=None):
        return [detector.step(row(i/15,players),1/15) for i in range(3)][-1]

    def test_unknown_team_can_own_without_changing_team(self):
        detector=RevisedPossessionDetector()
        result=self.confirm(detector)
        self.assertEqual((result['owner'],result['team_id'],result['state']),(1,-1,'controlled'))

    def test_current_method_retains_known_team_gate(self):
        pair=PossessionComparison(15)
        for i in range(3): result=pair.step(row(i/15))
        self.assertEqual(result['current']['owner'],-1)
        self.assertEqual(result['revised']['owner'],1)

    def test_missing_or_predicted_ball_cannot_establish(self):
        detector=RevisedPossessionDetector()
        for i in range(8):
            item=row(i/15)
            item['ball_filtered']['observed']=False
            self.assertEqual(detector.step(item,1/15)['owner'],-1)

    def test_missing_ball_carry_expires_without_refreshing(self):
        detector=RevisedPossessionDetector()
        self.confirm(detector)
        first=detector.step(row(.2,ball=False),1/15)
        second=detector.step(row(.3,ball=False),1/15)
        self.assertEqual(first['state'],'coasting')
        self.assertLess(second['confidence'],first['confidence'])
        self.assertEqual(detector.step(row(.44,ball=False),1/15)['owner'],-1)

    def test_ambiguous_overlap_short_and_not_confirmed(self):
        detector=RevisedPossessionDetector()
        self.confirm(detector)
        people=[player(),player(2)]
        result=detector.step(row(.2,people),1/15)
        self.assertEqual((result['owner'],result['state'],result['reason']),
                         (1,'coasting','brief_ambiguous_overlap'))
        result=detector.step(row(.34,people),1/15)
        self.assertEqual((result['owner'],result['reason']),(-1,'ambiguous_players'))
        self.assertEqual(detector.step(row(.4,people),1/15)['owner'],-1)

    def test_ambiguity_timeout_not_extended_by_missing_ball(self):
        detector=RevisedPossessionDetector()
        self.confirm(detector)
        detector.step(row(.2,[player(),player(2)]),1/15)
        self.assertEqual(detector.step(row(.34,ball=False),1/15)['owner'],-1)

    def test_ambiguous_candidate_cannot_initialize(self):
        detector=RevisedPossessionDetector()
        for i in range(10):
            self.assertEqual(detector.step(row(i/15,[player(),player(2)]),1/15)['owner'],-1)

    def test_clear_competing_player_does_not_carry(self):
        detector=RevisedPossessionDetector()
        self.confirm(detector)
        people=[player(box=[500,100,570,300]),player(2)]
        result=detector.step(row(.2,people),1/15)
        self.assertEqual((result['owner'],result['reason']),(-1,'confirming_candidate'))

    def test_clear_release_does_not_carry(self):
        detector=RevisedPossessionDetector()
        self.confirm(detector)
        item=row(.2)
        item['ball_filtered']['bbox']=[700,100,712,112]
        result=detector.step(item,1/15)
        self.assertEqual((result['owner'],result['state']),(-1,'unassigned'))

    def test_disappeared_owner_and_predicted_player_not_carried(self):
        detector=RevisedPossessionDetector()
        self.confirm(detector)
        self.assertEqual(detector.step(row(.2,[player(observed=False)],ball=False),1/15)['owner'],-1)

    def test_scene_exclusion_and_cut_reset(self):
        for kwargs,reason in [({'cut':True},'scene_cut'),({'usable':False},'scene_not_usable')]:
            detector=RevisedPossessionDetector()
            self.confirm(detector)
            result=detector.step(row(.2,**kwargs),1/15)
            self.assertEqual((result['owner'],result['reason']),(-1,reason))
            self.assertEqual(detector.step(row(.3,ball=False),1/15)['owner'],-1)

    def test_referee_overlap_is_excluded(self):
        item=row(0)
        item['referees']=[{'bbox':[100,100,170,300],'confidence':.9}]
        self.assertEqual(eligible_players(item),{})

    def test_confirmation_needs_two_observations_even_at_low_rate(self):
        detector=RevisedPossessionDetector()
        self.assertEqual(detector.step(row(0),1)['owner'],-1)
        self.assertEqual(detector.step(row(1),1)['owner'],1)

    def test_confirmation_and_expiry_use_absolute_time(self):
        for fps in (15,60):
            detector=RevisedPossessionDetector()
            for i in range(round(.2*fps)):
                result=detector.step(row(900+i/fps),1/fps)
            self.assertEqual(result['owner'],1)
            self.assertEqual(detector.step(row(900.6,ball=False),1/fps)['owner'],-1)
        with self.assertRaises(ValueError): detector.step(row(900.5),1/60)

    def test_sample_plan_keeps_duration(self):
        plan=sample_plan(60000/1001,54948,15)
        self.assertEqual((plan['stride'],plan['analysis_frames']),(4,13737))
        self.assertAlmostEqual(plan['analysis_frames']/plan['fps'],54948/(60000/1001))

    def test_sampled_reader_preserves_source_offsets_and_final_partial_stride(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'input.mp4'
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),60,(80,60))
            for i in range(14): writer.write(np.full((60,80,3),i*10,np.uint8))
            writer.release()
            reader=FrameReader(path,3,10,2,stride=4)
            try:
                self.assertEqual([reader.get()[0] for _ in range(3)],[3,7,11])
                self.assertIsNone(reader.get())
            finally:reader.close()

    def test_duration_accounting_uses_timestamps_and_clips_final_interval(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'timeline.csv'
            report=PossessionReport(path)
            base={'owner':1,'team_id':1,'state':'controlled','reason':'observed_ball'}
            report.update(10,base)
            report.update(10.1,dict(base,team_id=-1))
            report.update(10.2,dict(base,state='coasting'))
            report.update(10.3,dict(base,owner=-1,team_id=-1,state='unknown'))
            result=report.close(10.35)
            self.assertAlmostEqual(result['duration_seconds'],.35)
            self.assertAlmostEqual(result['state_seconds']['confirmed'],.2)
            self.assertAlmostEqual(result['state_seconds']['uncertain'],.1)
            self.assertAlmostEqual(result['unknown_team_owner_seconds']['confirmed'],.1)
            self.assertEqual(result['teams']['1']['confirmed_share_percent'],100)
            with path.open() as handle: intervals=list(csv.DictReader(handle))
            self.assertEqual(len(intervals),4)
            self.assertAlmostEqual(float(intervals[-1]['end_seconds']),10.35)

    def test_cli_defaults_and_explicit_full_rate_preserve_comparison_mode(self):
        from stream_video import main
        base=['stream_video.py','source.mp4','--tracking-mode','robust','--output-folder','results/new']
        for extra,rate,method in [([],15,'current'),(['--full-rate','--possession-mode','revised'],None,'revised'),
                                 (['--sample-fps','10'],10,'current')]:
            with patch('sys.argv',base+extra),patch('robust_stream.run') as run:
                main()
                self.assertEqual(run.call_args.kwargs['sample_fps'],rate)
                self.assertEqual(run.call_args.kwargs['possession_mode'],method)
        with patch('sys.argv',base+['--full-rate','--sample-fps','15']),contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:main()
            self.assertEqual(error.exception.code,2)

    def test_dense_metric_counts_switch_across_gap_and_maps_fragments(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            windows=[]
            for name,owners,mapping in [('development_control',[1,-1,5],[1]),('regression_control',[1,-1,2],[1,2])]:
                destination=root/name;destination.mkdir()
                samples=[];rows=[]
                for i,owner in enumerate(owners):
                    samples.append({'source_frame_index':i*4,'state':'controlled'})
                    result={'owner':owner,'state':'controlled' if owner!=-1 else 'unknown'}
                    rows.append({'source_frame_index':i*4,'scene_start':False,'methods':{'current':result,'revised':result}})
                (destination/'analysis.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
                windows.append({'clip':name,'review_status':'reviewed','identity_mapping':{'trial':mapping},'samples':samples})
            review=root/'review.json';review.write_text(json.dumps({'source_sha256':'test','windows':windows,'limits':[]}))
            scores=dense_scores(review,{'trial':root},'test',15)['scores']['trial']
            self.assertEqual(scores['development']['revised']['false_direct_switches'],0)
            self.assertEqual(scores['development']['revised']['false_switches_including_gaps'],1)
            self.assertEqual(scores['regression']['revised']['false_switches_including_gaps'],0)

    def test_dense_metric_rejects_unreviewed_identity_proposals(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'review.json'
            path.write_text(json.dumps({'source_sha256':'test','windows':[{'review_status':'unreviewed'}]}))
            with self.assertRaises(ValueError):dense_scores(path,{},'test',15)


if __name__=='__main__':unittest.main()
