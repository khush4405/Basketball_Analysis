import unittest
import cv2
import tempfile
from pathlib import Path
from dataclasses import replace
import numpy as np

from trackers.robust import BallFilter,IdentityManager,TrackingConfig,clipped_box
from robust_stream import SceneGuard,render,FrameReader,AsyncEncoder


def candidate(x,y=200,confidence=.9):
    return {'bbox':[x,y,x+12,y+12],'confidence':confidence}


def person(raw,x=100,feature=None,team=1):
    return {'raw_track_id':raw,'bbox':[x,100,x+70,300],'confidence':.9,'feature':feature,
            'team_id':team,'team_score':.9,'fresh_appearance':True}


class RobustTrackingTests(unittest.TestCase):
    def test_invalid_settings_rejected(self):
        for kwargs in ({'batch_size':0},{'image_size':123},{'ball_prediction_seconds':float('nan')},
                       {'identity_similarity':2},{'ball_candidate_confidence':.8}):
            with self.assertRaises(ValueError): TrackingConfig(**kwargs)

    def test_ball_prediction_is_bounded_and_has_no_detector_confidence(self):
        ball=BallFilter()
        self.assertTrue(ball.update([candidate(100)],[],0,(720,1280))['observed'])
        self.assertTrue(ball.update([candidate(110)],[],.03,(720,1280))['observed'])
        predicted=ball.update([],[],.1,(720,1280))
        self.assertEqual(predicted['state'],'predicted')
        self.assertFalse(predicted['observed'])
        self.assertIsNone(predicted['confidence'])
        self.assertIsNone(ball.update([],[],.24,(720,1280)))

    def test_cut_clears_ball_and_weak_detection_cannot_initialize(self):
        ball=BallFilter()
        ball.update([candidate(100)],[],0,(720,1280))
        self.assertIsNone(ball.update([],[],.03,(720,1280),scene_start=True))
        self.assertIsNone(ball.update([candidate(100,confidence=.3)],[],.06,(720,1280)))

    def test_motion_selects_true_candidate_over_distant_higher_score(self):
        ball=BallFilter()
        ball.update([candidate(100)],[],0,(720,1280))
        result=ball.update([candidate(110,confidence=.7),candidate(1000,confidence=.99)],[],.03,(720,1280))
        self.assertEqual(result['bbox'][0],110)

    def test_near_head_alone_does_not_reject_real_ball(self):
        ball=BallFilter()
        player={'track_id':1,'bbox':[100,100,170,300]}
        result=ball.update([candidate(125,110)], [player],0,(720,1280))
        self.assertTrue(result['observed'])
        for i in range(1,10):
            result=ball.update([candidate(125,110)], [player],i/30,(720,1280))
        self.assertTrue(result is None or not result['observed'] or result['head_penalty']>0)

    def test_conflicting_observation_suppresses_stale_prediction_and_recovers(self):
        ball=BallFilter()
        ball.update([candidate(100)],[],0,(720,1280))
        self.assertIsNone(ball.update([candidate(400)],[],.03,(720,1280)))
        recovered=ball.update([candidate(410)],[],.06,(720,1280))
        self.assertTrue(recovered['observed'])
        self.assertEqual(recovered['bbox'][0],410)

    def test_graphics_and_clipped_edge_candidates_do_not_initialize(self):
        ball=BallFilter()
        self.assertIsNone(ball.update([candidate(100)],[],0,(720,1280),excluded_regions=[[90,190,130,230]]))
        self.assertIsNone(ball.update([candidate(100,710)],[],.03,(720,1280)))

    def test_ball_reacquires_after_expired_prediction_and_rejects_time_reversal(self):
        ball=BallFilter()
        ball.update([candidate(100)],[],0,(720,1280))
        result=ball.update([candidate(1000)],[],1,(720,1280))
        self.assertTrue(result['observed'])
        with self.assertRaises(ValueError): ball.update([],[],.5,(720,1280))

    def test_identity_recovers_unique_appearance_and_expires(self):
        manager=IdentityManager()
        feature=np.array([1.,0.])
        first=manager.update([person(1,feature=feature)],0,(720,1280))[0]['track_id']
        manager.update([], .3,(720,1280))
        returned=manager.update([person(2,x=120,feature=feature)],.5,(720,1280))[0]
        self.assertEqual(returned['track_id'],first)
        self.assertEqual(returned['identity_status'],'recovered')
        expired=manager.update([person(3,x=120,feature=feature)],4,(720,1280))[0]
        self.assertNotEqual(expired['track_id'],first)

    def test_lookalikes_are_not_forced_and_cut_does_not_link(self):
        manager=IdentityManager()
        feature=np.array([1.,0.])
        first=manager.update([person(1,x=100,feature=feature),person(2,x=200,feature=feature)],0,(720,1280))
        old={p['track_id'] for p in first}
        new=manager.update([person(3,x=150,feature=feature)],.5,(720,1280))[0]
        self.assertNotIn(new['track_id'],old)
        cut=manager.update([person(3,x=150,feature=feature)],.6,(720,1280),True)[0]
        self.assertNotEqual(cut['track_id'],new['track_id'])

    def test_recovered_raw_id_cannot_duplicate_identity(self):
        manager=IdentityManager()
        feature=np.array([1.,0.])
        manager.update([person(1,feature=feature)],0,(720,1280))
        manager.update([person(2,feature=feature)],.5,(720,1280))
        rows=manager.update([person(1,feature=feature),person(2,x=250,feature=feature)],.6,(720,1280))
        self.assertEqual(len({r['track_id'] for r in rows}),len(rows))

    def test_occlusion_is_short_and_explicit(self):
        manager=IdentityManager()
        manager.update([person(1)],0,(720,1280))
        row=manager.update([], .1,(720,1280))[0]
        self.assertFalse(row['observed'])
        self.assertEqual(row['identity_status'],'occluded')
        self.assertEqual(manager.update([],.3,(720,1280)),[])

    def test_team_requires_repeated_fresh_evidence(self):
        manager=IdentityManager()
        p=person(1)
        self.assertEqual(manager.update([p],0,(720,1280))[0]['team_id'],-1)
        p['fresh_appearance']=False
        self.assertEqual(manager.update([p],.1,(720,1280))[0]['team_id'],-1)
        p['fresh_appearance']=True
        self.assertEqual(manager.update([p],.5,(720,1280))[0]['team_id'],1)

    def test_scene_guard_and_render_dimensions(self):
        guard=SceneGuard()
        frame=np.zeros((720,1280,3),np.uint8)
        self.assertTrue(guard.update(frame))
        self.assertFalse(guard.update(frame))
        self.assertTrue(guard.update(np.full_like(frame,255)))
        row={'players':[],'ball_display':None,'ball_state':'lost','timestamp_seconds':0}
        self.assertEqual(render(frame,row).shape,frame.shape)

    def test_exposure_change_with_matching_geometry_does_not_cut(self):
        rng=np.random.default_rng(4)
        frame=rng.integers(30,140,(90,160,3),dtype=np.uint8)
        guard=SceneGuard()
        guard.update(frame)
        self.assertFalse(guard.update(np.clip(frame.astype(int)+105,0,255).astype(np.uint8)))

    def test_prefetch_preserves_indices_and_stops_with_full_queue(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'source.mp4'
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),30,(80,60))
            for index in range(12): writer.write(np.full((60,80,3),index*15,np.uint8))
            writer.release()
            reader=FrameReader(path,3,4,1)
            try:
                self.assertEqual([reader.get()[0] for _ in range(4)],[3,4,5,6])
                self.assertIsNone(reader.get())
            finally: reader.close()
            reader=FrameReader(path,0,12,1)
            reader.get()
            reader.close()
            self.assertFalse(reader.thread.is_alive())

    def test_prefetch_decode_failure_is_delivered_to_consumer(self):
        reader=FrameReader('missing-test-file.mp4',0,1,1)
        try:
            with self.assertRaises(ValueError): reader.get()
        finally: reader.close()

    def test_background_encoder_retains_every_submitted_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'encoded.mp4'
            encoder=AsyncEncoder(path,80,60,30)
            try:
                for index in range(13): encoder.write(np.full((60,80,3),index*10,np.uint8))
            finally: encoder.close()
            cap=cv2.VideoCapture(str(path))
            decoded=0
            while True:
                ok,_=cap.read()
                if not ok:break
                decoded+=1
            cap.release()
            self.assertEqual(decoded,13)


if __name__=='__main__': unittest.main()
