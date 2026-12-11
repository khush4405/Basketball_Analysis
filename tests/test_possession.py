import math
import unittest

from ball_aquisition.temporal_possession import PossessionConfig, TemporalPossessionDetector, temporal_ablation


def ball(box=(40, 40, 50, 50), confidence=0.9, observed=True):
    return {1: {'bbox': list(box), 'confidence': confidence, 'observed': observed,
                'source': 'detector' if observed else 'interpolated'}}


PLAYER = {1: {'bbox': [0, 0, 100, 100]}}


class PossessionTests(unittest.TestCase):
    def test_confirmation_duration_is_consistent_across_frame_rates(self):
        for fps in (25, 30, 60):
            with self.subTest(fps=fps):
                required = math.ceil(0.2 * fps)
                rows = TemporalPossessionDetector().detect([PLAYER] * required, [ball()] * required, fps)
                self.assertTrue(all(row['owner'] == -1 for row in rows[:-1]))
                self.assertEqual(rows[-1]['owner'], 1)

    def test_short_occlusion_decays_then_expires(self):
        rows = TemporalPossessionDetector().detect([PLAYER] * 5, [ball(), ball(), {}, {}, {}], 10)
        self.assertEqual([r['owner'] for r in rows], [-1, 1, 1, 1, -1])
        self.assertEqual(rows[2]['state'], 'coasting')
        self.assertLess(rows[3]['confidence'], rows[2]['confidence'])

    def test_interpolation_and_weak_detections_cannot_acquire_an_owner(self):
        for evidence in (ball(confidence=None, observed=False), ball(confidence=0.2)):
            rows = TemporalPossessionDetector().detect([PLAYER] * 10, [evidence] * 10, 10)
            self.assertTrue(all(r['owner'] == -1 for r in rows))

    def test_brief_gap_requires_another_real_observation_to_confirm(self):
        rows = TemporalPossessionDetector().detect([PLAYER] * 4, [ball(), {}, ball(), ball()], 10)
        self.assertEqual([r['owner'] for r in rows], [-1, -1, 1, 1])

    def test_confirmation_restarts_after_long_missing_evidence(self):
        rows = TemporalPossessionDetector().detect([PLAYER] * 7,
                                                   [ball(), {}, {}, {}, {}, ball(), ball()], 10)
        self.assertEqual([r['owner'] for r in rows], [-1, -1, -1, -1, -1, -1, 1])

    def test_sparse_observations_can_confirm_but_estimates_cannot(self):
        evidence = [ball()] + [ball(confidence=None, observed=False)] * 7 + [ball()]
        rows = TemporalPossessionDetector().detect([PLAYER] * 9, evidence, 30)
        self.assertTrue(all(r['owner'] == -1 for r in rows[:-1]))
        self.assertEqual(rows[-1]['owner'], 1)

    def test_ambiguous_overlapping_players_are_not_arbitrarily_selected(self):
        crowded = {1: PLAYER[1], 2: PLAYER[1]}
        rows = TemporalPossessionDetector().detect([crowded] * 4, [ball()] * 4, 10)
        self.assertTrue(all(r['owner'] == -1 for r in rows))
        self.assertEqual(rows[-1]['reason'], 'ambiguous_players')

    def test_clear_release_stops_ownership_immediately(self):
        rows = TemporalPossessionDetector().detect([PLAYER] * 3,
            [ball(), ball(), ball((300, 40, 310, 50))], 10)
        self.assertEqual(rows[1]['owner'], 1)
        self.assertEqual(rows[2]['owner'], -1)
        self.assertEqual(rows[2]['state'], 'unassigned')

    def test_dribble_just_below_bbox_does_not_imply_release(self):
        rows = TemporalPossessionDetector().detect([PLAYER] * 3,
            [ball(), ball(), ball((45, 103, 55, 113))], 10)
        self.assertEqual(rows[-1]['owner'], 1)

    def test_owner_disappearing_and_scene_cuts_clear_memory(self):
        detector = TemporalPossessionDetector()
        vanished = detector.detect([PLAYER, PLAYER, {}], [ball(), ball(), {}], 10)
        self.assertEqual(vanished[-1]['owner'], -1)
        cut = detector.detect([PLAYER] * 4, [ball()] * 4, 10, scene_cuts=[2])
        self.assertEqual([r['owner'] for r in cut], [-1, 1, -1, 1])

    def test_new_player_must_be_confirmed_and_cannot_inherit_old_owner(self):
        players = {**PLAYER, 2: {'bbox': [200, 0, 300, 100]}}
        rows = TemporalPossessionDetector().detect([players] * 4,
            [ball(), ball(), ball((240, 40, 250, 50)), ball((240, 40, 250, 50))], 10)
        self.assertEqual([r['owner'] for r in rows], [-1, 1, -1, 2])

    def test_scale_normalisation_preserves_decisions(self):
        detector = TemporalPossessionDetector()
        for scale in (0.5, 1, 2):
            players = {1: {'bbox': [x * scale for x in PLAYER[1]['bbox']]}}
            evidence = ball(tuple(x * scale for x in (45, 103, 55, 113)))
            rows = detector.detect([players] * 3, [evidence] * 3, 10)
            self.assertEqual(rows[-1]['owner'], 1)

    def test_temporal_ablation_only_carries_and_resets_at_a_cut(self):
        rows = temporal_ablation([1, -1, -1, -1], [PLAYER] * 4, 10, scene_cuts=[2])
        self.assertEqual([r['owner'] for r in rows], [1, 1, -1, -1])

    def test_invalid_inputs_and_configuration_are_rejected(self):
        for config in ({'max_carry_seconds': -1}, {'min_ball_confidence': 2},
                       {'confirmation_seconds': float('nan')}, {'max_distance_ratio': 0}):
            with self.assertRaises(ValueError):
                PossessionConfig(**config)
        with self.assertRaises(ValueError):
            TemporalPossessionDetector().detect([PLAYER], [], 30)


if __name__ == '__main__':
    unittest.main()
