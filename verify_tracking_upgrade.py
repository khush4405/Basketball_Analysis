"""Reproducible short integration/performance matrix; accuracy remains annotation-gated."""
import argparse
import gc
import json
from pathlib import Path
from dataclasses import replace

import numpy as np
import torch

from robust_stream import run
from trackers.robust import TrackingConfig, iou
from verify_stream_output import verify
from benchmarking.data import write_json, read_json


def compare_traces(first, second):
    count=owners=ball_agreements=observed_both=0
    overlaps=[]
    with Path(first).open() as a,Path(second).open() as b:
        for line_a,line_b in zip(a,b):
            x,y=json.loads(line_a),json.loads(line_b)
            assert x['source_frame_index']==y['source_frame_index']
            count+=1
            owners+=x['methods']['enhanced']['owner']==y['methods']['enhanced']['owner']
            ball_agreements+=x['ball_state']==y['ball_state']
            if x['ball_filtered'] and y['ball_filtered']:
                observed_both+=1
                overlaps.append(iou(x['ball_filtered']['bbox'],y['ball_filtered']['bbox']))
    return {'frames':count,'ball_state_agreement':ball_agreements/count,'owner_id_agreement':owners/count,
            'both_observed_frames':observed_both,'mean_ball_box_iou':float(np.mean(overlaps)) if overlaps else None,
            'note':'Numerical consistency only; predictions are not ground truth. ID agreement can differ with track numbering.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='results/tracking_upgrade/matrix')
    args=parser.parse_args()
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=True)
    base=TrackingConfig()
    variants=[('threads4',replace(base,cpu_threads=4)),('threads8',base),
              ('threads16',replace(base,cpu_threads=16)),('fp32',replace(base,half=False)),
              ('size960',replace(base,image_size=960)),('size640',replace(base,image_size=640))]
    results={}
    for name,config in variants:
        folder=root/name
        print('VARIANT',name,flush=True)
        if not (folder/'summary.json').exists():
            run('input_videos/video_1.mp4',folder,team_2='dark blue shirt',tracking_config=config,
                sample_fps=None,possession_mode='current')
        summary=read_json(folder/'summary.json')
        validation=verify(folder)
        results[name]={k:summary[k] for k in ('analysis_processing_fps','processing_seconds','peak_process_ram_gib_sampled',
                         'peak_cuda_reserved_mib','ball_states','track_ids_created','states','tracking_config')}
        results[name]['validation']=validation['status']
        gc.collect()
        torch.cuda.empty_cache()
    best=max((4,8,16),key=lambda n:results[f'threads{n}']['analysis_processing_fps'])
    comparison=compare_traces(root/'threads8/analysis.jsonl',root/'fp32/analysis.jsonl')
    # FP16 acceptance is conservative for this smoke test, not a quality claim.
    half_accepted=(comparison['ball_state_agreement']>=.95 and
                   comparison['mean_ball_box_iou'] is not None and comparison['mean_ball_box_iou']>=.90)
    report={'variants':results,'recommended_cpu_threads':best,'precision_comparison':comparison,
        'half_accepted_for_smoke':half_accepted,'accuracy_release_status':'experimental',
        'accuracy_metrics':{'ball_precision':None,'ball_recall':None,'head_false_positive_rate':None,
                            'identity_switches':None,'incorrect_identity_merges':None},
        'reason':'No independently reviewed dense ball/player annotations. Do not substitute prediction counts for accuracy.'}
    write_json(root/'comparison.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
