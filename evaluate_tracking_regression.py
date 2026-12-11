"""Targeted, assistant-reviewed ball regression; not a research accuracy benchmark."""
import argparse
import json
import math
from pathlib import Path

from benchmarking.data import read_json, write_json
from stream_video import MotionFilter


def evaluate(folder):
    folder=Path(folder)
    labels=read_json(Path(__file__).parent/'benchmarks/tracking_regression/portrait_ball_review.json')
    summary=read_json(folder/'summary.json')
    if summary['source_sha256']!=labels['source_sha256']:
        raise ValueError('Reviewed frames belong to a different source')
    selected={x['frame_index']:x for x in labels['frames']}
    gate=MotionFilter()
    methods={name:{'true_positive':0,'false_positive':0,'false_negative':0,'head_errors':0}
             for name in ('legacy_selection_shared_candidates','robust')}
    samples=[]
    with (folder/'analysis.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line)
            candidates=[c for c in row['ball_candidates'] if c['confidence']>=.5]
            best=max(candidates,key=lambda c:c['confidence'],default=None)
            legacy=gate.update(best,row['source_frame_index'],row['scene_start'])
            if row['source_frame_index'] not in selected:
                continue
            label=selected[row['source_frame_index']]
            sample={'source_frame_index':row['source_frame_index']}
            for name,ball in (('legacy_selection_shared_candidates',legacy),('robust',row['ball_filtered'])):
                counts=methods[name]
                correct=head=False
                if ball:
                    x1,y1,x2,y2=ball['bbox']
                    x,y=(x1+x2)/2,(y1+y2)/2
                    correct=math.dist((x,y),label['ball_center'])<=22
                    a,b,c,d=label['head_box']
                    head=a<=x<=c and b<=y<=d
                    counts['true_positive' if correct else 'false_positive']+=1
                    counts['head_errors']+=int(head)
                if not correct:
                    counts['false_negative']+=1
                sample[name]={'observed':ball is not None,'correct_center':correct,'head_error':head}
            samples.append(sample)
    if len(samples)!=len(selected):
        raise ValueError('Trace does not cover all reviewed frames')
    for counts in methods.values():
        tp,fp,fn=counts['true_positive'],counts['false_positive'],counts['false_negative']
        counts['precision']=tp/(tp+fp) if tp+fp else None
        counts['recall']=tp/(tp+fn) if tp+fn else None
    result={'status':'targeted_development_regression','frames':len(samples),'methods':methods,'samples':samples,
            'annotations':labels,'release_status':'experimental',
            'limits':'Five selected assistant-reviewed frames; no general accuracy or identity improvement established. Legacy selection uses identical candidates including any ROI detections; it is not an untouched tutorial inference run.'}
    write_json(folder/'targeted_ball_evaluation.json',result)
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder')
    evaluate(parser.parse_args().folder)
