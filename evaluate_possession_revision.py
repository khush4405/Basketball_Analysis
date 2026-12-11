"""Sparse source-reviewed audit. Never treats coverage or predicted labels as accuracy."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from benchmarking.data import read_json, write_json, digest, require


def owner_matches(row, result, label):
    if label['possession_state'] != 'controlled':
        return result['owner'] == -1 and result['state'] == label['possession_state']
    point = label['owner_anchor']
    # Spatial annotation is deliberately independent of run-specific track IDs.
    candidates = []
    for player in row['players']:
        if not player.get('observed', True):
            continue
        x1,y1,x2,y2=player['bbox']
        if x1 <= point[0] <= x2 and y1 <= point[1] <= y2:
            distance=math.hypot(point[0]-(x1+x2)/2,point[1]-(y1+y2)/2)/(y2-y1)
            candidates.append((distance,player['track_id']))
    candidates.sort()
    if not candidates or len(candidates)>1 and candidates[1][0]-candidates[0][0]<.05:
        return None  # Mapping ambiguity is reported, never silently counted as success.
    return result['owner']==candidates[0][1]


def ball_score(ball, label, tolerance):
    if label['ball_visibility']=='uncertain':return None
    if label['ball_visibility']=='absent':return 'fp' if ball else 'tn'
    if not ball:return 'fn'
    box=ball['bbox']; center=((box[0]+box[2])/2,(box[1]+box[3])/2)
    return 'tp' if math.dist(center,label['ball_center'])<=tolerance else 'fp_fn'


def aggregate(samples):
    result={}
    for method in ('current','revised'):
        rows=[s for s in samples if not s['excluded_scene']]
        controlled=[s for s in rows if s['truth']=='controlled']
        unmapped=sum(s[method]['correct'] is None for s in controlled)
        result[method]={'reviewed_gameplay_frames':len(rows),'controlled_truth_frames':len(controlled),
            'ambiguous_player_mapping_frames':unmapped,
            'correct':sum(s[method]['correct'] is True for s in rows),
            'accuracy_conservative':sum(s[method]['correct'] is True for s in rows)/len(rows) if rows else None,
            'correct_owner_coverage':sum(s[method]['correct'] is True for s in controlled)/len(controlled) if controlled else None,
            'assigned_frames':sum(s[method]['owner']!=-1 for s in rows),
            'false_ownership_switches_per_minute':None}
    return result


def dense_scores(path, roots, source_sha256, fps):
    review=read_json(path)
    require(review['source_sha256']==source_sha256,'Dense review source mismatch')
    totals={variant:{split:{method:Counter() for method in ('current','revised')}
                     for split in ('development','regression')} for variant in roots}
    for window in review['windows']:
        require(window['review_status']=='reviewed','Unreviewed dense mappings')
        for variant,root in roots.items():
            rows={r['source_frame_index']:r for r in map(json.loads,(root/window['clip']/'analysis.jsonl').read_text().splitlines())}
            mapped=set(window['identity_mapping'][variant])
            split=window['clip'].split('_')[0]
            for method in ('current','revised'):
                last_direct=last_assigned=None
                count=totals[variant][split][method]
                for sample in window['samples']:
                    row=rows[sample['source_frame_index']]
                    truth=sample['state'];prediction=row['methods'][method]
                    identity=prediction['owner']
                    named='reviewed_owner' if identity in mapped else f'other_{identity}'
                    assigned=identity!=-1
                    count['frames']+=1
                    count['correct']+= (assigned and identity in mapped) if truth=='controlled' else (not assigned and prediction['state']==truth)
                    count['controlled_truth_frames']+=truth=='controlled'
                    count['correct_owner_frames']+=truth=='controlled' and assigned and identity in mapped
                    count['assigned_frames']+=assigned
                    if row['scene_start'] or truth!='controlled':
                        last_direct=last_assigned=None
                        continue
                    if assigned:
                        if last_direct is not None and named!=last_direct:count['false_direct_switches']+=1
                        if last_assigned is not None and named!=last_assigned:count['false_switches_including_gaps']+=1
                        last_direct=last_assigned=named
                    else:last_direct=None
    for variant in totals.values():
        for split in variant.values():
            for count in split.values():
                for key in ('false_direct_switches','false_switches_including_gaps'):
                    count[key] = count[key]
                count['reviewed_seconds']=count['frames']/fps
                count['accuracy']=count['correct']/count['frames']
                count['correct_owner_coverage']=count['correct_owner_frames']/count['controlled_truth_frames']
                count['false_direct_switches_per_minute']=count['false_direct_switches']*60/count['reviewed_seconds']
                count['false_switches_including_gaps_per_minute']=count['false_switches_including_gaps']*60/count['reviewed_seconds']
    return {'annotation_sha256':digest(path),'scores':totals,'limits':review['limits']}


def evaluate(manifest_path, review_path, cached, fresh, output, dense_path=None):
    manifest,review=read_json(manifest_path),read_json(review_path)
    require(manifest['source_sha256']==review['source_sha256'],'Annotation source mismatch')
    labels={(r['clip'],r['source_frame_index']):r for r in review['labels']}
    samples={};balls={};missing={}
    for variant,root in (('cached60',cached),('fresh15',fresh)):
        samples[variant]=[];balls[variant]=Counter();missing[variant]=set(labels)
        for clip in manifest['clips']:
            with (root/clip['id']/'analysis.jsonl').open(encoding='utf-8') as handle:
                for line in handle:
                    row=json.loads(line);key=(clip['id'],row['source_frame_index'])
                    if key not in labels:continue
                    missing[variant].remove(key)
                    label=labels[key]
                    item={'clip':clip['id'],'source_frame_index':key[1],'split':clip['split'],
                          'truth':label['possession_state'],'excluded_scene':label['excluded_scene']}
                    for method in ('current','revised'):
                        result=row['methods'][method]
                        item[method]=dict(result,correct=owner_matches(row,result,label))
                    item['ball_score']=ball_score(row['ball_filtered'],label,review['ball_center_tolerance_pixels'])
                    balls[variant][item['ball_score'] or 'unscored_uncertain']+=1
                    samples[variant].append(item)
        require(not missing[variant],f'Missing reviewed frames in {variant}')
    scores={v:{split:aggregate([s for s in rows if s['split']==split]) for split in ('development','regression')}
            for v,rows in samples.items()}
    ball_metrics={}
    for variant,c in balls.items():
        tp,fp,fn=c['tp'],c['fp']+c['fp_fn'],c['fn']+c['fp_fn']
        ball_metrics[variant]={'counts':dict(c),'tp':tp,'fp':fp,'fn':fn,
            'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None}
    recall_change=ball_metrics['fresh15']['recall']-ball_metrics['cached60']['recall']
    ownership_pass=all(scores[v][split]['revised']['accuracy_conservative']>scores[v][split]['current']['accuracy_conservative']
                       and scores[v][split]['revised']['correct_owner_coverage']>=scores[v][split]['current']['correct_owner_coverage']
                       for v in scores for split in ('development','regression'))
    dense = dense_scores(dense_path,{'cached60':cached,'fresh15':fresh},manifest['source_sha256'],manifest['source_fps']/4) if dense_path else None
    switch_pass=dense_owner_pass=None
    if dense:
        switch_pass=all(s['revised']['false_switches_including_gaps']<=s['current']['false_switches_including_gaps']
                        and s['revised']['false_direct_switches']<=s['current']['false_direct_switches']
                        for v in dense['scores'].values() for s in v.values())
        dense_owner_pass=all(s['revised']['accuracy']>=s['current']['accuracy'] and
                             s['revised']['correct_owner_coverage']>=s['current']['correct_owner_coverage']
                             for v in dense['scores'].values() for s in v.values())
    gate=ownership_pass and recall_change>=-.05 and switch_pass is True and dense_owner_pass is True
    report={'annotation_sha256':digest(review_path),'manifest_sha256':digest(manifest_path),
            'source_sha256':manifest['source_sha256'],'sample_count':len(labels),'scores':scores,'ball_metrics':ball_metrics,
            'dense_review':dense,
            'release_gate':{'status':'PILOT_CHECKS_PASSED' if gate else 'NOT_PASSED','sparse_owner_accuracy_and_coverage_pass':ownership_pass,
                'ball_recall_change_percentage_points':100*recall_change,'ball_recall_noninferiority_pass':recall_change>=-.05,
                'false_switch_nonincrease_pass':switch_pass,'dense_owner_noninferiority_pass':dense_owner_pass,
                'reason':'Only a small assistant-reviewed development/regression check; general accuracy remains experimental. Full run allowed only if all pilot checks pass.'},
            'samples':samples,'limits':review['limits']+[
                'Cached60 and fresh15 have different tracker histories and clip-start initialization; this measures the sampled pipeline, not possession alone.',
                'Compare current/revised within each variant for identical evidence. Ambiguous owner mappings count as errors in conservative accuracy.',
                '22-pixel approximate ball-centre matching is a pilot diagnostic, not box-IoU detection AP.']}
    write_json(output,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('samples','limits')},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('benchmarks/possession_revision/manifest.json'))
    parser.add_argument('--review',type=Path,default=Path('benchmarks/possession_revision/review.json'))
    parser.add_argument('--cached',type=Path,default=Path('results/possession_revision/cached'))
    parser.add_argument('--fresh',type=Path,default=Path('results/possession_revision/fresh15'))
    parser.add_argument('--output',type=Path,default=Path('results/possession_revision/evaluation.json'))
    parser.add_argument('--dense',type=Path,default=Path('benchmarks/possession_revision/dense_review.json'))
    args=parser.parse_args()
    evaluate(args.manifest,args.review,args.cached,args.fresh,args.output,args.dense)
