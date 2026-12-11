"""Frozen same-evidence possession replay and separate fresh sampled-video checks."""
import argparse
from collections import Counter
import gc
import json
from pathlib import Path

from ball_aquisition.revised_possession import PossessionComparison, PossessionReport
from ball_aquisition.temporal_possession import PossessionConfig
from benchmarking.data import digest, read_json, write_json, require


def cached(manifest_path, previous, output):
    manifest, summary = read_json(manifest_path), read_json(previous/'summary.json')
    require(manifest['source_sha256']==summary['source_sha256'], 'Source mismatch')
    require(not output.exists(), 'Replay output exists; will not overwrite')
    output.mkdir(parents=True)
    config=PossessionConfig(**summary['possession_config'])
    compatibility=PossessionComparison(summary['fps'],config)
    counters={}
    clips=[]
    for clip in manifest['clips']:
        folder=output/clip['id']; folder.mkdir()
        item=dict(clip,folder=folder,pair=PossessionComparison(summary['fps'],config),
                  file=(folder/'analysis.jsonl').open('w',encoding='utf-8'),states={m:Counter() for m in ('current','revised')},
                  reports={m:PossessionReport(folder/f'{m}_timeline.csv') for m in ('current','revised')})
        clips.append(item)
    mismatches=total=0
    try:
        with (previous/'analysis.jsonl').open(encoding='utf-8') as trace:
            for line in trace:
                row=json.loads(line)
                result=compatibility.step(row)['current']
                saved=row['methods']['enhanced']
                mismatches+=any(result[k]!=saved[k] for k in ('owner','state','confidence','reason'))
                total+=1
                for clip in clips:
                    source=row['source_frame_index']
                    if not clip['start_frame']<=source<clip['start_frame']+clip['source_frames']:
                        continue
                    item=dict(row)
                    if source==clip['start_frame']:
                        item['scene_start']=True
                    item['methods']=clip['pair'].step(item)
                    item['schema_version']=4
                    clip['file'].write(json.dumps(item,allow_nan=False)+'\n')
                    for method,result in item['methods'].items():
                        clip['states'][method][result['state']]+=1
                        clip['reports'][method].update(item['timestamp_seconds'],result)
        for clip in clips:
            end=(clip['start_frame']+clip['source_frames'])/manifest['source_fps']
            reports={m:report.close(end) for m,report in clip['reports'].items()}
            write_json(clip['folder']/'comparison.json',{'states':clip['states'],'duration_reports':reports})
            counters[clip['id']]=clip['states']
    finally:
        for clip in clips:
            clip['file'].close()
            for report in clip['reports'].values():report.abort()
    report={'source_sha256':summary['source_sha256'],'manifest_sha256':digest(manifest_path),
            'previous_trace_sha256':digest(previous/'analysis.jsonl'),
            'previous_method_exact_replay':{'frames':total,'mismatches':mismatches},
            'clip_states':counters,'limits':'Output coverage, not accuracy. Both methods share identical evidence and clip resets.'}
    write_json(output/'comparison.json',report)
    require(mismatches==0,'Previous method replay changed')
    print(json.dumps(report,indent=2))


def fresh(manifest_path, output):
    import torch
    from robust_stream import run
    from verify_stream_output import verify
    manifest=read_json(manifest_path)
    require(digest(Path(manifest['source_video']))==manifest['source_sha256'],'Source changed')
    output.mkdir(parents=True,exist_ok=True)
    results={}
    for clip in manifest['clips']:
        folder=output/clip['id']
        print('EXCERPT',clip['id'],flush=True)
        if not folder.exists():
            run(manifest['source_video'],folder,max_source_frames=clip['source_frames'],
                start_frame=clip['start_frame'],sample_fps=15,possession_mode='revised')
        summary=read_json(folder/'summary.json')
        require(summary['sample_stride']==manifest['sampling_stride'] and summary['schema_version']==4,
                'Existing run does not match this experiment')
        validation=verify(folder)
        results[clip['id']]={'validation':validation['status'],'fps':summary['fps'],
            'frames':summary['frame_count'],'processing_seconds':summary['processing_seconds'],
            'states':summary['states'],'ball_states':summary['ball_states']}
        write_json(output/'checks.json',results)
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('cached','fresh'))
    parser.add_argument('--manifest',type=Path,default=Path('benchmarks/possession_revision/manifest.json'))
    parser.add_argument('--previous',type=Path,default=Path('results/tracking_upgrade/highlights_full'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.mode=='cached':cached(args.manifest,args.previous,args.output)
    else:fresh(args.manifest,args.output)


if __name__=='__main__':main()
