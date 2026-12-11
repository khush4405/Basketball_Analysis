"""Compact review reel and same-evidence possession comparison, without inference."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

from benchmarking.data import read_json,write_json,digest,require
from robust_stream import render
from stream_video import VideoEncoder


def concat_list(path, videos):
    require(all("'" not in str(p) for p in videos),'Quote in media path is unsupported by this exporter')
    path.write_text(''.join(f"file '{p.resolve().as_posix()}'\n" for p in videos),encoding='utf-8')


def run(manifest_path, root):
    manifest=read_json(manifest_path)
    source=Path(manifest['source_video'])
    require(digest(source)==manifest['source_sha256'],'Source changed')
    fps=manifest['source_fps']/4
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    clips=manifest['clips']
    fresh=root/'fresh15';output=root/'deliverables'
    require(not output.exists(),'Deliverables exist; will not overwrite')
    output.mkdir();(output/'images').mkdir()
    videos=[fresh/c['id']/'annotated.mp4' for c in clips]
    concat_list(output/'reel_inputs.txt',videos)
    def encode(args,log):
        with (output/log).open('w') as handle:
            subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-nostdin','-n',*args],
                           stderr=handle,stdout=subprocess.DEVNULL,check=True,timeout=180)
    encode(['-f','concat','-safe','0','-i',str(output/'reel_inputs.txt'),'-map','0:v:0','-map','0:a:0?',
            '-c','copy','-movflags','+faststart',str(output/'review_reel.mp4')],'reel.log')
    selections=[c for c in clips if c['id'] in ('development_205','development_882','regression_535')]
    concat_list(output/'comparison_inputs.txt',[fresh/c['id']/'annotated.mp4' for c in selections])
    encoder=VideoEncoder(output/'comparison_silent.mp4',1280,428,fps)
    cap=cv2.VideoCapture(str(source));images=[];count=0
    try:
        for clip in selections:
            rows=[json.loads(line) for line in (fresh/clip['id']/'analysis.jsonl').read_text().splitlines()]
            cap.set(cv2.CAP_PROP_POS_FRAMES,clip['start_frame'])
            row_index=0
            for index in range(clip['source_frames']):
                require(cap.grab(),'Comparison source read failed')
                if index%4:continue
                ok,frame=cap.retrieve();require(ok,'Comparison retrieve failed')
                row=rows[row_index];canvas=np.zeros((428,1280,3),np.uint8)
                for column,method in enumerate(('current','revised')):
                    item=dict(row,methods=dict(row['methods'],enhanced=row['methods'][method]))
                    canvas[32:392,column*640:(column+1)*640]=cv2.resize(render(frame,item),(640,360))
                    heading='Previous possession' if method=='current' else 'Revised possession - EXPERIMENTAL'
                    cv2.putText(canvas,heading,(column*640+12,23),cv2.FONT_HERSHEY_SIMPLEX,.60,(255,255,255),1,cv2.LINE_AA)
                    p=row['methods'][method]
                    owner=f"Player {p['owner']}" if p['owner']!=-1 else 'Unknown owner'
                    cv2.putText(canvas,f"{row['timestamp_seconds']:.3f}s | {owner} | {p['state']}",
                                (column*640+12,416),cv2.FONT_HERSHEY_SIMPLEX,.56,(255,255,255),1,cv2.LINE_AA)
                encoder.write(canvas);count+=1
                target={'development_205':12360,'development_882':53148,'regression_535':32184}[clip['id']]
                if row['source_frame_index']==target:
                    path=output/'images'/f'{clip["id"]}_{target}.jpg'
                    require(cv2.imwrite(str(path),canvas),'Image export failed')
                    images.append({'path':str(path.resolve()),'source_frame_index':target,'label_source':'automatic predictions; not ground truth'})
                row_index+=1
            require(row_index==len(rows),'Comparison frame mismatch')
    finally:
        cap.release();encoder.close()
    encode(['-i',str(output/'comparison_silent.mp4'),'-f','concat','-safe','0','-i',str(output/'comparison_inputs.txt'),
            '-map','0:v:0','-map','1:a:0?','-c','copy','-t',str(count/fps),'-movflags','+faststart',str(output/'comparison.mp4')],
           'comparison.log')
    per_clip={};totals={}
    with (output/'possession_timeline.csv').open('w',encoding='utf-8',newline='') as handle:
        writer=None
        for clip in clips:
            folder=fresh/clip['id'];team=read_json(folder/'team_summary.json')
            per_clip[clip['id']]=team
            for key,value in team['state_seconds'].items():totals[key]=totals.get(key,0)+value
            with (folder/'possession_timeline.csv').open(encoding='utf-8',newline='') as timeline:
                for row in csv.DictReader(timeline):
                    row=dict(clip=clip['id'],**row)
                    if writer is None:
                        writer=csv.DictWriter(handle,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row)
    write_json(output/'team_summary.json',{'purpose':'Twelve selected excerpts only, revised method, experimental',
        'aggregate_state_seconds':totals,'per_clip':per_clip,'limits':'Player IDs are local to each excerpt. Not full-game possession.'})
    validations={}
    for name,expected in [('review_reel.mp4',1800),('comparison.mp4',count)]:
        capture=cv2.VideoCapture(str(output/name));actual=0
        rate=capture.get(cv2.CAP_PROP_FPS)
        while True:
            ok,_=capture.read()
            if not ok:break
            actual+=1
        capture.release();require(actual==expected,'Review media lost frames')
        require(abs(rate-fps)<1e-6,'Review media rate mismatch')
        probe=subprocess.run([ffmpeg,'-hide_banner','-i',str(output/name)],capture_output=True,text=True)
        require('Audio: aac' in probe.stderr,'Review audio is missing')
        audio=subprocess.run([ffmpeg,'-hide_banner','-v','error','-i',str(output/name),'-vn','-f','null','-'],capture_output=True,text=True,timeout=120)
        require(audio.returncode==0 and not audio.stderr.strip(),'Review audio decode failure')
        validations[name]={'status':'PASS','decoded_frames':actual,'fps':rate,'duration_seconds':actual/rate,'audio_aac':True}
    write_json(output/'validation.json',{'videos':validations,'images':images,'source_sha256':manifest['source_sha256'],
        'renderer_sha256':digest(Path('robust_stream.py')),'release_status':'experimental - quality gate failed'})
    print(json.dumps(validations,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=Path('benchmarks/possession_revision/manifest.json'))
    parser.add_argument('--root',type=Path,default=Path('results/possession_revision'))
    args=parser.parse_args();run(args.manifest,args.root)
