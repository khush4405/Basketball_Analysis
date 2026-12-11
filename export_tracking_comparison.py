"""Ball-only comparison on identical cached candidates; does not rerun detectors."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from benchmarking.data import read_json, require, write_json
from robust_stream import render
from stream_video import MotionFilter, VideoEncoder, transfer_audio


def export(folder, output):
    folder,output=Path(folder),Path(output)
    require(not output.exists(),'Comparison folder already exists')
    summary=read_json(folder/'summary.json')
    require(summary['schema_version']==3,'Need robust trace schema 3')
    output.mkdir(parents=True)
    capture=cv2.VideoCapture(summary['source_video'])
    capture.set(cv2.CAP_PROP_POS_FRAMES,summary.get('source_start_frame',0))
    require(summary.get('source_start_frame',0)==0,'Comparison exporter currently requires a source-prefix result')
    writer=None
    gate=MotionFilter()
    count=0
    try:
        with (folder/'analysis.jsonl').open() as trace:
            for line in trace:
                row=json.loads(line)
                ok,frame=capture.read()
                require(ok,'Source ended before comparison trace')
                left=frame.copy()
                candidates=[c for c in row['ball_candidates'] if c['confidence']>=.5]
                ball=gate.update(max(candidates,key=lambda c:c['confidence'],default=None),
                                 row['source_frame_index'],row['scene_start'])
                if ball:
                    x1,y1,x2,y2=ball['bbox']
                    c=(round((x1+x2)/2),round((y1+y2)/2))
                    cv2.circle(left,c,max(8,round(max(x2-x1,y2-y1)/2)+4),(0,0,0),4)
                    cv2.circle(left,c,max(8,round(max(x2-x1,y2-y1)/2)+4),(80,230,255),2)
                right=render(frame,row)
                left=cv2.copyMakeBorder(left,0,left.shape[0]%2,0,left.shape[1]%2,cv2.BORDER_CONSTANT,value=0)
                for image,title in ((left,'LEGACY BALL RULE | shared candidates'),(right,'ROBUST TRACKING | experimental')):
                    cv2.rectangle(image,(0,0),(image.shape[1],30),(22,25,29),-1)
                    cv2.putText(image,title,(7,20),cv2.FONT_HERSHEY_SIMPLEX,.48,(245,245,245),1,cv2.LINE_AA)
                combined=np.hstack((left,right))
                if writer is None:
                    writer=VideoEncoder(output/'comparison.partial.mp4',combined.shape[1],combined.shape[0],summary['fps'])
                writer.write(combined)
                if row['source_frame_index'] in (126,140):
                    cv2.imwrite(str(output/f"comparison_{row['source_frame_index']}.jpg"),combined)
                count+=1
    finally:
        capture.release()
        if writer is not None: writer.close()
    require(count==summary['frame_count'],'Comparison count mismatch')
    transfer_audio(output/'comparison.partial.mp4',summary['source_video'],output/'comparison.mp4',output/'audio.log')
    capture=cv2.VideoCapture(str(output/'comparison.mp4'))
    decoded=0
    while True:
        ok,_=capture.read()
        if not ok:break
        decoded+=1
    capture.release()
    require(decoded==count,'Comparison video decode count mismatch')
    write_json(output/'validation.json',{'status':'PASS','frames':count,
        'comparison':'Ball-selection rules use identical candidates; left is not a full legacy player-tracking rerun.',
        'source_trace':str(folder.resolve()),'accuracy':'Illustration only; see targeted_ball_evaluation.json for five reviewed frames.'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder')
    parser.add_argument('output')
    args=parser.parse_args()
    export(args.folder,args.output)
