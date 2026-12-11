"""Bounded sampled/full-rate runner for experimental tracking and possession."""
from collections import Counter, deque
from dataclasses import asdict
import json
import math
from pathlib import Path
import queue
import subprocess
import threading
import time

import cv2
import numpy as np
import psutil
import supervision as sv
import torch
from PIL import Image

from ball_aquisition.temporal_possession import PossessionConfig
from ball_aquisition.revised_possession import PossessionComparison, PossessionReport
from benchmarking.data import digest, read_json, require, write_json
from configs import PLAYER_DETECTOR_PATH, BALL_DETECTOR_PATH
from trackers.robust import TrackingConfig, BallFilter, IdentityManager, clipped_box, appearance_hist, iou


class FrameReader:
    """Small bounded prefetch queue; cancellation never leaves a blocked producer."""
    def __init__(self, source, start, count, capacity, stride=1):
        self.source, self.start, self.count = str(source), start, count
        if not isinstance(stride, int) or stride < 1:
            raise ValueError('Frame stride must be a positive integer')
        self.stride = stride
        self.queue = queue.Queue(maxsize=capacity)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name='video-decode', daemon=True)
        self.thread.start()

    def _put(self, value):
        while not self.stop.is_set():
            try:
                self.queue.put(value, timeout=.1)
                return
            except queue.Full:
                pass

    def _run(self):
        capture = cv2.VideoCapture(self.source)
        try:
            require(capture.isOpened(), 'Could not open video decoder')
            if self.start:
                require(capture.set(cv2.CAP_PROP_POS_FRAMES,self.start), 'Cannot seek to selected start')
            for index in range(self.start, self.start+self.count):
                if self.stop.is_set():
                    break
                ok = capture.grab()
                require(ok, f'Source decode failed at frame {index}')
                if (index-self.start) % self.stride == 0:
                    ok, frame = capture.retrieve()
                    require(ok, f'Source retrieve failed at frame {index}')
                    self._put((index,frame))
        except Exception as error:
            self._put(error)
        finally:
            capture.release()
            self._put(None)

    def get(self):
        item = self.queue.get(timeout=120)
        if isinstance(item, Exception):
            raise item
        return item

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)


class AsyncEncoder:
    def __init__(self, path, width, height, fps):
        from stream_video import VideoEncoder
        self.encoder = VideoEncoder(path,width,height,fps)
        self.pool = __import__('concurrent.futures', fromlist=['ThreadPoolExecutor']).ThreadPoolExecutor(max_workers=1)
        self.pending = deque()

    def write(self, frame):
        if len(self.pending) >= 2:
            self.pending.popleft().result()
        self.pending.append(self.pool.submit(self.encoder.write,frame))

    def close(self):
        try:
            while self.pending:
                self.pending.popleft().result()
        finally:
            self.pool.shutdown(wait=True)
            self.encoder.close()


class SceneGuard:
    """Detect visual discontinuities, not replays or proof of active gameplay."""
    def __init__(self):
        self.previous = None
        self.hist = None

    def update(self, frame):
        thumb = cv2.resize(frame,(160,90))
        hsv = cv2.cvtColor(thumb,cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv],[0,1],None,[24,16],[0,180,0,256])
        cv2.normalize(hist,hist)
        if self.previous is None:
            cut = True
        else:
            difference = np.mean(np.abs(thumb.astype(float)-self.previous))/255
            histogram = cv2.compareHist(self.hist,hist,cv2.HISTCMP_BHATTACHARYYA)
            cut = bool((difference > .20 and histogram > .25) or difference > .40 or histogram > .65)
            if cut:
                # A camera pan/zoom or exposure change is not a cut. Test whether
                # a single small affine warp still explains the background.
                before=cv2.cvtColor(self.previous,cv2.COLOR_BGR2GRAY)
                after=cv2.cvtColor(thumb,cv2.COLOR_BGR2GRAY)
                before_normalized=cv2.equalizeHist(before)
                after_normalized=cv2.equalizeHist(after)
                points=cv2.goodFeaturesToTrack(before_normalized,80,.01,5)
                if points is not None and len(points)>=12:
                    moved,status,_=cv2.calcOpticalFlowPyrLK(before_normalized,after_normalized,points,None,winSize=(15,15),maxLevel=2)
                    if moved is not None:
                        valid=status.ravel()==1
                        if valid.sum()>=12:
                            matrix,inliers=cv2.estimateAffinePartial2D(points[valid],moved[valid],method=cv2.RANSAC,
                                                                     ransacReprojThreshold=2)
                            if matrix is not None and inliers.mean()>=.6:
                                warped=cv2.warpAffine(before,matrix,(160,90)).astype(float)
                                mask=cv2.warpAffine(np.ones_like(before),matrix,(160,90))>0
                                residual=after.astype(float)-warped
                                residual-=np.median(residual[mask])
                                if np.mean(np.abs(residual[mask]))/255<.12:
                                    cut=False
        self.previous, self.hist = thumb,hist
        return cut


class AppearanceBank:
    """One batched CLIP image encoding supplies team evidence and appearance features."""
    def __init__(self, prompts, device, config):
        from team_assigner import TeamAssigner
        self.assigner = TeamAssigner(*prompts)
        self.assigner.load_model()
        self.model, self.processor = self.assigner.model.to(device), self.assigner.processor
        self.device, self.config = device,config
        text = self.processor(text=[*prompts,'a basketball referee wearing a referee uniform'],
                              return_tensors='pt',padding=True).to(device)
        with torch.inference_mode():
            self.text = torch.nn.functional.normalize(self.model.get_text_features(**text),dim=-1)
        self.cache = {}

    def update(self, frame, players, timestamp):
        fresh, crops = [], []
        for player in players:
            raw = player['raw_track_id']
            old = self.cache.get(raw)
            box = player['bbox']
            clear = box[3]-box[1]>=40 and not any(iou(box,p['bbox'])>.35 for p in players if p is not player)
            if clear and (old is None or timestamp-old['time']>=self.config.appearance_interval_seconds):
                x1,y1,x2,y2 = box
                torso = clipped_box([x1+.15*(x2-x1),y1+.2*(y2-y1),x2-.15*(x2-x1),y1+.65*(y2-y1)],frame.shape)
                if torso is None:
                    continue
                a,b,c,d = map(int,torso)
                crop = frame[b:d,a:c]
                if crop.size:
                    fresh.append((player,torso))
                    crops.append(Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)))
        if crops:
            inputs = self.processor(images=crops,return_tensors='pt').to(self.device)
            with torch.inference_mode():
                features = torch.nn.functional.normalize(self.model.get_image_features(**inputs),dim=-1)
                probabilities = (self.model.logit_scale.exp()*(features@self.text.T)).softmax(-1).cpu().numpy()
                features = features.cpu().numpy()
            for (player,torso), feature, probs in zip(fresh,features,probabilities):
                winner = int(np.argmax(probs))
                ordered = sorted(probs,reverse=True)
                team = winner+1 if winner<2 and ordered[0]>=.65 and ordered[0]-ordered[1]>=.20 else -1
                self.cache[player['raw_track_id']] = {'time':timestamp,'feature':feature,
                    'hist':appearance_hist(frame,torso),'team_id':team,'team_score':float(ordered[0])}
        fresh_ids = {p['raw_track_id'] for p,_ in fresh}
        for player in players:
            entry = self.cache.get(player['raw_track_id'])
            if entry:
                player.update({k:v for k,v in entry.items() if k!='time'})
            player['fresh_appearance'] = player['raw_track_id'] in fresh_ids
        self.cache = {k:v for k,v in self.cache.items() if timestamp-v['time']<self.config.identity_recovery_seconds}


def detections_list(result, class_name, offset=(0,0), source='detector'):
    class_id = next((k for k,v in result.names.items() if v==class_name),None)
    if class_id is None or result.boxes is None:
        return []
    boxes = result.boxes.data.cpu().numpy()
    output = []
    for row in boxes:
        if int(row[-1])==class_id:
            output.append({'bbox':(row[:4]+np.tile(offset,2)).tolist(),
                           'confidence':float(row[-2]),'source':source})
    return output


def render(frame, row):
    canvas = frame.copy()
    h,w = canvas.shape[:2]
    occupied = []
    possession = row.get('methods', {}).get('enhanced')
    ball = row['ball_display']
    if ball:
        x1,y1,x2,y2 = ball['bbox']
        occupied.append([x1-35,y1-25,x2+35,y2+25])
    for player in sorted(row['players'],key=lambda p:(not p['observed'],p['track_id'])):
        x1,y1,x2,y2 = map(lambda x:int(round(x)),player['bbox'])
        color = {1:(255,190,70),2:(80,180,255)}.get(player['team_id'],(180,180,180))
        owner = bool(possession and possession['owner']==player['track_id'])
        if owner:
            color = (60,255,120) if possession['state']=='controlled' else (0,200,255)
        if player['observed']:
            cv2.rectangle(canvas,(x1,y1),(x2,y2),color,2 if owner else 1)
        else:
            for x in range(x1,x2,12):
                cv2.line(canvas,(x,y1),(min(x+5,x2),y1),color,1)
                cv2.line(canvas,(x,y2),(min(x+5,x2),y2),color,1)
        label = f"P{player['track_id']}" + (' ?' if player['identity_status']=='provisional' else '')
        if not player['observed']:
            label += ' est.'
        (tw,th),_ = cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.48,1)
        for x,y in ((x1,y1-th-8),(x2+3,y1),(x1,y2+3),(x1-tw-8,y1)):
            x,y = max(0,min(x,w-tw-8)),max(0,min(y,h-th-8))
            rect = [x,y,x+tw+8,y+th+8]
            if any(iou(rect,other)>0 for other in occupied):
                continue
            cv2.rectangle(canvas,(x,y),(x+tw+8,y+th+8),(22,25,29),-1)
            cv2.putText(canvas,label,(x+4,y+th+3),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
            occupied.append(rect)
            break
    if ball:
        x1,y1,x2,y2 = ball['bbox']
        c = (round((x1+x2)/2),round((y1+y2)/2))
        radius = max(8,round(max(x2-x1,y2-y1)/2)+4)
        color = (60,255,120) if ball['observed'] else (0,200,255)
        if ball['observed']:
            cv2.circle(canvas,c,radius,(0,0,0),4,cv2.LINE_AA)
            cv2.circle(canvas,c,radius,color,2,cv2.LINE_AA)
            for a,b in (((c[0]-radius-5,c[1]),(c[0]+radius+5,c[1])),((c[0],c[1]-radius-5),(c[0],c[1]+radius+5))):
                cv2.line(canvas,a,b,(0,0,0),3,cv2.LINE_AA)
                cv2.line(canvas,a,b,color,1,cv2.LINE_AA)
        else:
            for angle in range(0,360,60):
                cv2.ellipse(canvas,c,(radius,radius),0,angle,angle+30,color,2,cv2.LINE_AA)
    # Compact status replaces the old debug footer only for this new render mode.
    text = f"EXPERIMENTAL | {row['timestamp_seconds']:.2f}s | ball {row['ball_state']} | IDs are estimated"
    cv2.rectangle(canvas,(0,0),(min(w,650),24),(22,25,29),-1)
    cv2.putText(canvas,text,(7,17),cv2.FONT_HERSHEY_SIMPLEX,.43,(240,240,240),1,cv2.LINE_AA)
    if possession:
        owner, team = possession['owner'], possession.get('team_id', -1)
        label = (f"Player {owner} - " + (f"Team {team}" if team in (1,2) else 'team unknown')) if owner != -1 else ('Ball unassigned' if possession['state']=='unassigned' else 'Owner unknown')
        state = {'controlled':'confirmed', 'coasting':'uncertain continuity'}.get(possession['state'], possession['state'])
        label += f" | {state}"
        cv2.rectangle(canvas,(0,25),(min(w,650),49),(22,25,29),-1)
        cv2.putText(canvas,label,(7,42),cv2.FONT_HERSHEY_SIMPLEX,.43,(240,240,240),1,cv2.LINE_AA)
    return cv2.copyMakeBorder(canvas,0,h%2,0,w%2,cv2.BORDER_CONSTANT,value=0)


def run(source, folder, max_source_frames=0, device='0', config_path=None,
        team_1='white shirt',team_2='blue shirt', tracking_config=None, start_frame=0,
        sample_fps=15, possession_mode='current'):
    from stream_video import transfer_audio, sample_plan
    from ultralytics import YOLO
    config = tracking_config or TrackingConfig()
    source,folder = Path(source).resolve(),Path(folder).resolve()
    require(source.is_file(),'Input video is missing')
    require(not folder.exists(),'Output folder already exists; previous results are preserved')
    require(isinstance(max_source_frames,int) and max_source_frames>=0,'Invalid frame limit')
    require(isinstance(start_frame,int) and start_frame>=0,'Invalid start frame')
    require(possession_mode in ('current','revised'),'Invalid possession mode')
    root = Path(__file__).resolve().parent
    implementation_hashes={str(p.relative_to(root)):digest(p) for p in
                           (root/'robust_stream.py',root/'trackers/robust.py',root/'ball_aquisition/temporal_possession.py',
                            root/'ball_aquisition/revised_possession.py')}
    settings = read_json(config_path or root/'configs/analysis.json')
    possession_config = PossessionConfig(**settings['possession'])
    cap = cv2.VideoCapture(str(source))
    fps,total = cap.get(cv2.CAP_PROP_FPS),int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width,height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    require(math.isfinite(fps) and 0<fps<1000 and total>start_frame,'Invalid source timing or start frame')
    count = min(total-start_frame,max_source_frames) if max_source_frames else total-start_frame
    plan = sample_plan(fps,count,fps if sample_fps is None else sample_fps)
    analysis_fps, stride, analysis_count = plan['fps'],plan['stride'],plan['analysis_frames']
    cuda = device!='cpu'
    require(not cuda or torch.cuda.is_available(),'CUDA unavailable')
    target = 'cuda:'+str(device) if cuda else 'cpu'
    torch.set_num_threads(config.cpu_threads)
    if cuda:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(target)
    folder.mkdir(parents=True)
    (folder/'frames').mkdir()
    write_json(folder/'progress.json',{'status':'loading_models'})
    wall_started = time.monotonic()
    player_model,ball_model = YOLO(str(root/PLAYER_DETECTOR_PATH)),YOLO(str(root/BALL_DETECTOR_PATH))
    appearances = AppearanceBank((team_1,team_2),target,config)
    tracker = sv.ByteTrack(track_activation_threshold=.5,frame_rate=max(1,round(analysis_fps)),
                           lost_track_buffer=30,minimum_consecutive_frames=2)
    identities,ball,scenes = IdentityManager(config),BallFilter(config),SceneGuard()
    # At most two initial detector batches of decoded frames, never a full video.
    reader = FrameReader(source,start_frame,count,max(1,config.batch_size*2),stride)
    encoder = None
    batch_size = config.batch_size
    batch_changes = []
    current = {}
    states,ball_states = Counter(),Counter()
    cuts,samples = [],[]
    sample_indices = {min(analysis_count-1,round(seconds*analysis_fps)) for seconds in (min(60,count/fps/3),count/fps/2,max(0,count/fps-30))}
    scene_id, completed, raw_count, observed_count = -1,0,0,0
    peak_ram,peak_gpu,peak_allocated = 0,0,0
    resource_samples,latencies = [],deque(maxlen=4096)
    inference_seconds,inference_frames = 0.,0
    selected_index = 0
    started = time.monotonic()
    last_gpu_sample = -math.inf
    gpu_util = []
    possession = PossessionComparison(analysis_fps, possession_config)
    report = PossessionReport(folder/'possession_timeline.csv')

    def evidence():
        nonlocal scene_id,selected_index,batch_size,raw_count,observed_count,inference_seconds,inference_frames
        done = False
        pending = []
        while not done or pending:
            available = psutil.virtual_memory().available
            free_gpu = torch.cuda.mem_get_info(target)[0] if cuda else math.inf
            if available < config.ram_reserve_gib*2**30 or free_gpu < config.vram_reserve_mib*2**20:
                if batch_size>1:
                    batch_size=max(1,batch_size//2)
                    batch_changes.append({'frame':selected_index,'batch_size':batch_size,'reason':'memory_reserve'})
                    with reader.queue.mutex:
                        reader.queue.maxsize=max(1,batch_size*2)
                require(available>350*2**20,'Insufficient free RAM even with bounded processing; partial results retained')
            while len(pending)<batch_size and not done:
                item=reader.get()
                if item is None:
                    done=True
                else:
                    pending.append(item)
            if not pending:
                break
            items = pending[:batch_size]
            frames = [item[1] for item in items]
            began=time.monotonic()
            try:
                kwargs=dict(imgsz=config.image_size,device=device,half=cuda and config.half,verbose=False)
                player_results=player_model.predict(frames,conf=.1,**kwargs)
                ball_results=ball_model.predict(frames,conf=config.ball_candidate_confidence,**kwargs)
                player_results=[r.cpu() for r in player_results]
                ball_results=[r.cpu() for r in ball_results]
            except torch.cuda.OutOfMemoryError:
                if batch_size==1:
                    raise RuntimeError('GPU memory exhausted at batch 1; resolution and source frames were not reduced')
                player_results,ball_results=[],[]
                torch.cuda.empty_cache()
                batch_size=max(1,batch_size//2)
                batch_changes.append({'frame':selected_index,'batch_size':batch_size,'reason':'cuda_oom_retry'})
                continue
            elapsed=time.monotonic()-began
            inference_seconds+=elapsed
            inference_frames+=len(items)
            latencies.append(elapsed/len(items))
            del pending[:len(items)]
            for (source_index,frame),p_result,b_result in zip(items,player_results,ball_results):
                timestamp=source_index/fps
                cut=scenes.update(frame)
                if cut:
                    tracker.reset()
                    appearances.cache.clear()
                    scene_id+=1
                    cuts.append(selected_index)
                    ball.reset()
                all_detections=sv.Detections.from_ultralytics(p_result)
                player_class=next(k for k,v in p_result.names.items() if v=='Player')
                filtered=all_detections[all_detections.class_id==player_class]
                tracked=tracker.update_with_detections(filtered)
                observations=[]
                for det in tracked:
                    box=clipped_box(det[0],frame.shape)
                    if box is not None:
                        observations.append({'raw_track_id':int(det[4]),'bbox':box,'confidence':float(det[2])})
                appearances.update(frame,observations,timestamp)
                players=identities.update(observations,timestamp,frame.shape,cut)
                referees=detections_list(p_result,'Ref')
                excluded=[r['bbox'] for name in ('Overlay','Scoreboard','Clock')
                          for r in detections_list(p_result,name) if r['confidence']>=.5
                          and (r['bbox'][2]-r['bbox'][0])*(r['bbox'][3]-r['bbox'][1])<width*height*.4]
                candidates=detections_list(b_result,'Ball')
                # Reject near-identical duplicate candidates from the optional ROI pass.
                if selected_index%3==0 and not any(c['confidence']>=.5 for c in candidates):
                    roi=ball.roi(frame.shape)
                    if roi is not None:
                        x1,y1,x2,y2=map(int,roi)
                        if x2>x1 and y2>y1:
                            crop=ball_model.predict(frame[y1:y2,x1:x2],imgsz=640,conf=config.ball_candidate_confidence,
                                device=device,half=cuda and config.half,verbose=False)[0]
                            for candidate in detections_list(crop,'Ball',(x1,y1),'roi_detector'):
                                if not any(iou(candidate['bbox'],c['bbox'])>.5 for c in candidates):
                                    candidates.append(candidate)
                observed_players=[p for p in players if p['observed']]
                # Head-region evidence must also work while ByteTrack is still
                # confirming a new player after a cut or initial detection.
                head_players=list(observed_players)
                for index,region in enumerate(detections_list(p_result,'Player')+referees):
                    if region['confidence']>=.4 and not any(iou(region['bbox'],p['bbox'])>.7 for p in head_players):
                        head_players.append({'track_id':-index-1,'bbox':region['bbox']})
                display=ball.update(candidates,head_players,timestamp,frame.shape,frame,cut,excluded)
                evidence_ball=display if display and display['observed'] else None
                raw=max(candidates,key=lambda c:c['confidence'],default=None)
                raw_count+=raw is not None
                observed_count+=evidence_ball is not None
                # Close-ups are conservatively excluded from ownership, not classified as replays.
                usable=len(observed_players)>=3 and np.median([p['bbox'][3]-p['bbox'][1] for p in observed_players])<height*.65
                exclusion = ('insufficient_observed_players' if len(observed_players)<3 else 'close_up') if not usable else None
                row={'schema_version':4,'frame_index':selected_index,'source_frame_index':source_index,
                     'timestamp_seconds':timestamp,'scene_start':cut,'scene_id':scene_id,'players':players,
                     'referees':referees,'excluded_graphics':excluded,'ball_candidates':candidates,'ball_raw':raw,'ball_filtered':evidence_ball,
                     'ball_display':display,'ball_state':display['state'] if display else 'lost',
                     'scene_usable_for_possession':bool(usable),'possession_exclusion_reason':exclusion,
                     'methods':{},'observation_source':'every_source_frame' if stride==1 else 'sampled_source_frame'}
                current.update(row=row,frame=frame)
                yield row
                selected_index+=1

    try:
        with (folder/'analysis.jsonl').open('w',encoding='utf-8') as trace:
            for row in evidence():
                row,frame=current['row'],current['frame']
                row['methods'].update(possession.step(row))
                prediction=row['methods'][possession_mode]
                row['methods']['enhanced']=prediction
                report.update(row['timestamp_seconds'],prediction)
                rendered=render(frame,row)
                if encoder is None:
                    encoder=AsyncEncoder(folder/'video.partial.mp4',rendered.shape[1],rendered.shape[0],analysis_fps)
                encoder.write(rendered)
                trace.write(json.dumps(row,allow_nan=False)+'\n')
                states[prediction['state']]+=1
                ball_states[row['ball_state']]+=1
                if completed in sample_indices:
                    image_path=folder/'frames'/f'frame_{completed:06d}.jpg'
                    require(cv2.imwrite(str(image_path),rendered),'Failed to save sample image')
                    samples.append({'frame_index':completed,'source_frame_index':row['source_frame_index'],
                                    'image':str(image_path.relative_to(folder))})
                completed+=1
                rss=psutil.Process().memory_info().rss
                peak_ram=max(peak_ram,rss)
                if cuda:
                    peak_gpu=max(peak_gpu,torch.cuda.max_memory_reserved(target))
                    peak_allocated=max(peak_allocated,torch.cuda.max_memory_allocated(target))
                if completed%120==0 or completed==analysis_count:
                    trace.flush()
                    elapsed=time.monotonic()-started
                    resource_samples.append({'frame':completed,'rss_gib':rss/2**30,'elapsed_seconds':elapsed})
                    if time.monotonic()-last_gpu_sample>=30 and cuda:
                        try:
                            value=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,temperature.gpu',
                                '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
                            if value.returncode==0:
                                gpu_util.append({'frame':completed,'values':value.stdout.strip()})
                        except (OSError,subprocess.TimeoutExpired):
                            pass
                        last_gpu_sample=time.monotonic()
                    write_json(folder/'progress.json',{'status':'processing','frames_completed':completed,'frames_total':analysis_count,
                        'percent':100*completed/analysis_count,'processing_fps':completed/elapsed,'elapsed_seconds':elapsed,
                        'peak_process_ram_gib':peak_ram/2**30,'peak_cuda_reserved_mib':peak_gpu/2**20,'batch_size':batch_size})
                    print(f'{100*completed/analysis_count:.1f}% | {completed}/{analysis_count} | {completed/elapsed:.1f} FPS | RAM {peak_ram/2**30:.2f} GiB | VRAM {peak_gpu/2**20:.0f} MiB',flush=True)
        require(completed==analysis_count,'Not every selected source frame was processed')
        team_summary=report.close((start_frame+count)/fps)
        write_json(folder/'team_summary.json',team_summary)
    except BaseException as error:
        write_json(folder/'progress.json',{'status':'failed','frames_completed':completed,'error':str(error)})
        raise
    finally:
        report.abort()
        reader.close()
        if encoder is not None:
            encoder.close()
    # Preserve the selected source audio offset for excerpt verification runs.
    if start_frame:
        import imageio_ffmpeg
        command=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-nostdin','-n',
            '-i',str(folder/'video.partial.mp4'),'-ss',str(start_frame/fps),'-i',str(source),
            '-map','0:v:0','-map','1:a:0?','-c:v','copy','-c:a','aac','-b:a','128k',
            '-t',str(count/fps),'-movflags','+faststart',str(folder/'annotated.mp4')]
        with (folder/'audio.log').open('w') as log:
            subprocess.run(command,stdout=subprocess.DEVNULL,stderr=log,check=True,timeout=180)
    else:
        transfer_audio(folder/'video.partial.mp4',source,folder/'annotated.mp4',folder/'audio.log')
    elapsed=time.monotonic()-started
    summary={'schema_version':4,'mode':'robust_full_rate' if stride==1 else 'robust_sampled','status':'complete','release_status':'experimental',
        'source_video':str(source),'source_sha256':digest(source),'source_fps':fps,'source_frame_count':total,
        'source_start_frame':start_frame,'source_duration_seconds':count/fps,'processed_source_frames':count,
        'frame_count':completed,'fps':analysis_fps,'sample_stride':stride,'output_dimensions':[width+width%2,height+height%2],
        'possession_mode':possession_mode,'ambiguity_seconds':.13,'team_summary':team_summary,
        'tracking_config':asdict(config),'possession_config':asdict(possession_config),'team_prompts':[team_1,team_2],
        'implementation_sha256':implementation_hashes,
        'states':dict(states),'ball_states':dict(ball_states),'raw_ball_detections':raw_count,
        'filtered_ball_detections':observed_count,'scene_start_frames':cuts,'samples':samples,
        'track_ids_created':identities.next_id-1,'prediction_coverage':(states['controlled']+states['coasting'])/completed,
        'processing_seconds':elapsed,'total_wall_seconds':time.monotonic()-wall_started,'analysis_processing_fps':completed/elapsed,
        'detector_seconds':inference_seconds,'detector_frames':inference_frames,
        'detector_latency_ms_p50':float(np.percentile(latencies,50)*1000),
        'detector_latency_ms_p95':float(np.percentile(latencies,95)*1000),
        'peak_process_ram_gib_sampled':peak_ram/2**30,'peak_cuda_reserved_mib':peak_gpu/2**20,
        'peak_cuda_allocated_mib':peak_allocated/2**20,'resource_samples':resource_samples,'gpu_samples':gpu_util,
        'batch_changes':batch_changes,'limits':['Experimental automatic predictions; scores are not calibrated.',
            'No cross-cut recognition, jersey reading, physical speeds, distances or validated pass counts.',
            'Head-region and appearance heuristics can reject true balls or confuse similarly dressed players.',
            'Scene discontinuity heuristic is not replay or live-game recognition.',
            'Accuracy improvements require independently reviewed annotations; coverage is not accuracy.']}
    write_json(folder/'summary.json',summary)
    write_json(folder/'progress.json',{'status':'complete','frames_completed':completed,'frames_total':analysis_count,'percent':100})
    print(f'COMPLETE: {completed} frames at {analysis_fps:.6f} FPS in {folder}',flush=True)
    return summary
