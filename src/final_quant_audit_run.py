import os, sys, json, time, hashlib
from pathlib import Path
from collections import Counter
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
sys.path[:0]=['src','app']
import lamp_features as L
from final_pair_eval_io import load_pairs
from stealth_lamp_watch import OnnxDetector
assert 'PYTHONHOME' not in os.environ and 'PYTHONPATH' not in os.environ
root=Path(r'D:\Cache\its_night\2026-12-04_2000')
frames=[sorted(p.glob('frame_*.png'))[0] for p in sorted(root.iterdir()) if p.is_dir() and list(p.glob('frame_*.png'))]
assert len(frames)==12
images=[L.read_image(p) for p in frames]
assert all(x is not None for x in images)
out=Path('results/final_quant.json')
names={'detector':'vehicle_coco_yolov8n_960','lamp':'lamp_cnn_96'}
for p in [out]+[Path('models')/(n+s+'.onnx') for n in names.values() for s in ('_int8','_uint8')]:
    assert not p.exists(), p
res={'ort_version':ort.__version__,'available_providers':ort.get_available_providers(),'provider_requested':'CPUExecutionProvider','warmup':3,'timing_scope':'session.run only, batch 1, preprocessing excluded, default ORT threads','frames':[str(p) for p in frames],'frame_count':len(frames),'models':{}}
def session(p):
    so=ort.SessionOptions(); so.log_severity_level=3
    return ort.InferenceSession(str(p),sess_options=so,providers=['CPUExecutionProvider'])
def run(s,x):
    return s.run(None,{s.get_inputs()[0].name:x})[0]
def meta(p):
    m=onnx.load(str(p))
    return {'path':str(p),'bytes':p.stat().st_size,'MB':p.stat().st_size/1e6,'ops':dict(Counter(n.op_type for n in m.graph.node))}
def bench(s,xs):
    for x in xs[:3]: run(s,x)
    ts=[]
    for x in xs:
        t=time.perf_counter(); run(s,x); ts.append((time.perf_counter()-t)*1000)
    return {'provider':s.get_providers(),'n':len(ts),'mean_ms':float(np.mean(ts)),'p90_ms':float(np.percentile(ts,90)),'samples_ms':ts}
def tensor(im,size):
    x=L.cv2.resize(im,(size,size),interpolation=L.cv2.INTER_AREA)
    return np.ascontiguousarray(x[:,:,::-1].transpose(2,0,1)[None],dtype=np.float32)/255
def acc(s,items):
    ys=[]; ps=[]
    for it in items:
        for k,y in [('on',1),('off',0)]:
            im=L.read_image(it[k]); assert im is not None
            ps.append(int(float(np.squeeze(run(s,tensor(im,96))))>=0)); ys.append(y)
    y=np.array(ys); p=np.array(ps)
    a=float(np.mean(p[y==1]==1)); b=float(np.mean(p[y==0]==0))
    return {'n':len(y),'on_acc':a,'off_acc':b,'balanced_acc':(a+b)/2,'correct':int((p==y).sum()),'delta_vs_report_pp':((a+b)/2-.9202)*100}
det=OnnxDetector(Path('models')/(names['detector']+'.onnx'))
dx=[tensor(det.letterbox(im)[0],960) for im in images]
# deterministic spatial crops, unique source boxes, no implication of 100 distinct vehicles
crops=[]; cropinfo=[]
for i,im in enumerate(images):
    h,w=im.shape[:2]
    for j in range(9):
        if len(crops)==100: break
        x=round((w-96)*(j%3)/2); y=round((h-96)*(j//3)/2)
        crops.append(tensor(im[y:y+96,x:x+96],96)); cropinfo.append([i,x,y,x+96,y+96])
del det
res['crop_sampling']={'method':'deterministic spatial 96x96 patches (not vehicle-only); up to 9 per frame, first 100','boxes_frame_index_xyxy':cropinfo,'n':len(crops)}
assert len(crops)==100
items=[i for i in load_pairs() if i['split']=='test']; assert len(items)==94
res['test_pairs']=len(items); res['reference_balanced_acc']=.9202
for kind,xs in [('detector',dx),('lamp',crops)]:
    n=names[kind]; fp=Path('models')/(n+'.onnx')
    d=res['models'][kind]={}
    d['fp32']=meta(fp)
    s=session(fp); d['fp32'].update(bench(s,xs))
    if kind=='lamp': d['fp32']['accuracy']=acc(s,items)
    del s
    print(kind,'FP32',d['fp32']['mean_ms'],flush=True)
    for tag,qtype in [('int8',QuantType.QInt8),('uint8',QuantType.QUInt8)]:
        dest=Path('models')/(n+'_'+tag+'.onnx')
        q=d[tag]={'path':str(dest),'weight_type':str(qtype)}
        try:
            quantize_dynamic(str(fp),str(dest),weight_type=qtype)
            q.update(meta(dest)); onnx.checker.check_model(str(dest))
            s=session(dest)
            q.update(bench(s,xs))
            if kind=='lamp': q['accuracy']=acc(s,items)
            q['status']='OK'
            del s
        except Exception as e:
            q['status']='ERROR'; q['error']=str(e)
        print(kind,tag,q.get('status'),q.get('mean_ms'),q.get('error','')[:300],flush=True)
        if q['status']=='OK': break
with out.open('x',encoding='utf-8') as f: json.dump(res,f,ensure_ascii=False,indent=2)
print('SAVED',out,flush=True)

