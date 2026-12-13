"""FlyVis v2 M1, isolated R7 candidate. No labelling, dataset loader or forecast of future frames.

Use M1R7.active(out) in the guarded project process for the pinned CPU FrozenEye.
Use M1R7.without_core() with identical BGR frames and detector rows for the matched ablation.
M1R7(vision) accepts a verified, live, stateful eye or a clock-checked FieldBank.
Start a new sequence with reset(). One call to step per source frame.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict,replace
import hashlib
import math
from math import isfinite
import json
from pathlib import Path
import cv2
import numpy as np
from importlib import util
import sys

def hashb(value):
    return hashlib.sha256(value).hexdigest()

def resource(name,signature):
    path=Path(__file__).resolve().parent/name
    if path.resolve(strict=True)!=path or hashb(path.read_bytes())!=signature:
        raise ValueError(f"R7 resource mismatch: {name}")
    return path

def proposal_module():
    src=resource("r7_native.py","74068018561854f04e231896caf96844e43832e5c42617924bfe5aaf27b0a282")
    spec=util.spec_from_file_location("r7_native",src)
    mod=util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod

M=proposal_module()
Detection=M.Detection
model=json.loads(resource("r7_pair.json","f7eb17dfeb87873be7585151e543559e39a7cda76dca9d91410b38bd22638366").read_bytes())

def rows(event):
    return [[q['raw'],q['id'],q['class_id'],q['confidence'],*q['box'],q['id']] for q in event['published']]


def rect(a):
    return (a[0]+a[2])*.5,(a[1]+a[3])*.5,a[2]-a[0],a[3]-a[1]
def feat(a,b,past):
    x,y,w,h=rect(a);u,v,s,t=rect(b)
    dx=abs(x-u)/max(1,.5*(w+s));dy=abs(y-v)/max(1,.5*(h+t))
    gap=math.hypot(dx,dy)
    rw=abs(math.log(w/s));rh=abs(math.log(h/t))
    ov=M.iou(a,b);inside=ov*(w*h+s*t)/(1+ov)/min(w*h,s*t)
    props=[ov,inside,gap,dx,dy,rw,rh,rw+rh,max(dx,dy),min(dx,dy),max(rw,rh),abs(rw-rh),
           abs(a[4]-b[4]),a[4],b[4],min(a[4],b[4]),max(a[4],b[4]),np.log1p(32*gap),np.log1p(16*(rw+rh))]
    for older in past:
        # Max single predecessor support vs two disjoint predecessors.
        xy=[(M.iou(q,a),M.iou(q,b)) for q in older if q[5]==a[5] and q[4]>=.1]
        xy=[(r,z) for r,z in xy if r>0 or z>0]
        sa=max([i for i,j in xy],default=0.)
        sb=max([j for i,j in xy],default=0.)
        both=max([min(i,j) for i,j in xy],default=0.)
        two=max([min(q[0],z[1]) for i,q in enumerate(xy) for j,z in enumerate(xy) if i!=j],default=0.)
        props.extend((sa,sb,both,two,both-two,both-min(sa,sb)))
    return np.asarray(props,dtype=float)
def predict(x,model):
    return float(1./(1+np.exp(-np.clip(np.dot((x-model['mean'])/model['scale'],model['w'])+model['b'],-60,60))))
def past_input(data,ends,f):
    return [data[ends[f-d]:ends[f-d+1]] if f>=d else () for d in (1,3)]

def quality(c,f,proposals):
    old=past_input(c.data,c.ends,f)
    q={}
    for item in proposals:
        k=item[0];a=c.data[k];level=0.
        for z in proposals:
            m=z[0];b=c.data[m]
            if m==k or a[5]!=b[5] or (b[4],-m)<=(a[4],-k) or M.iou(a,b)<=0:continue
            level=max(level,predict(feat(a,b,old),model))
        q[k]=max(np.finfo(float).eps,1-level)
    return q
def equal_boxes(y,z):
    return [[d[0],*d[2:8]] for d in y]==[[d[0],*d[2:8]] for d in z]

class IdentityMemory:
    """Stateful one-to-one matching. A missed identity gets its own rejection column."""
    def __init__(self):
        self.slot={};self.ind={};self.last_time=None;self.next=1
        self.config=M.Settings();self.settings=self.config
        self.enabled=True;self.acc={};self.single={};self.cnt=Counter()
    def memory(self):
        return dict(time=self.last_time,next=self.next,objects={k:asdict(m) for k,m in self.slot.items()},weights=self.ind)
    def step(self,c,f,offers,obs,feat,eye=None,debug=False):
        before=self.slot.copy();t=c.t[f];rho=self.config.age_without_appearance
        self.ind=dict(self.acc if self.enabled else self.single)
        y,log=self.assign(c,f,offers,obs,feat,eye,debug)
        old=self.acc;cur=self.single
        self.acc={};self.single={}
        for k,w in self.slot.items():
            if k not in before:history=last=self.ind[k]
            elif w.last_seen!=t:history=old[k];last=cur[k]
            else:
                beta=math.exp(-(t-before[k].last_seen)/rho)
                last=self.ind[k];history=beta*old[k]+(1-beta)*last
            self.acc[k]=history;self.single[k]=last
        self.ind=dict(self.acc if self.enabled else self.single)
        return y,log
    def assign(self,c,f,offers,obs,feat,eye=None,debug=False):
        t=c.t[f];p=self.config;previous=self.last_time
        assert previous is None or previous<t
        self.last_time=t
        for k in list(self.slot):
            if t-self.slot[k].last_seen>p.lost_timeout:del self.slot[k];del self.ind[k]
        eligible={d.raw:d for d in obs if d.confidence>=p.observation_confidence}
        a=[self.slot[k] for k in sorted(self.slot)]
        b=[eligible[r[0]] for r in offers]
        qual=quality(c,f,offers)
        candidate=list(eligible.values())
        active=tuple(z.box for z in candidate)
        n,m=len(a),len(b)
        cost=np.full((n,m+n),np.inf);dist=np.full((n,m),np.inf)
        g={};meta=[];vlog=[]
        for i,x in enumerate(a):
            cost[i,m+i]=0.
            for j,d in enumerate(b):
                r=M.geometry(x,d,t)
                if r is not None:
                    g[i,j]=r;delta=M.appearance_distance(x.appearance,feat[d.raw])
                    if delta is not None:dist[i,j]=delta
        for (i,j),base in g.items():
            x=a[i];d=b[j];lag=t-x.last_seen
            if lag>p.age_without_appearance and not M.unique_appearance(dist,i,j,p):continue
            price=base+(.30*dist[i,j] if isfinite(dist[i,j]) else 0.)
            if eye is not None and eye.snapshot is not None and x.last_seen==previous:
                mv=eye.region(eye.snapshot,x.box,d.box,active)
                corr,why=M.motion_term(mv,x.box,d.box,p.visual_weight)
                self.cnt[why]+=1
                if corr:vlog.append([x.number,d.raw,corr]);self.cnt['nonzero']+=1
                price=max(0.,price+corr)
            pnow=qual[d.raw]
            if self.enabled:
                use=self.acc[x.number]*pnow+(1-pnow)*self.single[x.number]
            else:use=self.single[x.number]
            support=use*pnow
            cost[i,j]=support*(price-p.miss_cost)
            if debug:meta.append([x.number,d.raw,price,float(support),float(cost[i,j]),x.phase,x.hits])
        ii,jj=M.linear_sum_assignment(cost)
        won={int(j):a[i] for i,j in zip(ii,jj) if j<m}
        assert len(won)==sum(j<m for j in jj)
        for i,j in zip(ii,jj):
            if j>=m:self.slot[a[i].number]=replace(a[i],phase='lost')
        result=[];changed=[]
        for j,(proposal,d) in enumerate(zip(offers,b,strict=True)):
            match=won.get(j)
            patch=M.M1._reliable_descriptor(self,d,candidate,feat[d.raw])
            if match is None:
                k=self.next;self.next+=1
                y=M.ObjectMemory(k,d.category,d.box,t,1,'visible',patch)
            else:
                k=match.number;y=replace(match,box=d.box,last_seen=t,hits=match.hits+1,phase='visible')
                if patch is not None and (match.appearance is None or match.phase!='lost' and M.appearance_distance(match.appearance,patch)<=p.appearance_limit):
                    y=replace(y,appearance=patch)
            self.slot[k]=y;self.ind[k]=qual[d.raw]
            result.append([d.raw,k,d.category,d.confidence,*d.box,k])
            if debug:changed.append([proposal[1],d.raw,k,float(qual[d.raw]),match is None])
        assert equal_boxes(offers,result) and len(set(x[1] for x in result))==len(result)
        if vlog:
            active_pub={(q[1],q[0]) for q in result}
            self.cnt['chosen']+=sum((k,r) in active_pub for k,r,value in vlog)
        return result,dict(offered=meta,bind=changed,corrections=vlog)

class Window:
    def __init__(self):
        self.count=0;self.ends={0:0};self.t={};self.data=self;self.arr={}
    def append(self,t,observations):
        f=self.count
        assert not f or t>self.t[f-1]
        self.t[f]=t
        if f>=10:
            for k in range(self.ends[f-10],self.ends[f-9]):del self.arr[k]
            del self.t[f-10];del self.ends[f-10]
        base=self.ends[f];to_internal={};back={}
        for k,d in enumerate(sorted(observations,key=lambda x:x.raw),base):
            assert d.raw not in to_internal
            self.arr[k]=np.array([*d.box,d.confidence,d.category],dtype=np.float64)
            to_internal[d.raw]=k;back[k]=d.raw
        self.ends[f+1]=base+len(observations);self.count+=1
        return f,to_internal,back
    def __getitem__(self,key):
        if isinstance(key,slice):
            assert key.step is None and key.start in self.ends.values() and key.stop in self.ends.values()
            return tuple(self.arr[i] for i in range(key.start,key.stop))
        return self.arr[key]
class ObservedEye:
    def __init__(self,model,append_clock=False):
        self.model=model;self.append_clock=append_clock;self.origin=model.origin
    def reset(self):
        self.snapshot=None
        self.model.reset()
        if self.append_clock:self.model.stamps=[]
    def advance(self,frame,t,boxes):
        if self.append_clock:
            gray=cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(1920,1080),interpolation=cv2.INTER_LINEAR)
            self.model.stamps.append(dict(timestamp=t,gray_sha=hashb(gray.tobytes())))
        self.snapshot=self.model.advance(frame,t,boxes)
        return self.snapshot
    def region(self,snapshot,prior,current,active):
        assert snapshot is self.snapshot
        return self.model.region(snapshot,prior,current,active)

class M1R7:
    """Causal R7 owner. Numeric detector keys are remapped locally at each step."""
    def __init__(self,vision,*,append_clock=False):
        self.eye=ObservedEye(vision,append_clock) if vision is not None else None
        self.reset()
    @classmethod
    def active(cls,out):
        from sealed_eye import ready
        return cls(ready(out),append_clock=True)
    @classmethod
    def without_core(cls):
        return cls(None)
    def reset(self):
        self.native=M.M1(vision=self.eye)
        self.owner=IdentityMemory()
        self.window=Window()
    def step(self,image,seconds,detections,debug=False):
        if not isinstance(detections,(list,tuple)):
            raise TypeError("Materialize detections for the current frame only")
        # M1 native objects are geometric hypotheses; only this method issues public identities.
        event=self.native.step(image,seconds,detections)
        f,forward,back=self.window.append(seconds,detections)
        proposed=rows(event)
        d=[M.Detection(forward[z.raw],z.box,z.confidence,z.category) for z in detections]
        offers=[[forward[x[0]],*x[1:]] for x in proposed]
        patch={r[0]:M.descriptor(image,tuple(r[4:8])) for r in offers}
        claimed,log=self.owner.step(self.window,f,offers,d,patch,eye=self.eye,debug=debug)
        tokens=[]
        for row in claimed:
            entry=dict(raw=back[row[0]],id=row[1],class_id=row[2],confidence=row[3],box=tuple(row[4:8]))
            tokens.append(entry)
        result=dict(time=seconds,frame=f,published=tokens,field=event['field'],origin=event['origin'])
        if debug:result.update(proposals=event,identity_log=log,raw_map=back)
        return result
