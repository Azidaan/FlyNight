"""R44. Public namespace after a verified return, before the first release of a new key.
Own M1R7 inference only. The ordered brightness tests are the exact R31/R33 comparisons.
No file, dataset metadata, clip, address, label or future observation is queried here.
"""
import numpy as np,cv2
from collections import Counter,defaultdict,deque
from types import SimpleNamespace
from flyvis_m1 import M1R7,rows,M
p=M.Settings()
a,b=np.triu_indices(16,1)
def code(arr):
    t=np.asarray(arr,dtype=float).reshape(16,-1);assert np.isfinite(t).all()
    return np.sign(t[a]-t[b])
def orient(x,mode):
    q=x.reshape(4,4,-1)
    if mode=='x':q=q[:,::-1]
    if mode=='y':q=q[::-1]
    if mode=='z':q=np.roll(q,(2,2),axis=(0,1))
    return q.reshape(16,-1)
def features(left,right):
    prev=code(left)
    return [float((prev*code(orient(right,m))).mean()) for m in ('same','x','y')]
def reasons(r,comp):
    if min(z[0] for z in r)<.50:return 'order'
    if any(z[0]<=max(z[1:]) for z in r):return 'mirror'
    if any(z[0]<=t[i][0] for t in comp for i,z in enumerate(r)):return 'rival'
    return 'pass'
def pool(val,s,bins):
    assert bins.min()>0 and len(s)==len(val)
    out=np.zeros((16,val.shape[1]),float)
    np.add.at(out,s,val)
    return out/bins[:,None]
def sector(g,rect,mode):
    x0,y0,x1,y1=map(float,rect)
    a=x0+.1*(x1-x0);b=y0+.1*(y1-y0)
    w=.8*(x1-x0);h=.8*(y1-y0)
    assert w>0 and h>0
    if mode=='Y':
        x=np.arange(max(0,int(np.floor(x0))),min(1280,int(np.ceil(x1))),dtype=int)
        y=np.arange(max(0,int(np.floor(y0))),min(720,int(np.ceil(y1))),dtype=int)
        x=x[(x+.5>=a)&(x+.5<a+w)]
        y=y[(y+.5>=b)&(y+.5<b+h)]
        i,j=np.meshgrid(x,y);i=i.ravel();j=j.ravel()
        u=i+.5;v=j+.5;ix=j*1280+i
    else:
        raise ValueError('Use the prescribed incident brightness image')
    x=np.floor(4*(u-a)/w).astype(int);y=np.floor(4*(v-b)/h).astype(int)
    assert np.all((0<=x)&(x<4)&(0<=y)&(y<4))
    s=y*4+x
    bins=np.bincount(s,minlength=16)
    return ix,s,bins
def test_background(x,y,z):
    valid=~(x['mask']|y['mask']|z['mask'])
    u,v,w=[a['rgb'].astype(float).mean(2) for a in (x,y,z)]
    cols=[[],[]]
    for i in range(4):
        for j in range(4):
            a=np.s_[45*i:45*(i+1),80*j:80*(j+1)]
            take=valid[a]
            if take.sum()<100:continue
            t0,t1,t2=[m[a][take] for m in (u,v,w)]
            cols[(i+j)%2].append([i,j,int(take.sum()),*map(float,(np.median(t1-t0),np.median(t2-t0),np.median(t2-t1)))])
    if min(map(len,cols))<2:return dict(ok=False,why='few',groups=cols)
    pairs=[np.median(np.array(t)[:,3:],axis=0).tolist() for t in cols]
    ok=pairs[0][0]*pairs[1][0]>0 and all(a*c<0 and abs(b)<abs(a) for a,b,c in pairs)
    return dict(ok=ok,why='signed' if ok else 'not_recovered',shifts=pairs,groups=cols)
def patch(frame,q):
    ix,sec,h=sector(None,q[4:8],'Y')
    if min(h)<=0:return None
    return pool(frame['gray'][ix],sec,h)
def contrast(c,frames,U,V,key,wrong):
    first=next(y for y in c.owner[U] if y[1]==key)
    last=next(y for y in c.owner[V] if y[1]==key)
    assert first[2]==last[2] and c.t[U]<c.t[V]<c.t[U]+.5
    prev=[q for q in c.owner[U] if q[2]==first[2]];now=[q for q in c.owner[V] if q[2]==first[2]]
    def read0(q):return patch(frames[U],q)
    def read1(q):
        grid=patch(frames[V],q)
        return orient(grid,'z') if grid is not None and wrong else grid
    left=[read0(q) for q in prev];right=[read1(q) for q in now]
    if any(z is None for z in left+right):return dict(reason='no_support')
    l=left[prev.index(first)];r=right[now.index(last)]
    evidence=features(l,r)
    opponents=[[U,q[1],q[0],features(x,r)[0]] for q,x in zip(prev,left) if q[1]!=key]
    opponents.extend([[V,q[1],q[0],features(l,x)[0]] for q,x in zip(now,right) if q[1]!=key])
    why='order' if evidence[0]<.50 else 'mirror' if max(evidence[1:])>=evidence[0] else 'rival' if any(z[3]>=evidence[0] for z in opponents) else 'pass'
    return dict(reason=why,primary=evidence,other=opponents,raw=[first[0],last[0]])
def record(f,t,img,obs,offers):
    assert img.shape==(720,1280,3) and img.dtype==np.uint8
    z={q.raw:q for q in obs}
    valid=[d for d in obs if d.confidence>=p.observation_confidence]
    plane=np.zeros((720,1280),bool)
    for d in valid:
        x,y,r,s=map(round,d.box)
        plane[max(0,y):s,max(0,x):r]=True
    pack=dict(rgb=img[::4,::4].copy(),mask=plane[::4,::4].copy(),gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY).reshape(-1,1))
    people={q[1]:q for q in offers};assert len(people)==len(offers)
    patches={};clean=set();dets={}
    for k,q in people.items():
        d=z[q[0]]
        assert tuple(q[4:8])==tuple(d.box) and q[2]==d.category and q[3]==d.confidence
        desc=M.descriptor(img,d.box)
        if d.confidence>=p.birth_confidence and desc is not None and not any(u.raw!=d.raw and M.iou(d.box,u.box)>=.30 for u in valid):
            clean.add(k)
        patches[k]=desc;dets[k]=d
    return SimpleNamespace(f=f,t=t,obs=offers,people=people,patches=patches,clean=clean,dets=dets,pack=pack,trial=[],counts=Counter())
def potential(before,hist,records,old,new):
    """R19's scene candidates, R31's two exposures and the same row/column rival test."""
    t=new.t;keys=sorted(k for k,o in before.items() if t-o.last_seen<=p.lost_timeout)
    young=list(new.people);matrix=np.full((len(keys),len(young)),np.inf)
    links={};count=new.counts;result=[]
    for i,k in enumerate(keys):
        x=before[k]
        for j,h in enumerate(young):
            now=new.dets[h];price=M.geometry(x,now,t)
            if price is None:continue
            d=M.appearance_distance(x.appearance,new.patches[h])
            if d is not None:matrix[i,j]=d
            links[k,h]=i,j,price+.30*(d or 0.)
    count['edges']=len(links)
    cache={}
    def part(fi,k):
        if (fi,k) not in cache:
            fr=records.get(fi)
            cache[fi,k]=patch(fr.pack,fr.people[k]) if fr is not None else None
        return cache[fi,k]
    for (k,h),(i,j,cost) in links.items():
        if h in before or k in new.people or k not in old.people:continue
        z=new.dets[h];key=before[k];lag=new.t-key.last_seen
        if not p.age_without_appearance<lag<=p.lost_timeout:continue
        assert key.last_seen==old.t and hist[k][-1]==old.f
        count['free']+=1
        predecessor=records[old.f-1] if old.f>0 and old.f-1 in records else None
        if M.unique_appearance(matrix,i,j,p):count['admitted']+=1;continue
        if cost>=p.miss_cost:count['cost']+=1;continue
        if predecessor is None or k not in predecessor.people or old.t-predecessor.t>p.age_without_appearance:
            count['discontinuous']+=1;continue
        if min(z.confidence,old.people[k][3],predecessor.people[k][3])<p.birth_confidence:
            count['weak']+=1;continue
        earlier=M.appearance_distance(old.patches[k],predecessor.patches[k])
        if earlier is None or earlier>p.appearance_limit:count['unstable']+=1;continue
        active=[(a,b) for a,b in links if a==k or b==h];ranking={}
        for a,b in active:
            if len(hist[a])!=2:break
            u=part(new.f,b);prior=[part(g,a) for g in reversed(hist[a])]
            if u is None or any(z0 is None for z0 in prior):break
            ranking[a,b]=[features(prev,u) for prev in prior]
        if len(ranking)!=len(active):count['missing_detail']+=1;continue
        primary=ranking.pop((k,h));why=reasons(primary,ranking.values())
        count['Y_'+why]+=1
        if why=='pass':
            result.append(dict(prev=old.f,f=new.f,old=k,new=h,raw=z.raw,price=cost,order=primary,competitors=len(ranking)))
    return result
def witness(frame,records,k,dr,blocked=None):
    if k not in frame.clean:return 'untrusted',frame
    q=frame
    while q.f+dr in records:
        r=records[q.f+dr];dt=abs(r.t-frame.t)
        if dt>p.age_without_appearance:break
        q=r
        if blocked is not None and blocked in q.people:return 'revived',q
        if k not in q.people:return 'miss',q
        if k in q.clean and dt>=.5*p.age_without_appearance:
            val=M.appearance_distance(frame.patches[k],q.patches[k])
            return ('eligible' if val is not None and val<=p.appearance_limit else 'own_colour'),q
    return 'short',q
def confirm(u,records):
    out=[]
    n=Counter(r['old'] for r in u.trial);m=Counter(r['new'] for r in u.trial)
    for offer in u.trial:
        i,k,h=offer['prev'],offer['old'],offer['new'];t=records[i]
        left,b=witness(t,records,k,-1)
        right,v=witness(u,records,h,1,k)
        why='conflict' if n[k]!=1 or m[h]!=1 else 'past_'+left if left!='eligible' else 'new_'+right if right!='eligible' else 'normal'
        info=dict(**offer,start=u.t,low=b.f,reached=v.f,when=v.t,due=u.t+.50,reason=why,C=False,F=False,Z=False)
        if why=='new_own_colour':
            assert u.t<v.t<=u.t+.30+1e-10 and v.t<u.t+.50
            ref=test_background(t.pack,u.pack,v.pack)
            r0={u.f:u,v.f:v}
            ctx=SimpleNamespace(t={i:a.t for i,a in r0.items()},owner={i:a.obs for i,a in r0.items()})
            frames={u.f:u.pack,v.f:v.pack}
            ranks={a:contrast(ctx,frames,u.f,v.f,h,a=='Z') for a in 'CZ'}
            info.update(F=ref['ok'],C=bool(ref['ok'] and ranks['C']['reason']=='pass'),Z=bool(ref['ok'] and ranks['Z']['reason']=='pass'),
                  detail=ranks,background=ref)
        out.append(info)
    return out
class Namespace:
    def __init__(self):
        self.map={};self.seen=set();self.frozen=set();self.actions=[];self.returned=[]
    def issue(self,u,proposals,pending):
        # This mapping is installed once at the first release of a newly created key.
        # Previously issued rows are immutable. Any later return of a retired branch is a failure.
        for k in u.people:
            if k in self.frozen:self.returned.append([u.f,k,u.people[k][0]])
        allowed=[q for q in proposals if q['C']]
        new_count=Counter(q['new'] for q in allowed);old_count=Counter(q['old'] for q in allowed)
        for q in allowed:
            k=q['old'];h=q['new'];f=u.f
            assert q['f']==f and q['due']==u.t+.50 and u.people[h][0]==q['raw']
            if q['when']>q['due']:q['veto']='late';continue
            if new_count[h]!=1 or old_count[k]!=1:q['veto']='multiple';continue
            if k not in self.seen or h in self.seen or k in self.map or h in self.map:q['veto']='namespace';continue
            if k in u.people or any(k in r.people for r in pending):q['veto']='busy';continue
            assert not any(q['due']<r.t for r in pending)
            self.map[h]=k;self.map[k]=h;self.frozen.add(k)
            self.actions.append([f,k,h,q['raw'],q['when'],q['due']])
            q['granted']=True
        self.seen.update(u.people)
        tokens=[]
        for row in u.obs:
            k=row[1];token=self.map.get(k,k)
            tokens.append([row[0],token,*row[2:8],token])
        assert len({q[1] for q in tokens})==len(tokens)
        return tokens
class Pending:
    """Expose outputs through the same nominal 0.50 s source-time clock for A and C."""
    def __init__(self,enabled=True):
        self.ns=Namespace();self.enabled=enabled;self.cuts=[];self.trials=[];self.log=[]
        self.packets=deque();self.recent={};self.hist=defaultdict(lambda:deque(maxlen=2))
        self.last=None;self.cut=None;self.n=0;self.issued=0
    def _close(self):
        u=self.packets.popleft();assert self.issued==u.f;self.issued+=1
        assert all(u.t<=x.t<=u.t+.50 for x in self.packets)
        ops=confirm(u,self.recent) if u.trial else []
        self.trials.extend(ops)
        a=self.ns.issue(u,ops if self.enabled else [],self.packets)
        value=dict(frame=u.f,time=u.t,due=u.t+.50,through=self.last.t,raw=u.obs,output=a)
        assert self.last.t<=u.t+.50
        return value
    def timers(self,seconds,prior=False):
        while self.packets:
            deadline=self.packets[0].t+.50
            if deadline>seconds or prior and deadline==seconds:break
            yield self._close()
    def push(self,image,seconds,detections,proposed,previous):
        f=self.n;self.n+=1
        assert self.last is None or seconds>self.last.t
        yield from self.timers(seconds,True)
        cur=record(f,seconds,image,detections,proposed)
        while self.recent and seconds-self.recent[next(iter(self.recent))].t>3.0:
            del self.recent[next(iter(self.recent))]
        self.recent[f]=cur
        if self.last is not None:
            dt=seconds-self.last.t
            if dt>p.age_without_appearance:self.cut=None
            if p.age_without_appearance<dt<=p.lost_timeout:
                self.cuts.append([f,dt,len(self.last.people),len(cur.people)])
                self.cut=self.last if len(self.last.people)>=2 and not cur.people else None
            if self.cut is not None:
                old=self.cut
                if seconds-self.recent[old.f+1].t>.30:
                    self.cut=None
                elif cur.people:
                    self.cut=None
                    cur.trial=potential(previous,self.hist,self.recent,old,cur)
                    self.log.append(dict(gap=old.f+1,f=f,previous=old.f,t=seconds,events=cur.counts))
        for k in cur.people:self.hist[k].append(f)
        self.packets.append(cur);self.last=cur
        yield from self.timers(seconds)
    def finish(self):
        while self.packets:yield self._close()
        assert self.n==self.issued
class M1R44:
    def __init__(self,agent,enabled=True):
        self.agent=agent;self.buffer=Pending(enabled)
    @classmethod
    def active(cls,out,enabled=True):return cls(M1R7.active(out),enabled)
    @classmethod
    def without_core(cls,enabled=True):return cls(M1R7.without_core(),enabled)
    def step(self,image,seconds,detections,debug=False):
        released=list(self.buffer.timers(seconds,True))
        before=self.agent.owner.slot.copy()
        event=self.agent.step(image,seconds,detections,debug)
        released.extend(self.buffer.push(image,seconds,detections,rows(event),before))
        return (released,event) if debug else released
    def tick(self,seconds):return list(self.buffer.timers(seconds))
    def finish(self):return list(self.buffer.finish())
