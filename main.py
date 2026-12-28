
MODE = "FULL"   # CHECK, PILOT, FULL
WORKERS = 2
ENGINE = r'''"""MRC block influence study. Linux / Colab. Fixed protocol, no test fitting."""
import os
os.environ.setdefault("MUJOCO_GL","egl")
os.environ["OPENBLAS_NUM_THREADS"]="1"
import argparse,json,time,sys,hashlib,shutil,multiprocessing as mp
from pathlib import Path
import numpy as np,pandas as pd, scipy,mujoco
from scipy.special import chndtr
from scipy.stats import binomtest
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
MAX_STEP, STEPS, R_OBS, R_GOAL, SIGMA = 0.12, 250, 0.5, 0.30, 0.05
FAULTS = ["nominal", "occlusion", "noise", "false_positive", "latency", "combined",
          "model_mismatch", "ghost", "clustered", "burst"]

METHODS=["KF","PDA","Median","MRC","ArrivalOnly","MotionOnly","BlockMRC","FixedSlow"]
XML="""<mujoco><option timestep=".02" integrator="implicitfast"/>
<visual><global offwidth="2400" offheight="1500"/><headlight ambient=".55 .55 .55"/></visual>
<asset><texture name="tiles" type="2d" builtin="checker" width="512" height="512" rgb1=".79 .84 .87" rgb2=".7 .77 .81"/>
<material name="floor" texture="tiles" texrepeat="8 8" texuniform="false"/></asset>
<worldbody>
<light pos="2 -3 7" dir="0 .3 -1"/>
<geom type="box" size="5 4 .05" pos="3 0 -.05" material="floor" contype="0" conaffinity="0"/>
<body name="robot" pos="0 0 .5"><joint type="slide" axis="1 0 0" name="x"/><joint type="slide" axis="0 1 0" name="y"/>
<geom type="cylinder" size=".25 .5" mass="35" rgba=".03 .31 .77 1"/>
<site type="cylinder" pos="0 0 .51" size=".16 .02" rgba=".2 .8 1 1"/></body>
<body mocap="true"><geom type="cylinder" size=".25 .5" rgba=".82 .19 .08 1"/></body>
<body mocap="true"><geom type="box" size=".2 .2 .5" group="1" rgba=".25 .29 .34 1" contype="0" conaffinity="0"/></body>
<body mocap="true"><geom type="cylinder" size=".25 .5" rgba=".97 .48 .04 1"/></body>
<body mocap="true"><geom type="cylinder" size=".3 .012" rgba=".02 .64 .29 1" contype="0" conaffinity="0"/></body>
</worldbody>
<actuator><velocity joint="x" kv="700"/><velocity joint="y" kv="700"/></actuator></mujoco>"""
MODEL = mujoco.MjModel.from_xml_string(XML)
DATA = mujoco.MjData(MODEL)
RAY_GROUPS = np.array([0, 1, 0, 0, 0, 0], np.uint8)   # rays only see the pillar
RAY_HIT = np.zeros(1, np.int32)


def visible(pos, target):
    ray = np.r_[target - pos, 0.0]
    dist = mujoco.mj_ray(MODEL, DATA, np.r_[pos, .5], ray, RAY_GROUPS, 1, -1, RAY_HIT)
    return dist < 0 or dist > 1


def make_world(seed, fault, level):
    """Pre-samples the world and all noise, so every method sees identical conditions (paired)."""
    g = np.random.default_rng([seed, FAULTS.index(fault), int(level * 100)])
    goal = np.array([6.0, g.uniform(-2, 2)])
    obstacle = goal * g.uniform(.35, .65) + np.array([0, g.uniform(-.4, .4)])
    on = lambda *f: level if fault in (*f, "combined") else 0.0
    occluded = np.zeros((STEPS, 2), bool)
    for i in range(2):                                  # burst occlusions
        t = 0
        while t < STEPS:
            if g.random() < .08 * on("occlusion"):
                d = int(g.integers(5, 30))
                occluded[t:t + d, i] = True
                t += d
            t += 1
    fp = g.random((STEPS, 2)) < .35 * on("false_positive")
    fp_pos = g.uniform([0, -3], [7, 3], (STEPS, 2, 2))
    if fault == "burst":
        for i in range(2):
            for start in range(30,STEPS,45):
                stop=start+round(32*level)
                fp[start:stop,i]=True
                fp_pos[start:stop,i]=[goal,obstacle][i]+g.normal(0,.75,2)+g.normal(0,SIGMA,(stop-start,2))
    if fault == "ghost":                                # persistent false target at a fixed point
        fp = g.random((STEPS, 2)) < .6 * level
        fp_pos = np.broadcast_to(g.uniform([1, -2.5], [6, 2.5], (1, 2, 2)), (STEPS, 2, 2))
    if fault == "clustered":                            # non-uniform outliers around the true object
        fp = g.random((STEPS, 2)) < .5 * level
        fp_pos = np.stack([goal, obstacle]) + g.normal(0, 1.0, (STEPS, 2, 2))
    pillar = goal * g.uniform(.3, .8) + np.array([0, g.choice([-1, 1]) * g.uniform(.6, 1.4)])
    noise = g.normal(0, SIGMA * (1 + 8 * on("noise", "model_mismatch")), (STEPS, 2, 2))
    confidence = g.normal(0, 1, (STEPS, 2))
    # model_mismatch: the noise grows but the filters are still told the nominal deviation
    return dict(goal=goal, obstacle=obstacle, occluded=occluded, pillar=pillar,
                use_pillar=on("occlusion") > 0, noise=noise, fp=fp, fp_pos=fp_pos, confidence=confidence,
                delay=int(round(12 * on("latency"))), sigma=SIGMA * (1 + 8 * on("noise")))


def sense(w, t, poses, vis):
    """Per object: (relative position, confidence, calibrated sigma, timestamp) or None."""
    s = t - w["delay"]
    if s < 0:
        return [None, None]
    out = []
    for i, p in enumerate((w["goal"], w["obstacle"])):
        if w["fp"][s, i]:
            z, c = w["fp_pos"][s, i] - poses[s], .62 + .15 * w["confidence"][s, i]
        elif w["occluded"][s, i] or not vis[s, i]:
            out.append(None)
            continue
        else:
            z, c = p - poses[s] + w["noise"][s, i], .75 + .10 * w["confidence"][s, i]
        out.append((z, c, w["sigma"], s))
    return out


class Kalman:
    """Static-target Kalman filter with chi-square gating and optional adaptive variance."""

    def __init__(self, adaptive=False):
        self.x, self.P, self.adaptive = None, 9.0, adaptive
        self.prev, self.d2, self.rejected = None, [], []

    def variance(self, z, sig):
        R = sig ** 2
        if self.adaptive:        # ||z_k - z_(k-1)||^2 ~ 2 sigma^2 chi2(2), whose median is 1.386
            if self.prev is not None:
                self.d2 = (self.d2 + [np.sum((z - self.prev) ** 2)])[-25:]
            self.prev = z.copy()
            if len(self.d2) >= 5:
                R = max(R, np.median(self.d2) / (2 * 1.386))
        return R

    def update(self, z, sig):
        self.P += 1e-4
        if z is None:
            return
        R = self.variance(z, sig)
        if self.x is None:
            self.x, self.P = z.copy(), R
            return
        if np.sum((z - self.x) ** 2) / (self.P + R) > 9.21:      # 99% gate, 2 dof
            self.rejected = (self.rejected + [z])[-4:]
            # four mutually consistent rejections: the initial belief was wrong
            if len(self.rejected) == 4 and np.std(self.rejected, axis=0).max() < 2 * sig:
                self.x, self.P, self.rejected = np.mean(self.rejected, axis=0), R, []
            return
        K = self.P / (self.P + R)
        self.x = self.x + K * (z - self.x)
        self.P *= (1 - K)
        self.rejected = []


class PDA(Kalman):
    """Probabilistic Data Association, static target, one measurement per step."""
    PD, PG, CLUTTER, GATE = .9, .99, 1 / 42.0, 9.21

    def update(self, z, sig):
        self.P += 1e-4
        if z is None:
            return
        R = self.variance(z, sig)
        if self.x is None:
            self.x, self.P = z.copy(), R
            return
        S = self.P + R
        v = z - self.x
        m = v @ v / S
        if m > self.GATE:                                   # same re-initialisation rule
            self.rejected = (self.rejected + [z])[-4:]
            if len(self.rejected) == 4 and np.std(self.rejected, axis=0).max() < 2 * np.sqrt(R):
                self.x, self.P, self.rejected = np.mean(self.rejected, axis=0), R, []
            return
        self.rejected = []
        L = self.PD * np.exp(-m / 2) / (2 * np.pi * S)
        beta = L / (L + self.CLUTTER * (1 - self.PD * self.PG))
        K = self.P / S
        self.x = self.x + K * beta * v
        self.P = (1 - beta * K) * self.P + beta * (1 - beta) * K ** 2 * (v @ v) / 2


class Mixture:
    """Proposed estimator: EM over a window, Gaussian inliers plus uniform outliers."""
    OUTLIER_DENSITY = 1 / 42.0                              # 7 m x 6 m arena

    def __init__(self):
        self.x, self.P, self.Z = None, 9.0, []

    def update(self, z, sig):
        if z is None:
            return
        self.Z = (self.Z + [z])[-40:]
        Z = np.array(self.Z)
        best = None
        for mu in [np.median(Z, axis=0)] + ([] if self.x is None else [self.x]):
            s2, pin = max(sig ** 2, .04), .7
            for _ in range(6):
                d2 = ((Z - mu) ** 2).sum(1)
                a = pin * np.exp(-d2 / (2 * s2)) / (2 * np.pi * s2)
                total = a + (1 - pin) * self.OUTLIER_DENSITY
                weight = a / total
                n = weight.sum() + 1e-9
                mu = (weight[:, None] * Z).sum(0) / n
                s2 = max(sig ** 2, (weight * ((Z - mu) ** 2).sum(1)).sum() / (2 * n))
                pin = min(.98, max(.2, n / len(Z)))
            d2=((Z-mu)**2).sum(1)
            loglik=np.log(pin*np.exp(-d2/(2*s2))/(2*np.pi*s2)+(1-pin)*self.OUTLIER_DENSITY).sum()
            if best is None or loglik > best[0]:
                best = (loglik, mu, s2 / n, weight)
        _, self.x, self.P, self.resp = best


class Median:
    def __init__(self):
        self.x, self.P, self.Z = None, 9.0, []

    def update(self, z, sig):
        if z is None:
            return
        self.Z = (self.Z + [z])[-40:]
        self.x, self.P = np.median(self.Z, axis=0), sig ** 2 / len(self.Z)


ESTIMATORS = {"bt_kf": Kalman, "bt_kf_adaptive": lambda: Kalman(True), "bt_median": Median,
              "pda": PDA, "pda_adaptive": lambda: PDA(True), "mrc": Mixture,
              "mrc_no_mixture": lambda: Kalman(True), "mrc_no_chance": Mixture, "mrc_no_latency": Mixture}


def steer(pos, goal, obstacle, margin):
    """Potential field with a tangential term, identical for all methods."""
    v = (goal - pos) / (np.linalg.norm(goal - pos) + 1e-9)
    if obstacle is not None:
        d = pos - obstacle
        n = np.linalg.norm(d) + 1e-9
        if n < margin + .6:
            u = d / n
            tg = np.array([-u[1], u[0]])
            if tg @ v < 0:
                tg = -tg
            w = np.clip((margin + .6 - n) / .6, 0, 1)
            v = (1 - w) * v + w * (tg + u * (1.5 if n < margin else .2))
    return v / (np.linalg.norm(v) + 1e-9) * min(MAX_STEP, np.linalg.norm(goal - pos))


def holm(p):
    p = np.asarray(p)
    adjusted, running = np.empty_like(p), 0.0
    for k, i in enumerate(np.argsort(p)):
        running = max(running, min(1, p[i] * (len(p) - k)))
        adjusted[i] = running
    return adjusted


def influence(e):
    # Delete each contiguous block from the final responsibility-weighted mean.
    # Frozen weights make this a sensitivity proxy, not a refitted jackknife.
    if len(e.Z)<8:return .22
    z=np.asarray(e.Z)
    r=e.resp
    b=np.arange(len(z))*4//len(z)
    mass=np.bincount(b,r)
    residual=z-e.x
    shifts=np.array([np.bincount(b,r*d) for d in residual.T])
    return min(.6,float(np.max(np.linalg.norm(shifts,axis=0)/np.maximum(r.sum()-mass,1e-9))))

def frame(path):
    mujoco.mj_forward(MODEL,DATA)
    cam=mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:]=[3,0,.25]
    cam.distance,cam.azimuth,cam.elevation=11,90,-60
    with mujoco.Renderer(MODEL,height=1500,width=2400) as renderer:
        renderer.update_scene(DATA,camera=cam)
        Image.fromarray(renderer.render()).save(path,dpi=(300,300))

def episode(method,w,multi,phase,shot=None):
    mujoco.mj_resetData(MODEL,DATA)
    goal,obs=w['goal'],w['obstacle']
    DATA.mocap_pos[0]=[*obs,.5]
    DATA.mocap_pos[1]=[*(w['pillar'] if w['use_pillar'] else (-20,-20)),.5]
    DATA.mocap_pos[3]=[*goal,.012]
    def moving(t):return np.array([4.9,goal[1]*.8+1.45*np.sin(.058*t+phase)]) if multi else np.array([20.,20.])
    E={'KF':lambda:Kalman(True),'PDA':lambda:PDA(True),'Median':Median}.get(method,Mixture)
    a,b=E(),E()
    poses=np.zeros((STEPS,2))
    vis=np.ones((STEPS,2),bool)
    hit=done=false=False
    length=0.
    clearance=100.
    timings=[]; errors=[]; cover=[]; inf=[]
    path=[]
    for t in range(STEPS):
        DATA.mocap_pos[2]=[*moving(t),.5]
        mujoco.mj_forward(MODEL,DATA)
        p=DATA.qpos[:2].copy()  # snapshot, never a live view of MuJoCo state
        poses[t]=p
        path.append(p.copy())
        if shot and t==22:frame(shot)
        vis[t]=[visible(p,goal),visible(p,obs)]
        det=sense(w,t,poses,vis)
        start=time.perf_counter_ns()
        for e,d in zip((a,b),det):
            e.update(None,0) if d is None else e.update(poses[d[3]]+d[0],d[2])
        u=v=0.
        if method in ('ArrivalOnly','MotionOnly','BlockMRC'):
            u,v=influence(a),influence(b)
        inf.append(max(u,v))
        motion=method in ('BlockMRC','MotionOnly')
        arrival=method in ('BlockMRC','ArrivalOnly')
        if a.x is None:step=np.zeros(2)
        else:
            dist=np.linalg.norm(a.x-p)
            radius=max(0,R_GOAL-(u if arrival else 0))
            prob=chndtr(radius**2/a.P,2,dist**2/a.P)
            done=bool(dist<R_GOAL and prob>=.9)
            margin=.6+min(.5,np.sqrt(5.991*b.P))+(v if motion else 0)
            ob=b.x
            # Shared auxiliary range sensor, noisy current crossing obstacle position.
            if multi:
                extra=moving(t)+w['aux'][t]
                if ob is None or np.linalg.norm(extra-p)<np.linalg.norm(ob-p):
                    ob,margin=extra,.8
            step=steer(p,a.x,ob,margin)
            if motion:step*=max(.35,1/(1+4*max(u,v)))
            if method=='FixedSlow':step*=.75
        timings.append((time.perf_counter_ns()-start)/1e6)
        if a.x is not None:
            err=np.linalg.norm(a.x-goal)
            errors.append(err**2)
            cover.append(err**2<=5.991*a.P)
        if done:
            false=bool(np.linalg.norm(p-goal)>=R_GOAL)
            break
        DATA.ctrl[:]=step/.1
        for j in range(5):
            m=moving(t+j/5)
            DATA.mocap_pos[2]=[*m,.5]
            mujoco.mj_step(MODEL,DATA)
            hit=hit or DATA.ncon>0
            q=DATA.qpos[:2]
            clearance=min(clearance,np.linalg.norm(q-obs)-.5,np.linalg.norm(q-moving(t+(j+1)/5))-.5)
        length+=np.linalg.norm(DATA.qpos[:2]-p)
    if not done:
        path.append(DATA.qpos[:2].copy())
    # Independent vectorized reconstruction, including the last timeout step.
    check=float(np.linalg.norm(np.diff(np.asarray(path),axis=0),axis=1).sum())
    if not np.isfinite(length) or abs(length-check)>1e-8 or length+1e-8<np.linalg.norm(path[-1]-path[0]):
        raise ValueError("Invalid path length")
    if shot:
        pd.DataFrame(path,columns=['x','y']).to_csv(shot.with_suffix('.csv'),index=False)
    return dict(method=method,success=bool(done and not hit and not false),collision=bool(hit),
        false_arrival=false,timeout=not done,seconds=(t+int(not done))*.1,length_m=length,
        clearance_m=clearance,goal_rmse_m=np.sqrt(np.mean(errors)) if errors else None,
        coverage95=np.mean(cover) if cover else None,influence_m=np.mean(inf) if motion or arrival else None,
        p95_ms=np.percentile(timings,95),p99_ms=np.percentile(timings,99))

def world(job):
    f,l,m,k=job
    w=make_world(k,f,l)
    g=np.random.default_rng([k,92,FAULTS.index(f),int(l*100)])
    w['aux']=g.normal(0,.05,(STEPS,2))
    return w,m,g.uniform(0,2*np.pi)

def run(job):
    f,l,m,k=job
    args=world(job)
    return [dict(fault=f,level=l,multi=m,seed=k,**episode(method,*args)) for method in METHODS]

def report(df,out):
    keys=['fault','level','multi','seed']
    metrics=['success','collision','false_arrival','timeout','seconds','length_m','clearance_m','goal_rmse_m','coverage95','p95_ms','p99_ms']
    df.to_csv(out/'episodes.csv',index=False)
    df.groupby(keys[:-1]+['method'])[metrics].mean().to_csv(out/'conditions.csv')
    avg=df.groupby('method')[metrics].mean()
    avg.to_csv(out/'means.csv')
    print(avg.iloc[:,:4].round(3))
    rows=[]
    rng=np.random.default_rng(431)
    for metric in metrics[:4]:
        x=df.pivot(index=keys,columns='method',values=metric).astype(int)
        for method in METHODS:
            if method=='BlockMRC':continue
            d=(x.BlockMRC-x[method]).to_numpy()
            n=sum(d!=0)
            D=d.reshape(-1,df.seed.nunique())
            sim=np.zeros(2000)
            for group in D:sim+=rng.choice(group,(2000,len(group))).mean(1)/len(D)
            lo,hi=np.quantile(sim,[.025,.975])
            rows.append(dict(metric=metric,reference=method,difference=d.mean(),low=lo,high=hi,
                discordant=n,p=binomtest(sum(d>0),n).pvalue if n else 1.))
    tests=pd.DataFrame(rows)
    tests['holm']=holm(tests.p)
    tests.to_csv(out/'paired.csv',index=False)
    fig,ax=plt.subplots(figsize=(9,5))
    avg.loc[METHODS,metrics[:4]].plot.bar(ax=ax,color=['#157769','#b84930','#e6a73d','#526992'])
    ax.set_ylabel('Episode fraction');ax.set_xlabel('');ax.tick_params(axis='x',rotation=30)
    ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1))
    fig.tight_layout()
    for ext in ['pdf','png']:fig.savefig(out/('outcomes.'+ext),dpi=300)
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['CHECK','PILOT','FULL'],default='CHECK')
    ap.add_argument('--root',default='results')
    ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args()
    n,offset={'CHECK':(1,100),'PILOT':(4,1000),'FULL':(120,20000)}[args.mode]
    jobs=[(f,l,m,k) for f in FAULTS for l in ([0.] if f=='nominal' else [.3,.6,.9])
          for m in [False,True] for k in range(offset,offset+n)]
    if args.mode=="CHECK":jobs=[x for x in jobs if x[1] in (0.,.9)]
    code=Path(__file__).read_bytes()
    ver=hashlib.sha256(code+mujoco.__version__.encode()+np.__version__.encode()).hexdigest()[:12]
    out=Path(args.root)/(args.mode+'_'+ver)
    out.mkdir(exist_ok=True,parents=True)
    (out/'MRC.py').write_bytes(code)
    (out/'environment.json').write_text(json.dumps(dict(mode=args.mode,python=sys.version,mujoco=mujoco.__version__,numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,workers=args.workers),indent=2))
    print(out,len(jobs)*len(METHODS),'episodes',flush=True)
    if not (out/'scene.png').exists():
        episode('BlockMRC',*world(('combined',.6,True,77)),shot=out/'scene.png')
    ck=out/'chunks';ck.mkdir(exist_ok=True)
    rows=[];start=time.time();new=0
    with mp.get_context('spawn').Pool(args.workers) as pool:
        for i in range(0,len(jobs),10):
            file=ck/f'{i:05}.json'
            if file.exists():batch=json.loads(file.read_text())
            else:
                batch=pool.map(run,jobs[i:i+10],chunksize=1)
                tmp=file.with_suffix('.tmp')
                tmp.write_text(json.dumps(batch,allow_nan=False))
                tmp.replace(file)
                new+=len(batch)
            rows.extend(r for group in batch for r in group)
            count=len(rows)//len(METHODS)
            eta=f"ETA {(time.time()-start)*(len(jobs)-count)/new/60:.1f} min" if new else "checkpoint"
            print(f"{100*count/len(jobs):.2f}% | {len(rows)}/{len(jobs)*len(METHODS)} episodes | {eta}",flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==len(jobs)*len(METHODS) and not df.duplicated(['fault','level','multi','seed','method']).any()
    if not np.isfinite(df.length_m).all() or (df.length_m<0).any() or (df.loc[df.success,"length_m"]<5.699999).any():
        raise ValueError("Distance audit failed")
    df.groupby("method").length_m.describe().to_csv(out/"distance_audit.csv")
    print("Distance audit OK (metres, 10 Hz)", flush=True)
    report(df,out)
    print(shutil.make_archive(str(out),'zip',out))
if __name__=='__main__':main()
'''
def launch():
    import os,sys,subprocess,tempfile,ctypes,threading,queue,time,importlib.util
    from importlib import metadata
    from pathlib import Path
    colab='google.colab' in sys.modules or 'COLAB_RELEASE_TAG' in os.environ
    if not colab:
        try:colab=importlib.util.find_spec('google.colab') is not None
        except ModuleNotFoundError:pass
    root=Path('results')
    env=os.environ.copy()
    if colab:
        from google.colab import drive
        if not Path('/content/drive/MyDrive').is_dir():
            print('Autorize o Google Drive.',flush=True)
            drive.mount('/content/drive')
        if not Path('/content/drive/MyDrive').is_dir():raise RuntimeError('Drive indisponível')
        root=Path('/content/drive/MyDrive/BlockMRC_Distancia')
        try:ctypes.CDLL('libOSMesa.so.8')
        except OSError:
            print('Instalando OSMesa...',flush=True)
            subprocess.run(['apt-get','update','-qq'],check=True)
            subprocess.run(['apt-get','install','-y','-qq','libosmesa6'],check=True)
            ctypes.CDLL('libOSMesa.so.8')
        env.update(MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa')
    deps={'numpy':'numpy','scipy':'scipy','pandas':'pandas','matplotlib':'matplotlib','PIL':'Pillow','OpenGL':'PyOpenGL'}
    pkgs=[v for k,v in deps.items() if importlib.util.find_spec(k) is None]
    try:version=metadata.version('mujoco')
    except metadata.PackageNotFoundError:version=None
    if version!='4.2.0':pkgs.append('mujoco==4.2.0')
    if pkgs:
        print('Instalando',*pkgs,flush=True)
        subprocess.run([sys.executable,'-m','pip','install','-q',*pkgs],check=True)
    print('Modo',MODE,'| Saída',root,flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        script=Path(tmp)/'MRC.py'
        script.write_bytes(ENGINE.encode())
        proc=subprocess.Popen([sys.executable,'-u',str(script),'--mode',MODE,'--workers',str(WORKERS),'--root',str(root)],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        lines=queue.Queue()
        def read():
            try:
                for line in proc.stdout:lines.put(line.rstrip())
            finally:lines.put(None)
        threading.Thread(target=read,daemon=True).start()
        last=time.monotonic()
        try:
            while True:
                try:line=lines.get(timeout=15)
                except queue.Empty:
                    print(f'Aguardando atualização há {int(time.monotonic()-last)} s',flush=True)
                    continue
                if line is None:break
                last=time.monotonic()
                print(line,flush=True)
            if proc.wait():raise RuntimeError('Erro na simulação. Confira o log acima.')
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
if __name__=='__main__':launch()
