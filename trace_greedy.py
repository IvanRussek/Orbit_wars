import sys, warnings, math, os, importlib.util; warnings.filterwarnings("ignore")
os.chdir("/home/max/kaggle/orbit-wars"); sys.path.insert(0,".")
import contextlib, io
with contextlib.redirect_stderr(io.StringIO()):
    from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed":1000}, debug=False)
from kaggle_environments.envs.orbit_wars.orbit_wars import starter_agent
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.agent
which = sys.argv[1] if len(sys.argv)>1 else "v3"
me_agent = load(f"agents/greedy_{which}.py", f"g{which}")
env.reset(2)
def tot(obs,me): return sum(p[5] for p in obs["planets"] if p[1]==me)+sum(f[6] for f in obs["fleets"] if f[1]==me)
def pc(obs,me): return sum(1 for p in obs["planets"] if p[1]==me)
for t in range(0,160):
    o0=env.state[0].observation; o1=env.state[1].observation
    mv0=me_agent(o0, env.configuration); mv1=starter_agent(o1)
    if t<8 or t%25==0:
        print(f"t={t:3d} me:ships={tot(o0,0):5d} pl={pc(o0,0)} fl={sum(1 for f in o0['fleets'] if f[1]==0)} launch={len(mv0)} sent={sum(m[2] for m in mv0)} | opp:ships={tot(o0,1):5d} pl={pc(o0,1)}")
    if env.done: break
    env.step([mv0,mv1])
o=env.state[0].observation
print(f"[{which}] FINAL: me",tot(o,0),"opp",tot(o,1),"| pl",pc(o,0),"/",pc(o,1),"| done@",t)
