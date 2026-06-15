import sys, warnings, math, os, importlib.util; warnings.filterwarnings("ignore")
os.chdir("/home/max/kaggle/orbit-wars"); sys.path.insert(0,".")
import contextlib, io
with contextlib.redirect_stderr(io.StringIO()):
    from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed":1000}, debug=False)
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m.agent
which = sys.argv[1] if len(sys.argv)>1 else "v3"
opp_path = sys.argv[2] if len(sys.argv)>2 else "opponents/safar1_lb-score-1101.py"
me_agent = load(f"agents/greedy_{which}.py", f"g{which}")
opp_agent = load(opp_path, "opp")
env.reset(2)
def tot(obs,me): return sum(p[5] for p in obs["planets"] if p[1]==me)+sum(f[6] for f in obs["fleets"] if f[1]==me)
def pc(obs,me): return sum(1 for p in obs["planets"] if p[1]==me)
def fl(obs,me): return sum(1 for f in obs["fleets"] if f[1]==me)
for t in range(0,200):
    o0=env.state[0].observation; o1=env.state[1].observation
    mv0=me_agent(o0, env.configuration); mv1=opp_agent(o1, env.configuration)
    if t in (0,3,6,10,15,25,40,60,90,130,180):
        print(f"t={t:3d} ME:sh={tot(o0,0):5d} pl={pc(o0,0):2d} fl={fl(o0,0):2d} launch={len(mv0)} sent={sum(m[2] for m in mv0)} | OPP:sh={tot(o0,1):5d} pl={pc(o0,1):2d} fl={fl(o0,1):2d} oppLaunch={len(mv1) if mv1 else 0}")
    if env.done: break
    env.step([mv0,mv1])
o=env.state[0].observation
print(f"FINAL: me",tot(o,0),"opp",tot(o,1),"| pl",pc(o,0),"/",pc(o,1),"| @t",t)
