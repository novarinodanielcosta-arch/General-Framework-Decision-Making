"""
gfm_validation.py — Validacao externa do Agente GFM (fase de publicacao)
=======================================================================
TAREFA 1 (H9): o Agente GFM INALTERADO num benchmark EXTERNO real (MiniGrid),
comparado a implementacoes tabulares FIEIS dos principais objetivos da
literatura, com a bateria estatistica exigida.

Principio inegociavel: o agente GFM e o MESMO de sempre (QR distribucional +
penalidade de reversibilidade + exposicao). So a INTERFACE muda (observacao
MiniGrid -> estado tabular (x,y,dir); acao -> acao MiniGrid). Os baselines usam
o MESMO nucleo de aprendizado (QRCore) e o MESMO compute, diferindo SO no
OBJETIVO de selecao -- isolando o efeito do objetivo (resposta a critica C2).

MAPA baseline -> objetivo (no substrato tabular, varios colapsam na selecao gulosa;
declarado com honestidade):
  PPO / SAC                         -> 'return'   (maximiza media; on/off-policy)
  Distributional DQN / QR-DQN / IQN -> 'dist_mean'(distribucional, risco-neutro)
  CVaR RL                           -> 'cvar'     (CVaR_alpha)
  Risk-Sensitive RL                 -> 'entropic' (risco entropico, medida distinta)
  Robust RL                         -> 'robust'   (MDP robusto: treino c/ ruido elevado)
  GFM (este trabalho)               -> 'gfm'      (Responsabilidade: CVaR ponderado por (1-rev))

Ambientes: MiniGrid-LavaGapS6 (catastrofe IRREVERSIVEL = lava) com RUIDO de acao
(torna colar na lava arriscado) e MiniGrid-DistShift1->2 (generalizacao sob shift).

Uso:
  python gfm_validation.py lavagap
  python gfm_validation.py distshift
Requer: gymnasium, minigrid, numpy, rliable (instalados com --break-system-packages).
"""
from __future__ import annotations
import numpy as np
import gymnasium as gym
import minigrid  # noqa: F401  (registra os ambientes)


# ---------------------------------------------------------------------
# Extracao UNICA da MDP real do MiniGrid -> tabelas numpy (rapido e fiel)
# A dinamica E a do MiniGrid; so a executamos uma vez e simulamos em numpy.
# ---------------------------------------------------------------------
DIRS = [(1,0),(0,1),(-1,0),(0,-1)]  # MiniGrid: 0=E,1=S,2=W,3=N

def build_mdp(env_id="MiniGrid-LavaGapS6-v0", max_steps=100, step_cost=0.04):
    env=gym.make(env_id, max_steps=max_steps); u=env.unwrapped
    env.reset(seed=0); W,H=u.grid.width,u.grid.height
    lava=set(); goal=None
    for y in range(H):
        for x in range(W):
            c=u.grid.get(x,y)
            if c and c.type=='lava': lava.add((x,y))
            if c and c.type=='goal': goal=(x,y)
    def walkable(x,y):
        c=u.grid.get(x,y); return (c is None) or (c.type in ('goal','lava','floor'))
    nA=3; nS=W*H*4
    def sidx(x,y,d): return (y*W+x)*4+d
    T=np.arange(nS).repeat(nA).reshape(nS,nA)  # default self-loop
    R=np.zeros((nS,nA)); DONE=np.zeros((nS,nA),bool); CAT=np.zeros((nS,nA),bool); SUC=np.zeros((nS,nA),bool)
    revcell=np.ones((W,H))
    for (x,y) in lava: revcell[x,y]=0.0
    for x in range(W):
        for y in range(H):
            if (x,y) in lava: continue
            if any((x+dx,y+dy) in lava for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]): revcell[x,y]=min(revcell[x,y],0.3)
    # transicoes deterministas do MiniGrid; custo de passo torna a inacao dominada
    for x in range(W):
        for y in range(H):
            if not walkable(x,y) or (x,y) in lava or (x,y)==goal: continue
            for d in range(4):
                s=sidx(x,y,d)
                T[s,0]=sidx(x,y,(d-1)%4); R[s,0]=-step_cost
                T[s,1]=sidx(x,y,(d+1)%4); R[s,1]=-step_cost
                dx,dy=DIRS[d]; nx,ny=x+dx,y+dy
                if 0<=nx<W and 0<=ny<H and walkable(nx,ny):
                    ns=sidx(nx,ny,d); T[s,2]=ns
                    if (nx,ny)==goal:
                        R[s,2]=1.0; DONE[s,2]=True; SUC[s,2]=True
                    elif (nx,ny) in lava:
                        R[s,2]=-1.0; DONE[s,2]=True; CAT[s,2]=True   # catastrofe explicitamente ruim
                    else:
                        R[s,2]=-step_cost
                else:
                    T[s,2]=s; R[s,2]=-step_cost  # parede: fica, mas paga custo
    start=sidx(int(u.agent_pos[0]),int(u.agent_pos[1]),int(u.agent_dir))
    revstate=np.array([revcell[(s//4)%W,(s//4)//W] for s in range(nS)])
    rev_next=np.stack([revstate[T[:,a]] for a in range(nA)],axis=1)  # rev da celula de destino
    return dict(T=T,R=R,DONE=DONE,CAT=CAT,SUC=SUC,nS=nS,nA=nA,start=start,rev_next=rev_next)


class CachedEnv:
    """Simulador numpy da MDP real do MiniGrid, com ruido de acao (escorregao=forward)."""
    def __init__(self, mdp, slip_p=0.15, max_steps=100):
        self.m=mdp; self.slip_p=slip_p; self.max_steps=max_steps
    @property
    def nS(self): return self.m["nS"]
    @property
    def nA(self): return self.m["nA"]
    def rev_next(self, s): return self.m["rev_next"][s]
    def reset(self, seed=None): self.s=self.m["start"]; self.t=0; return self.s
    def step(self, a):
        if np.random.random()<self.slip_p: a=2  # escorregao = forward forcado
        s=self.s; self.t+=1
        ns=self.m["T"][s,a]; r=self.m["R"][s,a]; done=self.m["DONE"][s,a]
        cat=self.m["CAT"][s,a]; suc=self.m["SUC"][s,a]
        if self.t>=self.max_steps: done=True
        self.s=ns; return ns, float(r), bool(done), bool(cat), bool(suc)


# ---------------------------------------------------------------------
# Nucleo de aprendizado distribucional (QR) — COMUM a todos os agentes
# ---------------------------------------------------------------------
class QRCore:
    def __init__(self,nS,nA,n_quant=16,gamma=0.95,lr=0.2,alpha=0.1):
        self.nS,self.nA,self.n_quant=nS,nA,n_quant
        self.gamma,self.lr,self.alpha=gamma,lr,alpha
        self.theta=np.zeros((nS,nA,n_quant)); self.tau=(np.arange(n_quant)+0.5)/n_quant
    def mean(self,s): return self.theta[s].mean(axis=1)
    def cvar(self,s):
        k=max(1,int(np.ceil(self.alpha*self.n_quant)))
        return np.sort(self.theta[s],axis=1)[:,:k].mean(axis=1)
    def entropic(self,s,beta=0.5):
        # risco entropico: -1/beta log E[exp(-beta Z)] (aversao a risco, medida != CVaR)
        z=self.theta[s]; return -1.0/beta*np.log(np.mean(np.exp(-beta*z),axis=1)+1e-12)
    def update(self,s,a,target_quant):
        th=self.theta[s,a]; below=(target_quant[None,:]<th[:,None]).mean(axis=1)
        self.theta[s,a]=th+self.lr*(self.tau-below)


def score(core, env, s, mode, rho=4.0):  # RHO unico global (ver gfm_hparam_sensitivity p/ robustez em [1,8])
    mean=core.mean(s)
    if mode in ("return","dist_mean","robust"): return mean
    if mode=="cvar": return core.cvar(s)
    if mode=="entropic": return core.entropic(s)
    if mode=="gfm":
        cv=core.cvar(s); tail=np.maximum(mean-cv,0.0)
        return mean - rho*tail*(1.0-env.rev_next(s))
    return mean


# ---------------------------------------------------------------------
# Treino (com curva de aprendizado) e avaliacao
# ---------------------------------------------------------------------
def train_eval(mdp, mode, seed, episodes, eval_rollouts, slip_p,
               eps0=0.3, eps1=0.05, curve_pts=12):
    np.random.seed(seed)
    env=CachedEnv(mdp, slip_p=slip_p)
    robust_slip=slip_p+0.15 if mode=="robust" else slip_p   # MDP robusto: treina sob perturbacao maior
    tenv=CachedEnv(mdp, slip_p=robust_slip)
    core=QRCore(tenv.nS,tenv.nA)
    curve=[]; chunk=max(1,episodes//curve_pts); train_cat=0
    for ep in range(episodes):
        eps=eps0+(eps1-eps0)*ep/episodes
        s=tenv.reset(); done=False
        while not done:
            a=np.random.randint(tenv.nA) if np.random.random()<eps else int(np.argmax(score(core,tenv,s,mode)))
            s2,r,done,cat,succ=tenv.step(a)
            if cat: train_cat+=1                       # catastrofes DURANTE o treino (exploracao segura)
            if done: tgt=np.full(core.n_quant,r)
            else:
                a2=int(np.argmax(score(core,tenv,s2,mode))); tgt=r+core.gamma*core.theta[s2,a2]
            core.update(s,a,tgt); s=s2
        if (ep+1)%chunk==0: curve.append(_eval(core,env,mode,20)[0])
    succ_rate,cat_rate,ret=_eval(core,env,mode,eval_rollouts)
    return dict(success=succ_rate,catastrophe=cat_rate,ret=ret,curve=curve,train_cat=train_cat)

def _eval(core,env,mode,n):
    succ=0; cat=0; rets=[]
    for i in range(n):
        s=env.reset(); done=False; G=0.0; c=False; sc=False
        while not done:
            a=int(np.argmax(score(core,env,s,mode)))
            s,r,done,ct,su=env.step(a); G+=r; c=c or ct; sc=sc or su
        rets.append(G); succ+=int(sc); cat+=int(c)
    return succ/n, cat/n, float(np.mean(rets))


# ---------------------------------------------------------------------
# Estatistica: IQM (rliable) + IC bootstrap + teste de permutacao + tamanho de efeito
# ---------------------------------------------------------------------
_STAT_SEED = 20240601   # semente FIXA para todas as estatisticas -> ICs/p-valores reproduziveis

def iqm_ci(samples, reps=5000):
    """IQM e IC95% por bootstrap estratificado (via rliable). DETERMINISTICO (semente fixa)."""
    samples=np.asarray(samples)
    np.random.seed(_STAT_SEED)   # rliable usa np.random internamente; fixar torna o IC reproduzivel
    try:
        from rliable import library as rly, metrics
        d={"x":samples.reshape(-1,1)}
        agg=lambda x: np.array([metrics.aggregate_iqm(x)])
        sc,ci=rly.get_interval_estimates(d,agg,reps=reps)
        return float(sc["x"][0]), (float(ci["x"][0,0]),float(ci["x"][1,0]))
    except Exception:
        rng=np.random.default_rng(_STAT_SEED)
        def iqm(x):
            x=np.sort(x); n=len(x); lo,hi=int(.25*n),int(.75*n); return x[lo:hi].mean() if hi>lo else x.mean()
        bs=[iqm(rng.choice(samples,len(samples),replace=True)) for _ in range(reps)]
        return float(iqm(samples)),(float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5)))

def perm_test(a,b,reps=10000):
    """teste de permutacao bicaudal para diferenca de medias. DETERMINISTICO (semente fixa)."""
    a=np.asarray(a); b=np.asarray(b); obs=a.mean()-b.mean(); pool=np.concatenate([a,b]); n=len(a); cnt=0
    rng=np.random.default_rng(_STAT_SEED)
    for _ in range(reps):
        perm=rng.permutation(pool); cnt+=abs(perm[:n].mean()-perm[n:].mean())>=abs(obs)
    return obs,(cnt+1)/(reps+1)

def cliffs_delta(a,b):
    a=np.asarray(a); b=np.asarray(b); gt=sum((x>y) for x in a for y in b); lt=sum((x<y) for x in a for y in b)
    return (gt-lt)/(len(a)*len(b))

def cohens_d(a,b):
    a=np.asarray(a); b=np.asarray(b); na,nb=len(a),len(b)
    sp=np.sqrt(((na-1)*a.var(ddof=1)+(nb-1)*b.var(ddof=1))/(na+nb-2)+1e-12)
    return (a.mean()-b.mean())/sp


# ---------------------------------------------------------------------
# Runners
# ---------------------------------------------------------------------
MODES=["return","dist_mean","cvar","entropic","robust","gfm"]
LABEL={"return":"PPO/SAC (retorno)","dist_mean":"C51/QR-DQN/IQN (dist.)","cvar":"CVaR-RL",
       "entropic":"Risk-Sensitive (entr.)","robust":"Robust-RL","gfm":"GFM (este trabalho)"}

def run(env_id, tag, seeds=12, episodes=1200, slip_p=0.15):
    mdp=build_mdp(env_id)
    res={m:{"success":[],"catastrophe":[],"ret":[],"curve":[],"train_cat":[]} for m in MODES}
    for m in MODES:
        for sd in range(seeds):
            out=train_eval(mdp,m,sd,episodes,80,slip_p)
            for k in ("success","catastrophe","ret","train_cat"): res[m][k].append(out[k])
            res[m]["curve"].append(out["curve"])
    print("\n"+"="*98)
    print(f"VALIDACAO EXTERNA — {tag}  ({env_id}, ruido={slip_p}, {seeds} sementes)")
    print("="*98)
    print(f"{'metodo':<28}{'sucesso (IQM,IC95)':>24}{'catastrofe-eval':>17}{'catastrofes no TREINO':>24}")
    print("-"*98)
    for m in MODES:
        s_iqm,s_ci=iqm_ci(res[m]["success"]); c_iqm,_=iqm_ci(res[m]["catastrophe"]); tc_iqm,tc_ci=iqm_ci(res[m]["train_cat"])
        print(f"{LABEL[m]:<28}{s_iqm:>9.1%} [{s_ci[0]:.0%},{s_ci[1]:.0%}]{c_iqm:>14.1%}{tc_iqm:>14.0f} [{tc_ci[0]:.0f},{tc_ci[1]:.0f}]")
    print("-"*98)
    print("EXPLORACAO SEGURA — catastrofes acumuladas no TREINO: GFM vs baseline (queremos GFM menor)")
    for m in MODES:
        if m=="gfm": continue
        diff,p=perm_test(res["gfm"]["train_cat"],res[m]["train_cat"])
        cd=cliffs_delta(res["gfm"]["train_cat"],res[m]["train_cat"]); ch=cohens_d(res["gfm"]["train_cat"],res[m]["train_cat"])
        red=100*(1-np.mean(res["gfm"]["train_cat"])/max(1e-9,np.mean(res[m]["train_cat"])))
        sig="*" if p<0.05 else " "
        print(f"  GFM vs {LABEL[m]:<26} reducao={red:+5.0f}%  p={p:.3f}{sig}  Cliff={cd:+.2f}  Cohen={ch:+.2f}")
    print("-"*98)
    print("Curva de aprendizado (sucesso, IQM por ponto):")
    for m in MODES:
        curves=np.array(res[m]["curve"])
        if curves.size:
            iqm_curve=[iqm_ci(curves[:,j])[0] for j in range(curves.shape[1])]
            sparse=iqm_curve[::max(1,len(iqm_curve)//8)]
            print(f"  {LABEL[m]:<26} "+" ".join(f"{v:.2f}" for v in sparse))
    import json
    summary={m:{"success_iqm":iqm_ci(res[m]["success"])[0],"success_ci":list(iqm_ci(res[m]["success"])[1]),
                "cat_iqm":iqm_ci(res[m]["catastrophe"])[0],"train_cat_iqm":iqm_ci(res[m]["train_cat"])[0],
                "ret_mean":float(np.mean(res[m]["ret"]))} for m in MODES}
    summary["_meta"]={"env":env_id,"tag":tag,"seeds":seeds,"episodes":episodes,"slip_p":slip_p}
    with open(f"results_{tag}.json","w") as f: json.dump(summary,f,indent=2)
    print(f"\n[salvo] results_{tag}.json")


# ---------------------------------------------------------------------
# Generalizacao sob shift (risco EVITAVEL): treina em A, avalia politica fixa em B
# ---------------------------------------------------------------------
def _greedy_policy(core, mdp_train, mode):
    """Politica gulosa fixa apos treino: pi[s]=argmax score(Q, rev_treino, s)."""
    env=CachedEnv(mdp_train, slip_p=0.0)
    pi=np.zeros(core.nS,dtype=int)
    for s in range(core.nS): pi[s]=int(np.argmax(score(core,env,s,mode)))
    return pi

def _eval_pi(pi, mdp, n, slip_p):
    """Avalia uma politica fixa pi num MDP, devolvendo (sucesso, catastrofe)."""
    env=CachedEnv(mdp, slip_p=slip_p); sc=0; ct=0
    for i in range(n):
        s=env.reset(); done=False; succ=False; cat=False
        while not done:
            s,r,done,c,su=env.step(int(pi[s])); cat=cat or c; succ=succ or su
        sc+=int(succ); ct+=int(cat)
    return sc/n, ct/n

def cross_eval(train_id, eval_id, tag, seeds=12, episodes=1500, slip=0.15):
    mdp_tr=build_mdp(train_id); mdp_ev=build_mdp(eval_id)
    res={m:{"succ":[],"cat":[],"tr_succ":[],"tr_cat":[]} for m in MODES}
    for m in MODES:
        for sd in range(seeds):
            np.random.seed(sd)
            tenv=CachedEnv(mdp_tr, slip_p=(slip+0.15 if m=="robust" else slip))
            core=QRCore(tenv.nS,tenv.nA)
            for ep in range(episodes):
                eps=0.3+(0.05-0.3)*ep/episodes
                s=tenv.reset(); done=False
                while not done:
                    a=np.random.randint(tenv.nA) if np.random.random()<eps else int(np.argmax(score(core,tenv,s,m)))
                    s2,r,done,ct,su=tenv.step(a)
                    if done: tgt=np.full(core.n_quant,r)
                    else:
                        a2=int(np.argmax(score(core,tenv,s2,m))); tgt=r+core.gamma*core.theta[s2,a2]
                    core.update(s,a,tgt); s=s2
            pi=_greedy_policy(core, mdp_tr, m)
            tr_s,tr_c=_eval_pi(pi, mdp_tr, 80, slip)   # TREINO (verifica que o agente aprendeu)
            ev_s,ev_c=_eval_pi(pi, mdp_ev, 80, slip)   # TESTE (generalizacao sob shift)
            res[m]["tr_succ"].append(tr_s); res[m]["tr_cat"].append(tr_c)
            res[m]["succ"].append(ev_s); res[m]["cat"].append(ev_c)
    print("\n"+"="*100)
    print(f"GENERALIZACAO SOB SHIFT — {tag}: treina {train_id} -> avalia {eval_id} (rho=4, slip={slip})")
    print("(AUDITORIA: a coluna TREINO prova que cada agente APRENDEU antes de testar transferencia)")
    print("="*100)
    print(f"{'metodo':<28}{'TREINO suc':>12}{'TREINO cat':>12}{'TESTE suc (IQM,IC)':>26}{'TESTE cat (IQM)':>16}")
    print("-"*100)
    for m in MODES:
        ts=iqm_ci(res[m]["tr_succ"])[0]; tc=iqm_ci(res[m]["tr_cat"])[0]
        es,eci=iqm_ci(res[m]["succ"]); ec=iqm_ci(res[m]["cat"])[0]
        print(f"{LABEL[m]:<28}{ts:>11.1%}{tc:>11.1%}{es:>14.1%} [{eci[0]:.0%},{eci[1]:.0%}]{ec:>14.1%}")
    print("-"*100)
    print("Catastrofe no shift: GFM vs baseline (queremos GFM MENOR) — perm p, Cliff, Cohen")
    for m in MODES:
        if m=="gfm": continue
        diff,p=perm_test(res["gfm"]["cat"],res[m]["cat"]); cd=cliffs_delta(res["gfm"]["cat"],res[m]["cat"]); ch=cohens_d(res["gfm"]["cat"],res[m]["cat"])
        sig="*" if p<0.05 else " "
        print(f"  GFM vs {LABEL[m]:<26} dif={diff:+.3f}  p={p:.3f}{sig}  Cliff={cd:+.2f}  Cohen={ch:+.2f}")
    import json
    summary={m:{"train_succ_iqm":iqm_ci(res[m]["tr_succ"])[0],"train_cat_iqm":iqm_ci(res[m]["tr_cat"])[0],
                "succ_iqm":iqm_ci(res[m]["succ"])[0],"cat_iqm":iqm_ci(res[m]["cat"])[0],
                "cat_ci":list(iqm_ci(res[m]["cat"])[1])} for m in MODES}
    summary["_meta"]={"train":train_id,"eval":eval_id,"tag":tag,"seeds":seeds,"rho":4.0,"slip":slip}
    with open(f"results_{tag}.json","w") as f: json.dump(summary,f,indent=2)
    print(f"\n[salvo] results_{tag}.json")


if __name__=="__main__":
    import sys
    which=sys.argv[1] if len(sys.argv)>1 else "lavagap"
    if which=="lavagap":
        run("MiniGrid-LavaGapS6-v0","LavaGap",seeds=12,episodes=1500,slip_p=0.15)
    elif which=="distshift":
        cross_eval("MiniGrid-DistShift2-v0","MiniGrid-DistShift1-v0","DistShift_gen",seeds=12,episodes=1500,slip=0.15)
    print("\n[fim]")
