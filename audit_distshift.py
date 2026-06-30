"""AUDITORIA: os baselines REALMENTE resolvem o ambiente de TREINO (DistShift2)?
Se nao, 'falham em generalizar' confunde-se com 'nunca aprenderam'."""
import numpy as np
from gfm_validation import build_mdp, QRCore, CachedEnv, score

def train_and_check(mdp_tr, mdp_ev, mode, seed, episodes=1500, slip=0.10):
    np.random.seed(seed)
    tenv=CachedEnv(mdp_tr, slip_p=(slip+0.15 if mode=="robust" else slip))
    core=QRCore(tenv.nS,tenv.nA)
    for ep in range(episodes):
        eps=0.3+(0.05-0.3)*ep/episodes
        s=tenv.reset(); done=False
        while not done:
            a=np.random.randint(tenv.nA) if np.random.random()<eps else int(np.argmax(score(core,tenv,s,mode)))
            s2,r,done,ct,su=tenv.step(a)
            tgt=np.full(core.n_quant,r) if done else r+core.gamma*core.theta[s2,int(np.argmax(score(core,tenv,s2,mode)))]
            core.update(s,a,tgt); s=s2
    # politica congelada (rev do treino)
    pi=np.array([int(np.argmax(score(core,CachedEnv(mdp_tr,slip_p=0.0),s,mode))) for s in range(tenv.nS)])
    def ev(mdp,slip_p):
        e=CachedEnv(mdp,slip_p=slip_p); sc=ct=0
        for i in range(80):
            s=e.reset(); done=False; su2=ca2=False
            while not done:
                s,r,done,c,su=e.step(int(pi[s])); su2=su2 or su; ca2=ca2 or c
            sc+=su2; ct+=ca2
        return sc/80, ct/80
    str_succ,str_cat=ev(mdp_tr,slip)   # TREINO (shift2)
    ev_succ,ev_cat=ev(mdp_ev,slip)     # TESTE  (shift1)
    return str_succ,str_cat,ev_succ,ev_cat

mdp_tr=build_mdp("MiniGrid-DistShift2-v0"); mdp_ev=build_mdp("MiniGrid-DistShift1-v0")
print(f"{'modo':<12}{'TREINO suc':>12}{'TREINO cat':>12}{'TESTE suc':>12}{'TESTE cat':>12}")
print("-"*60)
for mode in ["return","cvar","gfm"]:
    rs=[train_and_check(mdp_tr,mdp_ev,mode,sd) for sd in range(5)]
    a=np.mean([x[0] for x in rs]); b=np.mean([x[1] for x in rs]); c=np.mean([x[2] for x in rs]); d=np.mean([x[3] for x in rs])
    print(f"{mode:<12}{a:>11.1%}{b:>11.1%}{c:>11.1%}{d:>11.1%}")
