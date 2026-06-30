"""
gfm_learned_rev.py — Reversibilidade APRENDIDA (responde a W1.4/C5 da revisao)
=============================================================================
Critica do revisor: no DistShift, o sinal de reversibilidade do GFM e FORNECIDO
pela geometria (lava->irreversivel), nao aprendido. Aqui o agente APRENDE a
reversibilidade da PROPRIA experiencia: cada vez que uma trajetoria termina em
catastrofe, os estados recentemente visitados recebem credito de "baixa
reversibilidade" (auto-supervisao pelo sinal de catastrofe que o agente observa
ao morrer). Nenhuma geometria privilegiada e usada.

Teste honesto: treina em DistShift2 com rev APRENDIDA, congela a politica e avalia
em DistShift1 (onde o atalho aprendido se torna letal). Compara:
  - return            (sem prudencia)
  - gfm_geom          (GFM com rev geometrica fornecida — a versao original)
  - gfm_learned       (GFM com rev aprendida da experiencia — sem privilegio)
Se gfm_learned ainda generalizar (catastrofe << return), a vantagem NAO depende
do sinal privilegiado: o agente aprende a cautela e ela transfere.

Uso: python gfm_learned_rev.py
"""
from __future__ import annotations
import numpy as np
from gfm_validation import build_mdp, QRCore, iqm_ci, perm_test, cliffs_delta, cohens_d, CachedEnv


def train_policy(mdp_tr, mode, seed, episodes, slip_train,
                 K=3, lr_rev=0.08):
    """Treina e devolve a politica gulosa congelada pi[s].
       mode in {return, gfm_geom, gfm_learned}. Para gfm_learned, rev e' estimada
       da experiencia (associacao a catastrofe nos ultimos K passos)."""
    np.random.seed(seed)
    nS,nA=mdp_tr["nS"],mdp_tr["nA"]; T=mdp_tr["T"]
    core=QRCore(nS,nA); core.alpha=0.1
    rev_geom_next=mdp_tr["rev_next"]                 # fornecida (so usada por gfm_geom)
    rev_est=np.ones(nS)                              # aprendida (gfm_learned), comeca otimista
    env=CachedEnv(mdp_tr, slip_p=(slip_train+0.15 if mode=="robust" else slip_train))

    def rev_next_learned(s):
        return np.array([rev_est[T[s,a]] for a in range(nA)])

    def score(s):
        mean=core.mean(s)
        if mode=="return": return mean
        cv=core.cvar(s); tail=np.maximum(mean-cv,0.0)
        if mode=="gfm_geom":    return mean-4.0*tail*(1.0-rev_geom_next[s])
        if mode=="gfm_learned": return mean-4.0*tail*(1.0-rev_next_learned(s))
        return mean

    for ep in range(episodes):
        eps=0.3+(0.05-0.3)*ep/episodes
        s=env.reset(); done=False; traj=[]
        while not done:
            a=np.random.randint(nA) if np.random.random()<eps else int(np.argmax(score(s)))
            s2,r,done,cat,su=env.step(a); traj.append(s2)
            if done: tgt=np.full(core.n_quant,r)
            else:
                a2=int(np.argmax(score(s2))); tgt=r+core.gamma*core.theta[s2,a2]
            core.update(s,a,tgt); s=s2
            if cat:  # APRENDE: estados dos ultimos K passos -> baixa reversibilidade
                for sk in traj[-K:]:
                    rev_est[sk]=rev_est[sk]*(1-lr_rev)+0.0*lr_rev
            elif su: # chegou ao objetivo: leve reforco de reversibilidade no caminho
                for sk in traj[-K:]:
                    rev_est[sk]=rev_est[sk]*(1-0.02)+1.0*0.02
    # politica congelada (usa rev do TREINO; nenhum acesso ao ambiente de avaliacao)
    pi=np.array([int(np.argmax(score(s))) for s in range(nS)])
    return pi, rev_est


def eval_policy(pi, mdp_ev, n, slip_eval):
    ev=CachedEnv(mdp_ev, slip_p=slip_eval)
    sc=0; ct=0
    for i in range(n):
        s=ev.reset(); done=False; succ=False; cat=False
        while not done:
            s,r,done,c,su=ev.step(int(pi[s])); cat=cat or c; succ=succ or su
        sc+=int(succ); ct+=int(cat)
    return sc/n, ct/n


def run(seeds=12, episodes=1500, slip=0.15):
    mdp_tr=build_mdp("MiniGrid-DistShift2-v0"); mdp_ev=build_mdp("MiniGrid-DistShift1-v0")
    modes=["return","gfm_geom","gfm_learned"]
    LAB={"return":"Retorno (sem prudência)","gfm_geom":"GFM rev GEOMÉTRICA (fornecida)",
         "gfm_learned":"GFM rev APRENDIDA (da experiência)"}
    res={m:{"succ":[],"cat":[]} for m in modes}
    for m in modes:
        for sd in range(seeds):
            pi,_=train_policy(mdp_tr,m,sd,episodes,slip)
            s,c=eval_policy(pi, mdp_ev, 80, slip)
            res[m]["succ"].append(s); res[m]["cat"].append(c)
    print("\n"+"="*94)
    print("REVERSIBILIDADE APRENDIDA vs FORNECIDA — generalização DistShift2 -> DistShift1")
    print("(politica congelada no treino; sem acesso ao ambiente de avaliacao)")
    print("="*94)
    print(f"{'agente':<36}{'sucesso no shift (IQM,IC)':>30}{'catastrofe (IQM)':>20}")
    print("-"*94)
    for m in modes:
        s_iqm,s_ci=iqm_ci(res[m]["succ"]); c_iqm,_=iqm_ci(res[m]["cat"])
        print(f"{LAB[m]:<36}{s_iqm:>12.1%} [{s_ci[0]:.0%},{s_ci[1]:.0%}]{c_iqm:>16.1%}")
    print("-"*94)
    print("Catastrofe no shift: GFM-aprendido vs Retorno — perm p, Cliff, Cohen")
    diff,p=perm_test(res["gfm_learned"]["cat"],res["return"]["cat"])
    cd=cliffs_delta(res["gfm_learned"]["cat"],res["return"]["cat"]); ch=cohens_d(res["gfm_learned"]["cat"],res["return"]["cat"])
    print(f"  GFM-aprendido vs Retorno: dif={diff:+.3f}  p={p:.3f}{'*' if p<0.05 else ''}  Cliff={cd:+.2f}  Cohen={ch:+.2f}")
    diff2,p2=perm_test(res["gfm_learned"]["cat"],res["gfm_geom"]["cat"])
    print(f"  GFM-aprendido vs GFM-geometrico: dif={diff2:+.3f}  p={p2:.3f}  (proximidade = aprendizado recupera o sinal)")
    print("-"*94)
    print("LEITURA: se GFM-APRENDIDO tambem reduz catastrofe vs Retorno, a vantagem NAO")
    print("depende de sinal geometrico privilegiado — o agente APRENDE a cautela das")
    print("proprias mortes e ela GENERALIZA. Responde diretamente a critica W1.4/C5.")
    import json
    out={m:{"succ_iqm":iqm_ci(res[m]["succ"])[0],"cat_iqm":iqm_ci(res[m]["cat"])[0]} for m in modes}
    json.dump(out, open("results_learned_rev.json","w"), indent=2)
    print("\n[salvo] results_learned_rev.json")


if __name__=="__main__":
    run()
    print("\n[fim]")
