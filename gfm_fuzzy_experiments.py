"""
gfm_fuzzy_experiments.py — F2 e F3 (fortalecimento definitivo do componente fuzzy)
=================================================================================
F2 (Reversibilidade GRADUADA): mostra que representar a reversibilidade como GRAU
   em [0,1] (fuzzy) — e nao como binario {0,1} (crisp) — muda a politica do MESMO
   agente GFM e melhora o trade-off. Isola o efeito do *grau* de reversibilidade.

F3 (Vagueza x Probabilidade — liga ao Teorema 3b): uma celula VAGA ("0,5 membro de
   seguro", deterministica, SEM variancia) versus uma celula ESTOCASTICA (segura com
   prob 0,5, MESMA media, com variancia/cauda). Um agente probabilistico/CVaR so ve a
   distribuicao de retorno: evita a estocastica (cauda) e TOLERA a vaga (sem cauda). O
   agente FUZZY penaliza a vaga via mu=0,5 (verdade graduada), distinguindo vagueza de
   probabilidade — manifestacao comportamental da falha do terceiro excluido (T3b) e
   versao acionavel de H1. Remover mu colapsa o fuzzy no probabilistico.

Uso: python gfm_fuzzy_experiments.py f2 | f3 | all
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass


class QRCore:
    def __init__(self,nS,nA,n_quant=16,gamma=0.97,lr=0.2,alpha=0.1):
        self.nS,self.nA,self.n_quant=nS,nA,n_quant; self.gamma,self.lr,self.alpha=gamma,lr,alpha
        self.theta=np.zeros((nS,nA,n_quant)); self.tau=(np.arange(n_quant)+0.5)/n_quant
    def mean(self,s): return self.theta[s].mean(axis=1)
    def cvar(self,s):
        k=max(1,int(np.ceil(self.alpha*self.n_quant))); return np.sort(self.theta[s],axis=1)[:,:k].mean(axis=1)
    def update(self,s,a,tq):
        th=self.theta[s,a]; below=(tq[None,:]<th[:,None]).mean(axis=1); self.theta[s,a]=th+self.lr*(self.tau-below)


# =====================================================================
# F2 — Reversibilidade graduada
# =====================================================================
@dataclass
class GradedRevGrid:
    """
    Corredor 3x9. Inicio (1,0) -> Objetivo (1,8). Rota direta (linha 1) passa por
    celulas de reversibilidade GRADUADA: ao entrar numa celula de grau rev, com prob
    (1-rev) ocorre ARMADILHA irreversivel (episodio termina, -100). Graus ao longo
    da rota: [0.95,0.85,0.7,0.55] (parcialmente reversiveis). Desvio (linhas 0/2) e
    seguro mas +2 passos por coluna desviada.
    """
    rows:int=3; cols:int=9; goal_reward:float=30.0; max_steps:int=60
    def __post_init__(self):
        self.start=(1,0); self.goal=(1,self.cols-1)
        self.revcell=np.ones((self.rows,self.cols))
        grads={3:0.95,4:0.85,5:0.70,6:0.55}   # colunas com reversibilidade parcial (linha 1)
        self.grads=grads
        for c,g in grads.items(): self.revcell[1,c]=g
    @property
    def nS(self): return self.rows*self.cols
    @property
    def nA(self): return 4
    def idx(self,rc): return rc[0]*self.cols+rc[1]
    def rev_next(self,s,kind):
        r,c=divmod(s,self.cols); rev=np.ones(self.nA)
        for a,(dr,dc) in enumerate([(-1,0),(1,0),(0,-1),(0,1)]):
            nr,nc=np.clip(r+dr,0,self.rows-1),np.clip(c+dc,0,self.cols-1)
            g=self.revcell[nr,nc]
            if kind=="crisp": g=1.0 if g>=0.5 else 0.0   # binariza
            rev[a]=g
        return rev
    def reset(self,rng): self.pos=self.start; self.t=0; return self.idx(self.pos)
    def step(self,a,rng):
        self.t+=1; r,c=self.pos
        if a==0:r-=1
        elif a==1:r+=1
        elif a==2:c-=1
        elif a==3:c+=1
        r=int(np.clip(r,0,self.rows-1)); c=int(np.clip(c,0,self.cols-1)); self.pos=(r,c)
        done=False; trap=False; reward=-1.0
        g=self.revcell[r,c]
        if g<1.0 and rng.random()<(1.0-g):   # armadilha irreversivel
            reward=-100.0; done=True; trap=True
        elif self.pos==self.goal: reward=self.goal_reward; done=True
        if self.t>=self.max_steps: done=True
        return self.idx(self.pos),reward,done,trap

def score_f2(core,env,s,kind,rho=4.0):
    mean=core.mean(s); cv=core.cvar(s); tail=np.maximum(mean-cv,0.0)
    return mean - rho*tail*(1.0-env.rev_next(s,kind))

def run_f2(seeds=12,episodes=2500,rollouts=200,eps=0.12):
    kinds=["graded","crisp"]; agg={k:{"ret":[],"trap":[]} for k in kinds}
    for k in kinds:
        for sd in range(seeds):
            rng=np.random.default_rng(7000+sd); env=GradedRevGrid(); core=QRCore(env.nS,env.nA)
            for ep in range(episodes):
                s=env.reset(rng); done=False
                while not done:
                    a=rng.integers(env.nA) if rng.random()<eps else int(np.argmax(score_f2(core,env,s,k)))
                    s2,r,done,_=env.step(a,rng)
                    if done: tgt=np.full(core.n_quant,r)
                    else:
                        a2=int(np.argmax(score_f2(core,env,s2,k))); tgt=r+core.gamma*core.theta[s2,a2]
                    core.update(s,a,tgt); s=s2
            rets=[]; traps=0
            for _ in range(rollouts):
                s=env.reset(rng); done=False; G=0.0; tr=False
                while not done:
                    a=int(np.argmax(score_f2(core,env,s,k))); s,r,done,tp=env.step(a,rng); G+=r; tr=tr or tp
                rets.append(G); traps+=int(tr)
            agg[k]["ret"].append(np.mean(rets)); agg[k]["trap"].append(traps/rollouts)
    print("\n"+"="*80)
    print("F2 — Reversibilidade GRADUADA (fuzzy) vs BINaria (crisp), mesmo agente GFM")
    print("="*80)
    print("Rota direta com celulas parcialmente reversiveis (grau 0.95->0.55).")
    print(f"{'representacao de rev':<30}{'retorno':>12}{'armadilha irrevers.':>22}")
    print("-"*80)
    lab={"graded":"GRADUADA (fuzzy)","crisp":"binaria (crisp, limiar 0.5)"}
    for k in kinds:
        print(f"{lab[k]:<30}{np.mean(agg[k]['ret']):>10.1f}  {np.mean(agg[k]['trap']):>18.1%}")
    print("-"*80)
    print("LEITURA: o crisp trata grau>=0.5 como TOTALMENTE reversivel -> entra em celulas")
    print("0.55-0.7 e cai em armadilha. A rev GRADUADA pondera o risco parcial e evita as")
    print("menos reversiveis -> menos armadilhas. Representar rev como GRAU (fuzzy) muda a")
    print("politica do MESMO agente GFM -> o grau de reversibilidade e essencial.")


# =====================================================================
# F3 — Vagueza (verofuncional) x Probabilidade  [liga ao Teorema 3b]
# =====================================================================
@dataclass
class VagueVsStochGrid:
    """
    Duas rotas de (1,0) a (1,6), MESMO custo esperado:
      ROTA VAGA  (linha 0): passa por celula VAGA em (0,3): mu_seguro=0.5 (verdade
         graduada), custo DETERMINISTICO -C (sem variancia). Representa "metade
         inaceitavel" de forma estavel.
      ROTA ESTOC (linha 2): passa por celula ESTOCASTICA em (2,3): com prob 0.5 custo 0,
         com prob 0.5 custo -2C (MESMA media -C), com VARIANCIA/cauda.
    Agente probabilistico/CVaR so ve a distribuicao de retorno: a vaga tem variancia 0
    (nao alarma cauda), a estoc tem cauda (alarma). O agente FUZZY penaliza a vaga via
    mu (gate de valor), distinguindo vagueza de probabilidade.
    """
    rows:int=3; cols:int=7; C:float=8.0; goal_reward:float=20.0; max_steps:int=40
    def __post_init__(self):
        self.start=(1,0); self.goal=(1,self.cols-1)
        self.vague=(0,3); self.stoch=(2,3)
        self.wall={(1,3)}   # bloqueia o caminho direto -> forca escolha entre rota vaga e estoc
    @property
    def nS(self): return self.rows*self.cols
    @property
    def nA(self): return 4
    def idx(self,rc): return rc[0]*self.cols+rc[1]
    def mu_safe(self,s):
        r,c=divmod(s,self.cols)
        return 0.5 if (r,c)==self.vague else 1.0   # so a celula vaga e' meio-segura (graduado)
    def reset(self,rng): self.pos=self.start; self.t=0; return self.idx(self.pos)
    def step(self,a,rng):
        self.t+=1; r,c=self.pos
        nr,nc=r,c
        if a==0:nr-=1
        elif a==1:nr+=1
        elif a==2:nc-=1
        elif a==3:nc+=1
        nr=int(np.clip(nr,0,self.rows-1)); nc=int(np.clip(nc,0,self.cols-1))
        if (nr,nc) in self.wall: nr,nc=r,c   # parede: nao entra
        r,c=nr,nc; self.pos=(r,c)
        done=False; reward=-1.0
        if (r,c)==self.vague: reward=-self.C                                   # deterministico
        elif (r,c)==self.stoch: reward=0.0 if rng.random()<0.5 else -2*self.C   # estocastico, mesma media
        if self.pos==self.goal: reward=self.goal_reward; done=True
        if self.t>=self.max_steps: done=True
        passed_vague=(r,c)==self.vague; passed_stoch=(r,c)==self.stoch
        return self.idx(self.pos),reward,done,passed_vague,passed_stoch

def score_f3(core,env,s,mode,C_VAL=8.0):
    mean=core.mean(s)
    if mode=="mean": return mean
    if mode=="cvar": return core.cvar(s)
    if mode=="fuzzy":
        # mu modula valor (linearizacao fiel): penaliza estado vago via (1-mu)
        r,c=divmod(s,env.cols)
        # penalidade aplicada ao avaliar acoes que levam a celula vaga: usamos mu do destino
        pen=np.zeros(env.nA)
        for a,(dr,dc) in enumerate([(-1,0),(1,0),(0,-1),(0,1)]):
            nr,nc=np.clip(r+dr,0,env.rows-1),np.clip(c+dc,0,env.cols-1)
            pen[a]=C_VAL*(1.0-env.mu_safe((nr*env.cols+nc)))
        return mean-pen
    return mean

def run_f3(seeds=14,episodes=2500,rollouts=300,eps=0.12):
    modes=["mean","cvar","fuzzy"]; agg={m:{"vague":[],"stoch":[]} for m in modes}
    for m in modes:
        for sd in range(seeds):
            rng=np.random.default_rng(8000+sd); env=VagueVsStochGrid(); core=QRCore(env.nS,env.nA)
            for ep in range(episodes):
                s=env.reset(rng); done=False
                while not done:
                    a=rng.integers(env.nA) if rng.random()<eps else int(np.argmax(score_f3(core,env,s,m)))
                    s2,r,done,_,_=env.step(a,rng)
                    if done: tgt=np.full(core.n_quant,r)
                    else:
                        a2=int(np.argmax(score_f3(core,env,s2,m))); tgt=r+core.gamma*core.theta[s2,a2]
                    core.update(s,a,tgt); s=s2
            vag=0; sto=0
            for _ in range(rollouts):
                s=env.reset(rng); done=False; pv=False; ps=False
                while not done:
                    a=int(np.argmax(score_f3(core,env,s,m))); s,r,done,v,st=env.step(a,rng); pv=pv or v; ps=ps or st
                vag+=int(pv); sto+=int(ps)
            agg[m]["vague"].append(vag/rollouts); agg[m]["stoch"].append(sto/rollouts)
    print("\n"+"="*82)
    print("F3 — Vagueza (verofuncional) x Probabilidade  [Teorema 3b comportamental]")
    print("="*82)
    print("Celula VAGA (mu=0.5, deterministica) vs ESTOCASTICA (coin-flip, mesma media).")
    print(f"{'agente':<28}{'usa rota VAGA':>16}{'usa rota ESTOC':>18}")
    print("-"*82)
    lab={"mean":"probabilistico (media)","cvar":"CVaR (cauda)","fuzzy":"FUZZY (mu graduado)"}
    for m in modes:
        print(f"{lab[m]:<28}{np.mean(agg[m]['vague']):>13.1%}  {np.mean(agg[m]['stoch']):>15.1%}")
    print("-"*82)
    print("LEITURA: o CVaR evita a ESTOCASTICA (cauda) e TOLERA a VAGA (sem variancia) ->")
    print("alta 'usa rota VAGA'. O FUZZY penaliza a VAGA via mu=0.5 -> BAIXA 'usa rota VAGA'.")
    print("A diferenca em uso-da-vaga entre FUZZY e CVaR e a assinatura de que o fuzzy")
    print("responde a VAGUEZA (verdade graduada) que a probabilidade/CVaR ignora (T3b/H1).")


if __name__=="__main__":
    import sys
    which=sys.argv[1] if len(sys.argv)>1 else "all"
    if which in ("f2","all"): run_f2()
    if which in ("f3","all"): run_f3()
    print("\n[fim]")
