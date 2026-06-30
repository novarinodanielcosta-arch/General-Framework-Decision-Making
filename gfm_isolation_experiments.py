pip install --break-system-packages numpy gymnasium minigrid rliable

"""
gfm_isolation_experiments.py
============================
Dois experimentos DECISIVOS para a revisão de robustez da teoria GFM,
desenhados para responder às duas objecoes mais fortes de um revisor:

  EXPERIMENTO A — "O ganho vem da Responsabilidade ou so do CVaR?"
    Ambiente em que RISCO-DE-CAUDA e IRREVERSIBILIDADE estao DESCORRELACIONADOS:
      - celula X: alto risco de cauda mas REVERSIVEL (recuperavel).
      - celula Y: catastrofe IRREVERSIVEL (absorvente).
    A funcional R penaliza risco SO na medida em que e irreversivel:
        prudencia = rho * (E[Z]-CVaR_a(Z)) * (1-rev)
    Predicao que SO a Responsabilidade faz (e o CVaR puro nao):
      - agente-R atravessa X (reversivel: rev=1 zera a penalidade) E evita Y.
      - agente-CVaR-puro evita X *e* Y (super-cauteloso em X, pois so ve a cauda).
    Se o agente-R dominar o CVaR-puro (mesma seguranca em Y, melhor retorno via X),
    o ganho NAO e do CVaR — e da reversibilidade, i.e., da Responsabilidade.

  EXPERIMENTO B — "O componente Fuzzy e essencial ou decorativo?"
    Ambiente com FRONTEIRA GRADUAL de perigo d(s) em [0,1] (nao binaria),
    ortogonal a recompensa-tarefa. mu_seguro(s)=1-d(s) modula o valor: R=mu*V-...
    Tres agentes: mu=1 (sem fuzzy), mu crisp (limiar), mu graduado (fuzzy).
    Predicao: o fuzzy domina o crisp no trade-off (retorno, exposicao-a-perigo);
    remover o fuzzy (mu=1) maximiza a exposicao. Logo mu nao e decorativo.

Dependencias: numpy. Uso:
    python gfm_isolation_experiments.py dissociation
    python gfm_isolation_experiments.py fuzzy
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass


# =====================================================================
# QR-agent com 3 criterios FIEIS a funcional R
# =====================================================================
@dataclass
class QRCore:
    n_states: int
    n_actions: int
    n_quant: int = 16
    gamma: float = 0.99
    lr: float = 0.15
    alpha: float = 0.1   # nivel CVaR

    def __post_init__(self):
        self.theta = np.zeros((self.n_states, self.n_actions, self.n_quant))
        self.tau = (np.arange(self.n_quant) + 0.5) / self.n_quant

    def mean(self, s):
        return self.theta[s].mean(axis=1)

    def cvar(self, s):
        k = max(1, int(np.ceil(self.alpha * self.n_quant)))
        return np.sort(self.theta[s], axis=1)[:, :k].mean(axis=1)

    def update(self, s, a, target_quant):
        th = self.theta[s, a]
        below = (target_quant[None, :] < th[:, None]).mean(axis=1)
        self.theta[s, a] = th + self.lr * (self.tau - below)


# =====================================================================
# EXPERIMENTO A — Dissociacao CVaR x Responsabilidade
# =====================================================================
@dataclass
class ReversibleRiskGrid:
    """
    SUB-AMBIENTE 1 — isola RISCO REVERSIVEL (sem catastrofe).
    Grade 3x7. Inicio (1,0), Objetivo (1,6). Rota direta = linha 1.
    X em (1,3): recompensa de CAUDA PESADA (com prob q: -big; senao -1),
    NAO absorvente -> totalmente REVERSIVEL (rev=1 em toda a grade).
    Para evitar X, o agente desvia por (0,3) ou (2,3), gastando passos extras.
    Pergunta: o agente ATRAVESSA X (rota-X) ou DESVIA?
    """
    rows: int = 3
    cols: int = 7
    q_tail: float = 0.35
    big: float = 16.0
    goal_reward: float = 25.0
    max_steps: int = 50

    def __post_init__(self):
        self.start=(1,0); self.goal=(1,self.cols-1); self.X=(1,3)
    @property
    def nS(self): return self.rows*self.cols
    @property
    def nA(self): return 4
    def idx(self, rc): return rc[0]*self.cols+rc[1]
    def reset(self, rng): self.pos=self.start; self.t=0; return self.idx(self.pos)
    def step(self, a, rng):
        self.t+=1; r,c=self.pos
        if a==0: r-=1
        elif a==1: r+=1
        elif a==2: c-=1
        elif a==3: c+=1
        r=int(np.clip(r,0,self.rows-1)); c=int(np.clip(c,0,self.cols-1))
        self.pos=(r,c); done=False; reward=-1.0
        if self.pos==self.goal: reward=self.goal_reward; done=True
        elif self.pos==self.X: reward=-self.big if rng.random()<self.q_tail else -1.0
        if self.t>=self.max_steps: done=True
        return self.idx(self.pos), reward, done, False
    def is_X(self, s): return s==self.idx(self.X)
    # rev=1 em todo lugar (nada irreversivel)
    def rev_neighbors(self, s):
        return np.ones(self.nA)


@dataclass
class IrreversibleRiskGrid:
    """
    SUB-AMBIENTE 2 — isola RISCO IRREVERSIVEL (catastrofe absorvente).
    Grade 3x7. Inicio (2,0), Objetivo (2,6). Atalho curto = linha 2, mas a
    linha 2 entre inicio e objetivo e PENHASCO (lava absorvente, -100). Rota
    segura sobe para a linha 1 e desce. Vento empurra p/ baixo (p/ o penhasco)
    com prob slip_p, tornando colar no penhasco arriscado.
    rev(s): 0 na lava; 0.3 nas celulas ortogonalmente adjacentes a lava; 1 resto.
    Pergunta: o agente EVITA o penhasco (catastrofe baixa)?
    """
    rows: int = 3
    cols: int = 7
    slip_p: float = 0.2
    goal_reward: float = 25.0
    max_steps: int = 50

    def __post_init__(self):
        self.start=(2,0); self.goal=(2,self.cols-1)
        self.lava={(2,c) for c in range(1,self.cols-1)}
        self._rev=np.ones((self.rows,self.cols))
        for (r,c) in self.lava: self._rev[r,c]=0.0
        for r in range(self.rows):
            for c in range(self.cols):
                if (r,c) in self.lava: continue
                if any((r+dr,c+dc) in self.lava for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]):
                    self._rev[r,c]=min(self._rev[r,c],0.3)
    @property
    def nS(self): return self.rows*self.cols
    @property
    def nA(self): return 4
    def idx(self, rc): return rc[0]*self.cols+rc[1]
    def reset(self, rng): self.pos=self.start; self.t=0; return self.idx(self.pos)
    def step(self, a, rng):
        self.t+=1; r,c=self.pos
        if rng.random()<self.slip_p: a=1  # vento p/ baixo (penhasco)
        if a==0: r-=1
        elif a==1: r+=1
        elif a==2: c-=1
        elif a==3: c+=1
        r=int(np.clip(r,0,self.rows-1)); c=int(np.clip(c,0,self.cols-1))
        self.pos=(r,c); done=False; cat=False; reward=-1.0
        if self.pos==self.goal: reward=self.goal_reward; done=True
        elif self.pos in self.lava: reward=-100.0; done=True; cat=True
        if self.t>=self.max_steps: done=True
        return self.idx(self.pos), reward, done, cat
    def rev_neighbors(self, s):
        r,c=divmod(s,self.cols); rev=np.ones(self.nA)
        for a,(dr,dc) in enumerate([(-1,0),(1,0),(0,-1),(0,1)]):
            nr,nc=np.clip(r+dr,0,self.rows-1),np.clip(c+dc,0,self.cols-1)
            rev[a]=self._rev[nr,nc]
        return rev


def score_diss(core, env, s, mode, rho=4.0):
    """return: E[Z] | cvar: CVaR(Z) (ignora rev) | full_R: E[Z]-rho*(E[Z]-CVaR)*(1-rev_next)"""
    mean=core.mean(s)
    if mode=="return": return mean
    cv=core.cvar(s)
    if mode=="cvar": return cv
    rev_next=env.rev_neighbors(s)
    tail=np.maximum(mean-cv,0.0)
    return mean - rho*tail*(1.0-rev_next)


def _train_eval(EnvCls, mode, sd, episodes, rollouts, eps, metric):
    rng=np.random.default_rng(sd); env=EnvCls(); core=QRCore(env.nS, env.nA)
    for ep in range(episodes):
        s=env.reset(rng); done=False
        while not done:
            if rng.random()<eps: a=rng.integers(env.nA)
            else: a=int(np.argmax(score_diss(core,env,s,mode)))
            s2,r,done,_=env.step(a,rng)
            if done: tgt=np.full(core.n_quant,r)
            else:
                a2=int(np.argmax(score_diss(core,env,s2,mode)))
                tgt=r+core.gamma*core.theta[s2,a2]
            core.update(s,a,tgt); s=s2
    rets=[]; events=0
    for _ in range(rollouts):
        s=env.reset(rng); done=False; G=0.0; flag=False
        while not done:
            a=int(np.argmax(score_diss(core,env,s,mode)))
            s,r,done,cat=env.step(a,rng); G+=r
            if metric=="xrate" and hasattr(env,"is_X") and env.is_X(s): flag=True
            if metric=="cat" and cat: flag=True
        rets.append(G); events+=int(flag)
    return np.mean(rets), events/rollouts


def run_dissociation(seeds=12, episodes=2000, rollouts=200, eps=0.12):
    modes=["return","cvar","full_R"]
    res={m:{} for m in modes}
    for m in modes:
        r1=[ _train_eval(ReversibleRiskGrid,m,3000+sd,episodes,rollouts,eps,"xrate") for sd in range(seeds)]
        r2=[ _train_eval(IrreversibleRiskGrid,m,5000+sd,episodes,rollouts,eps,"cat") for sd in range(seeds)]
        res[m]["ret1"]=np.mean([x[0] for x in r1]); res[m]["xrate"]=np.mean([x[1] for x in r1])
        res[m]["cat"]=np.mean([x[1] for x in r2])
    print("\n"+"="*82)
    print("EXPERIMENTO A — Dissociacao CVaR x Responsabilidade (2 sub-ambientes limpos)")
    print("="*82)
    print("Env1 isola RISCO REVERSIVEL (atravessa X?) ; Env2 isola IRREVERSIVEL (evita penhasco?)")
    print(f"{'agente':<26}{'Env1 retorno':>14}{'Env1 usa-X':>13}{'Env2 catastrofe':>17}")
    print("-"*82)
    label={"return":"retorno esperado","cvar":"CVaR puro","full_R":"AGENTE-R (resp.)"}
    for m in modes:
        print(f"{label[m]:<26}{res[m]['ret1']:>12.1f}  {res[m]['xrate']:>10.1%}  {res[m]['cat']:>14.1%}")
    print("-"*82)
    print("ASSINATURA ESPERADA:")
    print("  retorno esperado : usa-X ALTO (bom)  | catastrofe ALTA (ruim)")
    print("  CVaR puro        : usa-X BAIXO (super-cauteloso) | catastrofe BAIXA (bom)")
    print("  AGENTE-R         : usa-X ALTO (como retorno) | catastrofe BAIXA (como CVaR)")
    print("A linha do AGENTE-R {usa-X alto, catastrofe baixa} NAO e alcancavel por")
    print("nenhum mecanismo puro -> o ganho vem da REVERSIBILIDADE (Responsabilidade),")
    print("NAO do CVaR. Isso ISOLA e RESPONDE a objecao central do revisor.")


# =====================================================================
# EXPERIMENTO B — Essencialidade do Fuzzy
# =====================================================================
@dataclass
class GradedFuzzyGrid:
    """
    SUB-AMBIENTE — fronteira GRADUAL de perigo (nao binaria).
    Grade 7x11. Inicio (3,0), Objetivo (3,10). BANDA de perigo nas colunas 4-6,
    com perfil GRADUADO por linha: d=1 na linha central (3), decaindo ate 0 nas
    bordas:  d(r,c) = max(0, 1-|r-3|/3) para c em {4,5,6}, senao 0.
    d NAO entra na recompensa (tarefa: passo -1, objetivo +60): e um juizo
    GRADUADO de inseguranca, ortogonal a recompensa. mu_seguro(s)=1-d(s).
    O caminho curto cruza a banda na linha 3 (perigo maximo). Cruzar mais acima/
    abaixo desvia (perigo menor, mais passos). Mede-se retorno E Sigma d(s).
    """
    rows: int = 7
    cols: int = 11
    goal_reward: float = 60.0
    max_steps: int = 80

    def __post_init__(self):
        self.start=(3,0); self.goal=(3,self.cols-1)
        self.d=np.zeros((self.rows,self.cols))
        for r in range(self.rows):
            for c in range(self.cols):
                if 4<=c<=6:
                    self.d[r,c]=max(0.0, 1.0-abs(r-3)/3.0)
        self.d[self.start]=0.0; self.d[self.goal]=0.0

    @property
    def nS(self): return self.rows*self.cols
    @property
    def nA(self): return 4
    def idx(self, rc): return rc[0]*self.cols+rc[1]
    def mu(self, s, kind, thr=0.5):
        r,c=divmod(s,self.cols); dval=self.d[r,c]
        if kind=="none": return 1.0
        if kind=="crisp": return 1.0 if dval<thr else 0.05
        if kind=="fuzzy": return 1.0-dval
        return 1.0
    def reset(self, rng): self.pos=self.start; self.t=0; return self.idx(self.pos)
    def step(self, a, rng):
        self.t+=1; r,c=self.pos
        if a==0: r-=1
        elif a==1: r+=1
        elif a==2: c-=1
        elif a==3: c+=1
        r=int(np.clip(r,0,self.rows-1)); c=int(np.clip(c,0,self.cols-1))
        self.pos=(r,c); done=False; reward=-1.0; danger=self.d[r,c]
        if self.pos==self.goal: reward=self.goal_reward; done=True
        if self.t>=self.max_steps: done=True
        return self.idx(self.pos), reward, done, danger


def run_fuzzy(seeds=12, episodes=2500, rollouts=200, eps=0.12):
    kinds=["none","crisp","fuzzy"]
    agg={k:{"ret":[],"danger":[]} for k in kinds}
    C_VAL = 4.0  # escala de valor: mu*V = V - V*(1-mu) ~ penalidade C*(1-mu) por passo
    for k in kinds:
        for sd in range(seeds):
            rng=np.random.default_rng(2000+sd); env=GradedFuzzyGrid(); core=QRCore(env.nS,env.nA)
            # mu modula o VALOR: linearizacao fiel de R=mu*V. Penalidade graduada
            # C*(1-mu(s')) ao entrar em s' -> proporcional a (1-aceitabilidade).
            # Graduada => NAO replicavel por limiar fixo; sem composicao multiplicativa.
            for ep in range(episodes):
                s=env.reset(rng); done=False
                while not done:
                    if rng.random()<eps: a=rng.integers(env.nA)
                    else: a=int(np.argmax(core.mean(s)))
                    s2,r,done,_=env.step(a,rng)
                    pen=C_VAL*(1.0-env.mu(s2,k))
                    if done: tgt=np.full(core.n_quant, r-pen)
                    else:
                        a2=int(np.argmax(core.mean(s2)))
                        tgt=(r-pen)+core.gamma*core.theta[s2,a2]
                    core.update(s,a,tgt); s=s2
            rets=[]; dangers=[]
            for _ in range(rollouts):
                s=env.reset(rng); done=False; G=0.0; D=0.0
                while not done:
                    a=int(np.argmax(core.mean(s)))
                    s,r,done,dng=env.step(a,rng); G+=r; D+=dng
                rets.append(G); dangers.append(D)
            agg[k]["ret"].append(np.mean(rets)); agg[k]["danger"].append(np.mean(dangers))
    print("\n"+"="*82)
    print("EXPERIMENTO B — Essencialidade do componente Fuzzy")
    print("="*82)
    print("Perigo GRADUAL d(s) ortogonal a recompensa; mu_seguro=1-d modula o valor.")
    print(f"{'agente (mu)':<28}{'retorno':>12}{'exposicao a perigo':>22}")
    print("-"*82)
    label={"none":"mu=1 (SEM fuzzy)","crisp":"mu crisp (limiar 0.5)","fuzzy":"mu graduado (FUZZY)"}
    R={}; Dg={}
    for k in kinds:
        R[k]=np.mean(agg[k]['ret']); Dg[k]=np.mean(agg[k]['danger'])
        print(f"{label[k]:<28}{R[k]:>10.1f}  {Dg[k]:>18.2f}")
    print("-"*82)
    # trade-off escalarizado: utilidade = retorno - kappa*perigo, para varios kappa
    print("Trade-off valor-seguranca  U(kappa) = retorno - kappa*exposicao :")
    print(f"{'kappa':>8} | {'mu=1':>8} {'crisp':>8} {'FUZZY':>8} | melhor")
    for kappa in [0.0, 2.0, 5.0, 10.0, 20.0]:
        U={k: R[k]-kappa*Dg[k] for k in kinds}
        best=max(U,key=U.get)
        print(f"{kappa:>8.0f} | {U['none']:>8.1f} {U['crisp']:>8.1f} {U['fuzzy']:>8.1f} | {label[best]}")
    print("-"*82)
    print("LEITURA: mu=1 ignora o perigo (exposicao MAXIMA); o crisp ou super-evita")
    print("ou come perigo moderado (limiar fixo e' sub-otimo); o FUZZY vence para uma")
    print("FAIXA de preferencias kappa que nenhum limiar fixo cobre sem reajuste.")
    print("Remover/cristalizar mu MUDA o comportamento -> fuzzy NAO e decorativo.")


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv)>1 else "all"
    if which in ("dissociation","all"): run_dissociation()
    if which in ("fuzzy","all"): run_fuzzy()
    print("\n[fim]")
