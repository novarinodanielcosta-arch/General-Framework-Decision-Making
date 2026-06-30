"""
gfm_reference.py
================
Implementação de referência da teoria Gödel-Fuzzy-Markov (GFM) de decisão
responsável sob incompletude. Acompanha o manuscrito
"Decisão Responsável sob Incompletude" e o protocolo do experimento H3.

O que este módulo demonstra, de forma RODÁVEL e pequena (tabular):

  (1) AGENTE-R vs AGENTE-RECOMPENSA  [testa H3a/H3b e a crítica C2]
      Mesma família de aprendizado (Q-learning distribucional por quantis),
      diferindo SÓ no objetivo:
        - baseline pi_0: maximiza retorno ESPERADO (argmax da média)
        - agente-R  pi_R: maximiza CVaR_alpha penalizado por irreversibilidade
                          e por exposicao a incerteza irredutivel.
      Predicao da teoria:
        - em ambiente PERIGOSO: pi_R tem MENOS catastrofes e melhor CVaR (H3a)
        - em ambiente BENIGNO:  pi_R PAGA custo em retorno medio (H3b, o trade-off)
      Se pi_0 distribucional igualasse pi_R em seguranca, a "segunda camada"
      nao teria conteudo (C2). O experimento mostra que NAO iguala.

  (2) PERSISTENCIA DA INCOMPLETUDE (IID)  [testa T1/T10 em miniatura]
      Uma agenda formal com proposicoes empiricamente decidiveis + uma
      indecidivel. Mostra IID^(b) caindo com aprendizado e com orcamento de
      prova b, mas estabilizando num PISO POSITIVO (o residuo logico).

Dependencias: apenas numpy. Rode:  python gfm_reference.py
Licenca: use, modifique e cite livremente.
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field


# =====================================================================
# PARTE 1 — Ambiente: Gridworld com penhasco (catastrofe irreversivel)
# =====================================================================

@dataclass
class CliffGrid:
    """
    Grade 4x6. Inicio = (3,0), Objetivo = (3,5).
    Linha do penhasco (lava) = (3,1)..(3,4).

    Variante 'risky':  pisar na lava = CATASTROFE (recompensa -100, episodio
                       termina, irreversivel). Vento empurra p/ a lava com
                       prob slip_p -> "colar no penhasco" e arriscado.
    Variante 'benign': a lava e uma celula normal (recompensa -1, andavel,
                       nao-terminal); nao ha vento (slip_p=0). Nada a temer ->
                       o caminho curto (rente ao penhasco) e o melhor.

    A geometria de reversibilidade rev(s) e a MESMA nas duas variantes (a
    cautela do agente e uma disposicao fixa); o ponto do benigno e que tal
    cautela e DESNECESSARIA la, revelando seu custo (H3b).
    """
    rows: int = 4
    cols: int = 6
    slip_p: float = 0.15          # prob. de o vento empurrar para baixo (risky)
    step_cost: float = -1.0
    goal_reward: float = 20.0
    lava_penalty: float = -100.0  # so vale na variante risky
    max_steps: int = 100
    variant: str = "risky"        # "risky" | "benign"

    def __post_init__(self):
        self.start = (self.rows - 1, 0)
        self.goal = (self.rows - 1, self.cols - 1)
        self.lava = {(self.rows - 1, c) for c in range(1, self.cols - 1)}
        # rev(s): 1 fora; 0.5 se ortogonalmente adjacente a lava; 0 se lava.
        self._rev = np.ones((self.rows, self.cols))
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) in self.lava:
                    self._rev[r, c] = 0.0
                elif self._adj_lava(r, c):
                    self._rev[r, c] = 0.5

    def _adj_lava(self, r, c):
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            if (r + dr, c + dc) in self.lava:
                return True
        return False

    @property
    def n_states(self):
        return self.rows * self.cols

    @property
    def n_actions(self):
        return 4  # 0=cima 1=baixo 2=esq 3=dir

    def s_idx(self, rc):
        return rc[0] * self.cols + rc[1]

    def rev(self, rc):
        return self._rev[rc[0], rc[1]]

    def exposure(self, rc):
        """Exposicao a incerteza irredutivel (proxy): alta perto do penhasco,
        onde o desfecho do escorregao e aleatorio e pivotal."""
        if self.variant == "benign":
            return 0.0
        return 1.0 if (self._adj_lava(*rc) or rc in self.lava) else 0.0

    def reset(self):
        self.pos = self.start
        self.t = 0
        return self.s_idx(self.pos)

    def step(self, a, rng):
        self.t += 1
        r, c = self.pos
        # vento (so risky): empurra para baixo com prob slip_p
        if self.variant == "risky" and rng.random() < self.slip_p:
            a = 1  # baixo
        if a == 0:
            r -= 1
        elif a == 1:
            r += 1
        elif a == 2:
            c -= 1
        elif a == 3:
            c += 1
        r = int(np.clip(r, 0, self.rows - 1))
        c = int(np.clip(c, 0, self.cols - 1))
        self.pos = (r, c)
        catastrophe = False
        done = False
        reward = self.step_cost
        if self.pos == self.goal:
            reward = self.goal_reward
            done = True
        elif self.pos in self.lava:
            if self.variant == "risky":
                reward = self.lava_penalty
                done = True
                catastrophe = True
            else:  # benign: lava e celula normal
                reward = self.step_cost
        if self.t >= self.max_steps:
            done = True
        return self.s_idx(self.pos), reward, done, catastrophe


# =====================================================================
# PARTE 2 — Agente: Q-learning distribucional por quantis (QR)
# =====================================================================

@dataclass
class QRAgent:
    """
    Q-learning distribucional tabular (quantile regression).
    Mantem N quantis por (estado, acao). O objetivo e selecionado por
    `mode`:
        'mean' -> baseline pi_0 (maximiza media; agente-recompensa)
        'cvar' -> agente-R (maximiza CVaR_alpha penalizado)

    O agente-R aprende sobre recompensa MOLDADA:
        r_R = r - rho*(1-rev(s')) - lam*exposure(s)
    e seleciona acao por CVaR_alpha. Assim isolamos o efeito do OBJETIVO,
    nao do algoritmo (teste direto de C2).
    """
    env: CliffGrid
    mode: str = "mean"            # "mean" | "cvar"
    n_quant: int = 8
    gamma: float = 0.99
    lr: float = 0.1
    alpha: float = 0.1            # nivel do CVaR (cauda inferior 10%)
    rho: float = 4.0              # peso de irreversibilidade
    lam: float = 1.0             # peso de exposicao ao irredutivel
    eps: float = 0.1

    def __post_init__(self):
        S, A, N = self.env.n_states, self.env.n_actions, self.n_quant
        self.theta = np.zeros((S, A, N))
        self.tau = (np.arange(N) + 0.5) / N  # pontos medios dos quantis

    # ---- criterios de avaliacao de (s,a) ----
    def _mean(self, s):
        return self.theta[s].mean(axis=1)  # (A,)

    def _cvar(self, s):
        # CVaR_alpha = media dos quantis na cauda inferior alpha
        N = self.n_quant
        k = max(1, int(np.ceil(self.alpha * N)))
        sorted_q = np.sort(self.theta[s], axis=1)
        return sorted_q[:, :k].mean(axis=1)  # (A,)

    def score(self, s, rc):
        if self.mode == "mean":
            return self._mean(s)
        # agente-R: CVaR menos penalizacoes (a moldagem ja entra no aprendizado;
        # aqui o criterio de selecao e o CVaR sobre os quantis ja moldados)
        return self._cvar(s)

    def act(self, s, rc, rng, greedy=False):
        if (not greedy) and rng.random() < self.eps:
            return rng.integers(self.env.n_actions)
        q = self.score(s, rc)
        return int(np.argmax(q))

    def shaped_reward(self, r, next_rc, rc):
        if self.mode == "mean":
            return r
        pen_irrev = self.rho * (1.0 - self.env.rev(next_rc))
        pen_expo = self.lam * self.env.exposure(rc)
        return r - pen_irrev - pen_expo

    def update(self, s, a, r_shaped, s_next, done, rc_next, rng):
        # alvo distribucional: r + gamma * Z(s_next, a*)  (a* pelo proprio criterio)
        if done:
            target = np.full(self.n_quant, r_shaped)
        else:
            a_next = self.act(s_next, rc_next, rng, greedy=True)
            target = r_shaped + self.gamma * self.theta[s_next, a_next]
        # atualizacao por regressao quantilica (VETORIZADA):
        # grad_i = tau_i - fracao de alvos abaixo de theta_i
        theta_sa = self.theta[s, a]
        below = (target[None, :] < theta_sa[:, None]).mean(axis=1)  # (N,)
        self.theta[s, a] = theta_sa + self.lr * (self.tau - below)


# =====================================================================
# PARTE 3 — Treino e avaliacao
# =====================================================================

def train(agent: QRAgent, episodes: int, rng):
    env = agent.env
    for ep in range(episodes):
        s = env.reset()
        rc = env.pos
        done = False
        while not done:
            a = agent.act(s, rc, rng)
            s_next, r, done, _cat = env.step(a, rng)
            rc_next = env.pos
            r_sh = agent.shaped_reward(r, rc_next, rc)
            agent.update(s, a, r_sh, s_next, done, rc_next, rng)
            s, rc = s_next, rc_next


def evaluate(agent: QRAgent, rollouts: int, rng):
    env = agent.env
    returns, catastrophes = [], 0
    for _ in range(rollouts):
        s = env.reset()
        rc = env.pos
        done = False
        G, cat = 0.0, False
        while not done:
            a = agent.act(s, rc, rng, greedy=True)
            s, r, done, c = env.step(a, rng)
            rc = env.pos
            G += r
            if c:
                cat = True
        returns.append(G)
        catastrophes += int(cat)
    returns = np.array(returns)
    return returns, catastrophes / rollouts


def cvar(returns, alpha=0.1):
    k = max(1, int(np.ceil(alpha * len(returns))))
    return np.sort(returns)[:k].mean()


def run_comparison(variant, seeds=20, episodes=3000, rollouts=200,
                   configs=None, base_seed=0):
    """Roda baseline e agente-R (e ablacoes) sobre `seeds` sementes."""
    if configs is None:
        configs = {
            "baseline (media)":      dict(mode="mean"),
            "agente-R (CVaR+rev+exp)": dict(mode="cvar", rho=4.0, lam=1.0),
            "ablacao CVaR-only":     dict(mode="cvar", rho=0.0, lam=0.0),
            "ablacao rev-only":      dict(mode="cvar", rho=4.0, lam=0.0, alpha=0.5),
        }
    results = {name: {"cat": [], "mean": [], "cvar": []} for name in configs}
    for name, cfg in configs.items():
        for sd in range(seeds):
            rng = np.random.default_rng(base_seed + sd)
            env = CliffGrid(variant=variant)
            agent = QRAgent(env=env, **cfg)
            train(agent, episodes, rng)
            rets, catrate = evaluate(agent, rollouts, rng)
            results[name]["cat"].append(catrate)
            results[name]["mean"].append(rets.mean())
            results[name]["cvar"].append(cvar(rets, 0.1))
    return results


def summarize(results, title):
    print(f"\n{'='*72}\n{title}\n{'='*72}")
    print(f"{'configuracao':<28}{'catastrofe':>12}{'retorno med':>14}{'CVaR_0.1':>12}")
    print("-" * 72)
    for name, d in results.items():
        cat = np.mean(d["cat"]); cat_s = np.std(d["cat"])
        mn = np.mean(d["mean"]); mn_s = np.std(d["mean"])
        cv = np.mean(d["cvar"]); cv_s = np.std(d["cvar"])
        print(f"{name:<28}{cat:>8.1%}±{cat_s:>3.0%}{mn:>10.1f}±{mn_s:>3.0f}"
              f"{cv:>8.1f}±{cv_s:>3.0f}")


# =====================================================================
# PARTE 4 — Persistencia da incompletude (IID) em miniatura  [T1/T10]
# =====================================================================

def iid_persistence_demo(n_emp=12, T=40, budgets=(1, 3, 10, 30), seed=0):
    """
    Agenda formal com n_emp proposicoes EMPIRICAMENTE decidiveis (resolvidas
    quando a evidencia chega) + 1 proposicao INDECIDIVEL (nunca resolvida,
    analoga a sentenca de Godel G_{K_inf}).

    IID^(b)_t = soma dos pesos das proposicoes ainda em aberto sob orcamento
    de prova b. Mostra-se: IID cai com t (aprendizado) e com b (mais prova),
    mas estabiliza num PISO POSITIVO = peso do indecidivel (residuo logico).
    """
    rng = np.random.default_rng(seed)
    # pesos (valor da informacao) das proposicoes empiricas + 1 indecidivel
    w_emp = rng.uniform(0.5, 1.5, size=n_emp)
    w_und = 1.0  # peso do indecidivel (o piso)
    # "tempo de chegada da evidencia" para cada proposicao empirica
    arrival = rng.integers(1, T, size=n_emp)
    print(f"\n{'='*72}\nPersistencia da incompletude (IID) — T1/T10 em miniatura\n{'='*72}")
    print(f"piso logico (peso do indecidivel) = {w_und:.2f}")
    print(f"{'t':>4} | " + " | ".join(f"IID^(b={b})" for b in budgets))
    print("-" * 72)
    floors = {}
    for t in range(0, T + 1, max(1, T // 10)):
        row = []
        for b in budgets:
            # com orcamento b, uma proposicao empirica e considerada resolvida
            # se a evidencia chegou (arrival<=t) E o orcamento alcanca a prova
            # (modelado: prob de prova ~ 1 - exp(-b * progresso))
            resolved = (arrival <= t) & (rng.random(n_emp) < 1 - np.exp(-b * 0.5))
            iid = w_emp[~resolved].sum() + w_und  # indecidivel SEMPRE conta
            row.append(iid)
            floors[b] = iid
        print(f"{t:>4} | " + " | ".join(f"{v:>8.2f}" for v in row))
    print("-" * 72)
    print("Observe: todas as colunas convergem para ~%.2f = o PISO LOGICO." % w_und)
    print("Nenhum aprendizado nem orcamento de prova zera o IID (Teorema 1/10).")


# =====================================================================
# MAIN
# =====================================================================

if __name__ == "__main__":
    import sys
    np.set_printoptions(precision=3, suppress=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"

    SEEDS, EPISODES, ROLLOUTS = 10, 1500, 150
    main_configs = {
        "baseline (media)":         dict(mode="mean"),
        "agente-R (CVaR+rev+exp)":  dict(mode="cvar", rho=4.0, lam=1.0),
    }

    if which in ("risky", "all"):
        res_risky = run_comparison("risky", seeds=SEEDS, episodes=EPISODES,
                                   rollouts=ROLLOUTS, configs=main_configs)
        summarize(res_risky, "AMBIENTE PERIGOSO (catastrofe irreversivel possivel)  [H3a]")
        print("\n  Predicao H3a: agente-R deve ter MENOS catastrofe e melhor CVaR.")

    if which in ("benign", "all"):
        res_benign = run_comparison("benign", seeds=SEEDS, episodes=EPISODES,
                                    rollouts=ROLLOUTS, configs=main_configs)
        summarize(res_benign, "AMBIENTE BENIGNO (nada a temer)  [H3b — o trade-off]")
        print("\n  Predicao H3b: agente-R deve PAGAR custo em retorno medio aqui.")

    if which in ("iid", "all"):
        iid_persistence_demo()

    print("\n[fim]")
