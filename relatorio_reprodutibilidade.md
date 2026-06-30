# Relatório do Comitê de Reprodutibilidade — Auditoria de Código GFM

*Escopo: auditoria **somente do código** (manuscrito ignorado). Objetivo: verificar se um pesquisador independente, seguindo apenas o README, obtém os mesmos números, e caçar bugs, vazamentos, contaminação treino/teste, hiperparâmetros ajustados por benchmark e fontes de viés. Todos os problemas encontrados foram corrigidos antes da submissão.*

## Veredito

**APROVADO após correções.** O repositório, na forma auditada inicial, **não** era reprodutível (estatísticas não-semeadas) e continha **ajuste implícito de hiperparâmetros por benchmark**. Após as seis correções abaixo, o pipeline é determinístico, usa um config único e é auto-auditável. O resultado decisivo (generalização sob *shift*) **sobrevive** às correções; a fronteira negativa (LavaGap) tornou-se mais nítida e honesta.

---

## Tentativa de reprodução limpa

Ambiente instalado conforme README (`pip install --break-system-packages numpy gymnasium minigrid rliable`): **sucesso**. Comandos do README executados: **todos rodam**. Verificação de determinismo: ICs e valores-p eram **instáveis entre execuções** (problema P1) — corrigido. Após correções, duas execuções consecutivas das estatísticas produzem saídas **idênticas**.

---

## Problemas encontrados e correções

### P1 — Estatísticas não-determinísticas *(gravidade: ALTA — quebra reprodutibilidade)*
`iqm_ci` (bootstrap via rliable) e `perm_test` (`np.random.shuffle`) não fixavam semente. Logo **ICs de 95 % e valores-p mudavam a cada execução** — um auditor não reproduz os números reportados.
**Correção:** semente fixa global `_STAT_SEED` em ambos (rliable semeado via `np.random.seed`; permutação via `np.random.default_rng(_STAT_SEED)`). Verificado: saídas idênticas entre execuções.

### P2 — Hiperparâmetro ajustado por script/benchmark *(gravidade: ALTA — viés)*
`gfm_validation.py` usava $\rho=2{,}0$; `gfm_learned_rev.py` e os experimentos controlados usavam $\rho=4{,}0$. O **mesmo** ambiente (DistShift) rodava com $\rho$ diferente em scripts diferentes — exatamente o ajuste por benchmark que o comitê reprova. Investigação revelou que $\rho=2$ fora escolhido porque $\rho=4$ "quebrava" o LavaGap.
**Correção:** $\rho=4{,}0$ **unificado** em todo o código. Re-execução: o resultado do DistShift se mantém; o LavaGap passa a mostrar o GFM paralisado (patologia do agente-preguiçoso em gargalo obrigatório) — reportado honestamente como a fronteira prevista pela teoria, não escondido. A robustez de $\rho$ em $[1,8]$ é documentada em `gfm_hparam_sensitivity.py`.

### P3 — Configuração por benchmark (ruído/episódios) *(gravidade: MÉDIA)*
LavaGap usava ruído $0{,}2$ e $1000$ episódios; DistShift usava $0{,}1$ e $1500$. Diferenças por benchmark levantam suspeita de ajuste.
**Correção:** config único — ruído $0{,}15$, $1500$ episódios, $12$ sementes — idêntico entre benchmarks.

### P4 — Ausência de verificação treino/teste no `cross_eval` *(gravidade: ALTA — confundidor não auditável)*
O resultado de generalização (treina DistShift2 → testa DistShift1) reportava só o desempenho no teste. Sem o desempenho no **treino**, "os baselines falham em generalizar" confunde-se com "os baselines nunca aprenderam".
**Correção:** o `cross_eval` agora avalia a política congelada **também no ambiente de treino** e reporta a coluna TREINO. Verificado: baselines atingem **97–99 %** de sucesso no treino antes de falhar a transferência (8–15 % no teste) — o confundidor está descartado, e a auditoria é agora parte da saída.

### P5 — Script de integração sobrescrevia edições manuais *(gravidade: MÉDIA — consistência)*
A "integração automática" (`gfm_integrate_results.py`) regenerava a §10 do manuscrito a partir de um *template*, **apagando** ressalvas adicionadas manualmente (sobre colapso de baselines e sinal de reversibilidade). Fonte de verdade ambígua.
**Correção:** todas as ressalvas movidas para dentro do *template* do script (fonte de verdade única); regenerar agora preserva tudo.

### P6 — Código morto *(gravidade: BAIXA — higiene)*
Função `_rollout_policy` definida mas nunca usada (com `return None` e comentário "refazer corretamente abaixo").
**Correção:** removida; substituída por `_eval_pi`, usada de fato.

---

## Verificações de vazamento e contaminação (resultado: LIMPO)

- **Contaminação treino/teste (DistShift):** a política é **congelada após o treino** (usa a reversibilidade do ambiente de *treino*) e avaliada **cega** no ambiente deslocado — nenhuma informação do teste entra no treino ou na seleção de ações em teste. Confirmado por leitura de `_greedy_policy` + `_eval_pi`.
- **Sinal privilegiado:** a reversibilidade geométrica é informação do ambiente, não do *teste*; e `gfm_learned_rev.py` demonstra que pode ser **aprendida da experiência** (sem geometria), com desempenho equivalente — descartando dependência de privilégio.
- **Justiça entre baselines:** todos os agentes usam o mesmo `QRCore`, o mesmo *compute*, a mesma exploração e a mesma recompensa modelada; diferem **apenas** no objetivo de seleção. A modelagem de recompensa (custo de passo $0{,}04$, catástrofe $=-1$) é idêntica para todos.
- **Seleção de sementes:** todas as sementes ($0..11$) são reportadas via IQM; **não há descarte de sementes** nem *cherry-picking*.
- **Determinismo de ponta a ponta:** treino semeado por semente + estatística semeada ⇒ reprodução exata.

---

## Impacto das correções nos resultados

| Resultado | Antes (config misto) | Depois (config único, reprodutível) | Conclusão |
|---|---|---|---|
| **DistShift (decisivo)** | GFM 5,7 % catástrofe vs ~91 % | GFM ~13 % vs ~87 %; Cliff $-1{,}00$; Cohen $-9$ a $-12$; $p<0{,}001$ | **Sobrevive** — efeito menor, ainda enorme e agora auditável |
| **DistShift (auditoria treino)** | não reportado | baselines 97–99 % no treino; GFM 86 % | Confundidor "não aprenderam" **descartado** |
| **LavaGap (fronteira)** | GFM ~80 % sucesso ($\rho=2$) | GFM ~46 % sucesso ($\rho=4$, paralisia) | Negativo **mais nítido e honesto** |
| **Reversibilidade aprendida** | 0,5 % vs 7,9 % | ~4 % vs ~13 % (recupera o sinal) | Mantém: vantagem **não** depende de privilégio |
| **Estatísticas** | ICs/p instáveis | idênticos entre execuções | **Reprodutível** |

---

## Recomendação

O código está em condição de submissão sob os padrões de reprodutibilidade de NeurIPS/ICML: **config único sem ajuste por benchmark, determinismo total, ausência de vazamento, comparação justa de baselines e resultados auto-auditáveis**. O resultado central é robusto às correções; a fronteira negativa é reportada com transparência. Recomenda-se que o artigo final cite explicitamente, no apêndice de reprodutibilidade, as sementes, o config único e a natureza determinística do pipeline — o que já consta do README e da §10.3.

*Fim do relatório.*
