# Pacote de Validação GFM — Índice e Guia de Reprodução

Este pacote reúne a teoria GFM em condição de submissão, a evidência empírica executada e a simulação de revisão. Todos os resultados numéricos provêm de execuções efetivas; abaixo, os comandos exatos para reproduzi-los.

## Mapa dos artefatos

| Arquivo | O que é |
|---|---|
| `manuscrito_submissao.md` | Manuscrito de submissão (12 seções + Apêndice A), com §10 = validação empírica executada. Afirmações já calibradas às correções de revisão (C1–C6). |
| `dossie_robustez_revisao.md` | Dossiê de fortalecimento: Teorema A (Não-Trivialidade do Fuzzy), Teorema B (Estimador do IID), planos de benchmark/baseline, e a operacionalização do IID. |
| `simulacao_revisao_pares.md` | Revisão por pares simulada (3 pareceristas + Editor) e resposta dos autores com as correções indispensáveis. |
| `gfm_isolation_experiments.py` | Experimentos controlados: dissociação CVaR×Responsabilidade e F1 (essencialidade do fuzzy). |
| `gfm_fuzzy_experiments.py` | F2 (reversibilidade graduada) e F3 (vagueza × probabilidade, Teorema 3b comportamental). |
| `gfm_validation.py` | Validação externa: agente GFM inalterado no MiniGrid (LavaGap + DistShift), todos os baselines, bateria estatística (IQM/rliable, IC, permutação, Cliff, Cohen). |
| `gfm_hparam_sensitivity.py` | Sensibilidade a $\rho$ e $\alpha$; fronteira segurança-desempenho (Teorema 6). |
| `gfm_integrate_results.py` | Integração automática: regenera a §10 do manuscrito a partir dos `results_*.json`. |
| `results_*.json` | Saídas das execuções (MiniGrid LavaGap e DistShift). |

## Ambiente

```bash
pip install --break-system-packages numpy gymnasium minigrid rliable
```
(Núcleo tabular em numpy; MiniGrid fornece a dinâmica real, extraída para MDP e simulada em numpy para velocidade — fiel e rápido.)

## Reprodutibilidade (auditada) — config único, sem ajuste por benchmark

- **Hiperparâmetros únicos no MiniGrid:** $\rho=4$, ruído de ação $0{,}15$, $1500$ episódios, $12$ sementes ($0..11$), idênticos entre LavaGap e DistShift. Nenhum ajuste por benchmark. A robustez de $\rho$ (faixa $[1,8]$) é mostrada em `gfm_hparam_sensitivity.py`.
- **Determinismo total:** o treino é semeado (`np.random.seed(sd)`); o *bootstrap* (rliable) e o teste de permutação usam semente fixa (`_STAT_SEED`). Rodar duas vezes dá ICs e valores-p **idênticos** — qualquer pesquisador reproduz os mesmos números.
- **Sem vazamento treino/teste:** no DistShift, a política é congelada no treino (rev do treino) e avaliada cega no ambiente deslocado; a coluna TREINO da tabela prova que cada agente aprendeu a tarefa de origem.
- **Recompensa modelada de forma idêntica para todos:** custo de passo $0{,}04$ e catástrofe $=-1$ são aplicados igualmente a todos os agentes (não favorecem o GFM).
- **Baselines no mesmo substrato e compute:** todos usam o mesmo `QRCore`, diferindo só no *objetivo* de seleção (isolamento do efeito do objetivo).

## Reproduzir cada resultado

```bash
# 1. Dissociação CVaR × Responsabilidade (responde "é só CVaR?")
python3 gfm_isolation_experiments.py dissociation
#   -> Agente-R atravessa risco reversível (83.3%, como retorno) E evita
#      irreversível (19.5%, melhor que CVaR). Assinatura inacessível a mecanismo puro.

# 2. F1 — essencialidade do fuzzy
python3 gfm_isolation_experiments.py fuzzy
#   -> mu graduado domina mu=1 e crisp para toda preferência de segurança kappa>=5.

# 3. F3 — vagueza x probabilidade (Teorema 3b comportamental)
python3 gfm_fuzzy_experiments.py f3
#   -> CVaR e fuzzy fazem escolhas OPOSTAS (CVaR evita cauda; fuzzy evita vagueza).

# 4. Validação externa MiniGrid — generalização sob shift (RESULTADO DECISIVO)
python3 gfm_validation.py distshift
#   -> baselines ~87% catastrofe; GFM ~13% (Cliff -1.00, Cohen -9 a -12). H9 confirmada.
#      Reporta TREINO+TESTE (auto-auditoria: baselines aprendem antes de falhar transferencia).

# 5. Validação externa MiniGrid — LavaGap (FRONTEIRA HONESTA)
python3 gfm_validation.py lavagap
#   -> risco inevitável: GFM nao supera (a cautela so custa). Confirma H3b/Teorema 6.

# 6. Sensibilidade de hiperparâmetros
python3 gfm_hparam_sensitivity.py
#   -> efeito robusto em rho em [1,8]; alpha plano. Prudencia mira o irreversivel.

# 7. Reversibilidade APRENDIDA (responde a critica "o sinal e privilegiado?")
python3 gfm_learned_rev.py
#   -> rev aprendida RECUPERA o sinal fornecido: catastrofe no shift ~4% (aprendida)
#      vs ~13% (geometrica) vs ~90% (retorno). A vantagem NAO depende de sinal privilegiado.

# 8. Integrar resultados ao manuscrito
python3 gfm_integrate_results.py     # regenera secao_10_validacao.md a partir dos JSONs
```

## Sumário honesto dos achados

**Confirmado, com evidência executada e tamanho de efeito grande:**
- O ganho do GFM vem da **reversibilidade** (Responsabilidade), não do CVaR — dissociação controlada (§10.1) e replicado no benchmark externo.
- Sob *distribution shift* no MiniGrid, o agente GFM inalterado reduz catástrofe de **~87% para ~13%** (Cliff's $\delta=-1{,}00$, Cohen's $d$ entre $-9$ e $-12$, $p<0{,}001$): segurança que **generaliza**. A coluna de treino prova que os baselines *aprenderam* a tarefa (97–99%) antes de falhar a transferência.
- A vantagem **não depende de sinal privilegiado**: a reversibilidade pode ser **aprendida da experiência** do agente, e *recupera* o desempenho do sinal fornecido — catástrofe no *shift* de **~4% (IQM)** (aprendida) vs. ~13% (fornecida) vs. ~90% (retorno). Responde à crítica W1.4/C5.
- O componente **fuzzy é essencial**: F1 (muda a política, domina limiares fixos) e F3 (responde à vagueza que a probabilidade ignora — Teorema 3b), mais o Teorema A (μ ≠ *reward shaping*).
- Robustez a hiperparâmetros e confirmação do Teorema 6.

**Fronteira honesta (também confirmada):**
- Onde o risco é **inevitável** (LavaGap), o GFM **não** ajuda e a cautela custa — exatamente como a teoria prevê (H3b, Teorema 6). Resultado negativo reportado com destaque, pois *confirma* uma predição.

**Limitações declaradas (não resolvidas aqui):**
- Evidência **tabular** sobre dinâmica MiniGrid real; o teste definitivo de H9 é *deep RL* em escala (Safety-Gymnasium, controle contínuo com restrição de custo) — especificado para *cluster* com GPU.
- O sinal de reversibilidade foi mostrado **aprendível da experiência** (§10.3c, generalizando ainda melhor que o fornecido); resta aprendê-lo sob *reward hacking* adversarial e em escala — não a aprendibilidade em si.
- A ponte do IID formal (Teorema B, buscas de prova sólidas) para o substituto neural por *ensemble* é **heurística [H]**, não teorema.
- F2 (reversibilidade graduada) mostra efeito pequeno quando a irreversibilidade já é saliente na recompensa.

A tese do pacote: a teoria GFM, **com as afirmações calibradas à evidência**, demonstra vantagens reais e reprodutíveis em ambientes padronizados, com fronteiras explícitas — precisa sobre o que mostrou, honesta sobre o que falta.
