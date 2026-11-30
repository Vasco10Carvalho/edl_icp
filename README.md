# edl_icp

Pesos por ponto aprendidos, com incerteza (Evidential Deep Learning, EDL), para o ICP da odometria LiDAR do SuMa++.
Código da dissertação de mestrado: treino das redes, geração dos multiplicadores por ponto, SuMa++ modificado para os
ler, e scripts de corrida e avaliação no KITTI.

> Neste repositório **não** estão: os resultados, os resíduos extraídos, os datasets, nem a variante de pesos por classe
> (lambda / "g_exact"). Ver [O que não está incluído](#o-que-não-está-incluído).

## Ideia

O ICP ponto-a-plano do SuMa++ pesa cada correspondência com `w_S = Huber × C_semantic`. Aqui um multiplicador `m` por
ponto, previsto por uma rede, entra no peso:

```
w = w_S · m                      (variante original)
w = 0.5·w_S + 0.5·w_S·m          (variante combinada: média aritmética, m' = 0.5 + 0.5·m)
```

A rede prevê, para cada ponto do scan, uma distribuição sobre o resíduo ponto-a-plano esperado (bins ordenados) e
`m = clip(R_ref / (R + ε), 0.25, 1.75)`, com `R = Σ_k p̄_k · c_k²`.

### Redes

| nome | rede | origem |
|---|---|---|
| **A** | softmax (controlo), cross-entropy | variante do modelo |
| **B** | EDL (Dirichlet, perda de Sensoy), `m_B = 1 + c_epi·(m − 1)` | variante do modelo |
| **K** | treinada com alvos do KISS-ICP (distância ao plano, ICP ponto-a-ponto), `R_ref` original | fonte dos alvos |
| **C** | a rede K com `R_ref` recalibrado nos pontos vencedores da projeção esférica do SuMa++ | fonte dos alvos |
| **P** | treinada com o resíduo ponto-a-plano do próprio SuMa++ contra o modelo de surfels, no pose GT | fonte dos alvos |

Primeira letra = origem (K, C, P), segunda = variante (A, B): `KA, KB, CA, CB, PA, PB`. `S` é o SuMa++ sem multiplicador.
`S+KA` = SuMa++ com o multiplicador da rede K variante A.

Treino e teste: 4 folds por sequência (F1: 00, 09, 10; F2: 02, 07, 08; F3: 01, 05, 06; F4: 03, 04). Cada sequência
usa o modelo do fold que a exclui. Em cada sequência de treino, os últimos 15 % dos frames (com 50 frames de margem)
são a validação para escolher a época.

### Comparação com a proposta EVORA adaptada à odometria LiDAR

| ideia da proposta | o que implementámos | estado |
|---|---|---|
| Distribuição sobre bins ordenados do resíduo ponto-a-plano | 5 bins: <1.8 cm, 1.8–3.6, 3.6–7.2, 7.2–14.4, >14.4 | igual |
| Evidência e Dirichlet, α = e + 1, p̄ = α/Σα | Modelo B: α = softplus(z) + 1 | igual |
| Peso w = 1/(E[r²] + ε) | m = clip(R_ref/(R + ε), 0.25, 1.75), R = Σ p̄ c_k² (mesma ideia, normalizada e limitada) | adaptado |
| Alvos medidos com a trajetória de referência (GT), não com a pose do ICP | Sim: o resíduo é medido no pose GT (K e C com alvos do KISS-ICP, P com os do SuMa++) | igual |
| Incerteza epistémica por densidade no espaço latente | Distância de Mahalanobis a uma gaussiana ajustada no treino, `c_den = exp(−max(0, m − d95)/d95)` (não é um normalizing flow) | simplificado |
| Combinação aleatório/epistémico | `c_epi = (1 − B/S) · c_den`, `m_B = 1 + c_epi·(m − 1)` | adaptado |
| Perda EMD sobre bins ordenados | Não usada: A usa cross-entropy, B usa a perda EDL de Sensoy (cross-entropy esperada + KL) | não feito |
| Encoder de vizinhança (PointNet++, KPConv, ...) | MLP por ponto sobre 26 entradas: 6 features geométricas (alcance, cos(incidência), curvatura, planaridade, densidade, distância ao k-ésimo vizinho) + one-hot da classe RangeNet | muito mais simples |
| Entradas com informação de correspondência | Não usadas | não feito |
| Baseline de regressão heteroscedástica (NLL gaussiana) | Não feito | não feito |
| Propagar `J_i` e `w_i` para a informação `H` e para `Σ_T` | Não feito | não feito |
| Calibração conformal | Não feito | não feito |

## Estrutura

```
src/edl_icp/            pacote Python: features, perdas EDL/softmax, modelo, pesos, amostragem
scripts/                corridas, extração de resíduos, treino, geração de multiplicadores, avaliação
  p4_*.{sh,py}            pipeline da fase 4 (SuMa++)
  s_combined_*.{sh,py}    experiência da combinação S+sem (corridas, sanidades, tabelas, plots)
  observability/          estudo da salvaguarda de observabilidade
  diagnostics/            diagnóstico das sequências 04 e 00
  eval_kitti.py           avaliador RPE do KITTI (porta do devkit)
configs/                configurações YAML das fases e XML do SuMa++ (configs/suma)
third_party/suma/       SuMa++ (semantic_suma) original + as nossas alterações (ver abaixo)
third_party/rangenet_lib/  RangeNet++
third_party/kiss-icp/   KISS-ICP (linha de base e alvos das redes K e C)
docker/Dockerfile.suma  imagem que compila rangenet_lib e semantic_suma
```

## SuMa++ modificado (`third_party/suma/`)

Base: SuMa++ upstream (`PRBonn/semantic_suma`, commit 531954d). As nossas alterações estão num commit separado, para
se verem com `git show`. Todas estão desligadas por defeito (sem as flags o SuMa++ comporta-se como o original).

| o quê | como se liga |
|---|---|
| Multiplicador por ponto `m` (ficheiro `.mult`, float32 por ponto, ordem do `.bin`; renderizado num anexo extra do framebuffer na mesma passagem com z-buffer) | parâmetro `point_multiplier_dir` no XML (`@ones` = m ≡ 1) |
| Combinação `0.5·w_S + 0.5·w_sem` | `SUMA_COMBINE_WITH_S=1` (`SUMA_COMBINE_ALPHA`, por defeito 0.5) |
| Salvaguarda de observabilidade (se `|n_x| > τ_n` e `m < τ_w`, então `m = max(m, w_floor)`) | `SUMA_OBS_VARIANT=1`, `SUMA_OBS_TAU_N`, `SUMA_OBS_TAU_W`, `SUMA_OBS_W_FLOOR` |
| Dump dos resíduos ponto-a-plano por pixel (pose GT e pose estimada) | `SUMA_DUMP_ICP_DIR`, `SUMA_REF_INCR_FILE`, `SUMA_DUMP_ICP_EVERY` |
| Dump das normais do modelo | `SUMA_DUMP_ICP_NORMALS=1` |
| Dump das labels do RangeNet usadas | `SUMA_DUMP_LABELS_DIR` |
| Corrida sem janela (autoplay, gravação das poses e do tempo, saída no fim) | `SUMA_AUTOPLAY`, `SUMA_SAVE_POSES_PATH`, `SUMA_SAVE_RUNTIME_PATH`, `SUMA_AUTOEXIT_ON_DONE` |

**Validação (seq 04, com loop closure):** com estas alterações e `point_multiplier_dir=@ones`, as poses saem
idênticas ao bit às do SuMa++ da árvore de trabalho do artigo com os pesos por classe desligados (o nosso `S`); e `S+PA`
com a combinação ligada sai idêntico ao bit à corrida anterior. Ou seja, o `S` usado nas experiências é o SuMa++ original
mais as nossas alterações desligadas. Só foi verificado na seq 04 (sem loops).

As poses gravadas são as do pose graph final, otimizado retroativamente. Com loop closure, as trajetórias ficam
deformadas pela otimização. Sem loop closure, usar `close-loops=false` (configs `*_nolc.xml`).

### Compilar

`docker/Dockerfile.suma` espera um contexto de build com `rangenet_lib/` e `semantic_suma/` lado a lado:

```bash
mkdir ctx && cp docker/Dockerfile.suma ctx/Dockerfile
cp -r third_party/rangenet_lib ctx/rangenet_lib
cp -r third_party/suma ctx/semantic_suma
(cd ctx && docker build -t semantic_suma:edl .)
```

Exige GPU NVIDIA (`--gpus all`) e X11 (o visualizador Qt abre mesmo em modo automático).

## Pipeline (fase 4)

1. **Extração dos resíduos** com o SuMa++ instrumentado: `scripts/p4_extract_run.sh` (usa `p4_ref_incr.py` para os
   incrementos de referência).
2. **Dataset de treino**: `scripts/p4_build_dataset.py` (pontos vencedores da projeção que são inliers do ICP no pose GT,
   até 8000 por frame, 1 frame em 5).
3. **Treino por fold**: `scripts/p4_train_fold.py` (redes A e B).
4. **Recalibração do `R_ref`** (redes C): `scripts/p4_recal.py`.
5. **Multiplicadores**: `scripts/p4_make_mult.py A|B --seqs ...` (`--shards` para paralelizar) → `<dir>/<seq>/<scan>.mult`.
   Variante "só baixar": `scripts/p4_dn_mult.py`.
6. **Corridas do SuMa++**: `scripts/p4_run_suma.sh <config.xml> <out_dir> <imagem> <seq...>`, com `MULT_MOUNT=<dir dos .mult>`.
   Combinação S+sem: `scripts/s_combined_run.sh`.
7. **Avaliação**: `scripts/p4_eval.py` e `scripts/eval_kitti.py`. Ordem sempre: translação [%] | rotação [°/100 m], segmentos de
   100 a 800 m, `E = inv(est_delta) @ gt_delta`.

## Notas

- Os caminhos dos scripts (datasets, imagens, diretórios locais) estão fixos para a máquina onde foram escritos
  (`/home/antonio/...`). Ajustar antes de correr.
- Os scripts correm com `bash script.sh` (o disco de rede está montado `noexec`).
- Uma corrida por configuração. O SuMa++ com loop closure não é totalmente reprodutível (o pose graph é assíncrono; nas
  referências só a sequência 02 e a 00 variam entre corridas).

## O que não está incluído

- **Resultados** (tabelas, CSV, plots, relatórios) e **resíduos/datasets** extraídos.
- **Datasets** (SemanticKITTI, RELLIS-3D).
- **Variante de pesos por classe (lambda / "g_exact")** do SuMa++ e as configs `G*.xml`. Os scripts que correm o cenário G
  (por exemplo `p4_baselines.sh`, `p4_nolc.sh`, `p4_pilot.sh`) mencionam-no, mas esta parte não funciona sem essa variante.
- **Diagnósticos do SuMa++ que dependiam do código da árvore de trabalho do artigo**: CSV de tracking por frame
  (`SUMA_TRACKING_DIAGNOSTICS_PATH`) e dump do pose graph (`SUMA_PGO_DUMP_DIR`). Os scripts em `scripts/diagnostics/` e
  `scripts/observability/obs_check.py` precisam deles.
