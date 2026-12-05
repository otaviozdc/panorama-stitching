# Plano de Modularização — Panorama Stitching (FPI)

Dec 5, 2026 · @André Araujo Pigozzi de Araujo

## Visão geral

O pipeline é dividido em duas metades que se encontram num único ponto: a lista de homografias de cada imagem para o referencial do panorama. O Aluno A produz essas homografias; o Aluno B as consome para gerar a imagem final.

| Parte | Responsável | Entrada | Saída | Etapas da proposta |
| --- | --- | --- | --- | --- |
| A — Registro geométrico | Aluno A | Lista de imagens | `RegistrationResult` (homografias para a referência) | 1. Features, 2. Matching + RANSAC, 3. Homografia por DLT/SVD |
| B — Renderização | Aluno B | `RegistrationResult` | Panorama (`np.ndarray`) | 4. Warping + gain compensation + blending |

Escopo adaptado do paper de Brown & Lowe: entram matching por vizinhos mais próximos, RANSAC com DLT, verificação n\_i > α + β·n\_f, componentes conexas, gain compensation e multi-band blending. Ficam como trabalho futuro o bundle adjustment (Levenberg-Marquardt) e o endireitamento automático; no lugar deles, as homografias pareadas são encadeadas até uma imagem de referência central.

Regra do trabalho: OpenCV só para operações fundamentais (I/O, conversão de cor, filtros/convolução, resize, desenho). Ficam proibidos `cv2.Stitcher`, `cv2.findHomography`, `cv2.warpPerspective`, `cv2.remap` e `cv2.detail.*` no pipeline final.

## Estrutura do repositório

Cada aluno é dono de uma pasta; `common/` é compartilhada e só muda com acordo dos dois.

```text
panorama-fpi/
├── main.py                  # CLI: python main.py data/set1 --blend multiband --gain
├── requirements.txt         # numpy, opencv-python, matplotlib, pytest, scipy (opcional: cKDTree)
├── README.md
├── src/
│   ├── common/              # COMPARTILHADO — muda só com acordo
│   │   ├── types.py         # RegistrationResult, Features, Matches, convenções
│   │   ├── io.py            # load_images (BGR→RGB, float32), save_image (RGB→BGR)
│   │   └── geometry.py      # to_homogeneous, from_homogeneous, apply_h
│   ├── registration/        # PARTE A — Aluno A
│   │   ├── features.py
│   │   ├── matching.py
│   │   ├── homography.py
│   │   ├── ransac.py
│   │   ├── graph.py
│   │   └── __init__.py      # register(...)
│   └── rendering/           # PARTE B — Aluno B
│       ├── canvas.py
│       ├── warp.py
│       ├── cylindrical.py   # opcional
│       ├── gain.py
│       ├── pyramid.py
│       ├── blending.py
│       ├── crop.py
│       └── __init__.py      # render(...)
├── tests/
│   ├── test_homography.py  test_ransac.py  test_features.py  test_graph.py     # A
│   └── test_warp.py  test_pyramid.py  test_blending.py  test_gain.py           # B
├── tools/
│   ├── make_synthetic.py    # recorta imagem grande em pedaços com H conhecidas
│   ├── make_mock.py         # SÓ DEV: usa cv2.findHomography p/ gerar .npz mock
│   └── viz.py               # desenha matches/inliers, grafo de imagens
├── data/                    # set1/, set2/, set_exposure/, synthetic/ (fotos fora do git se grandes)
└── results/                 # figuras e panoramas do relatório
```

## Contrato de interface

Este arquivo é escrito na Semana 1, assinado pelos dois e congelado. Qualquer mudança depois disso exige PR revisado pelos dois.

Convenções:

- **Imagens:** `np.ndarray` float32 em \[0, 1\], shape (H, W, 3), RGB. A conversão BGR↔RGB acontece só em `common/io.py`.
- **Pontos:** array (N, 2) em (x, y) = (coluna, linha), float64. Homogêneas: (3, N).
- **Homografia:** `H_i` mapeia pixels da imagem i para o referencial do panorama: p\_ref \~ H\_i · p\_i. Sempre float64 (3, 3), normalizada com H\[2, 2\] = 1. A imagem de referência tem H = identidade.
- **Pareadas:** `H_ij` mapeia imagem j → imagem i (p\_i \~ H\_ij · p\_j), como no paper.
- **Origem:** o referencial do panorama pode ter coordenadas negativas; o offset do canvas é responsabilidade da Parte B.

```python
# src/common/types.py
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
import json
import numpy as np

Image = np.ndarray        # float32, (H, W, 3), RGB, [0, 1]
Points = np.ndarray       # float64, (N, 2), (x, y)
Homography = np.ndarray   # float64, (3, 3), H[2, 2] == 1
BlendMode = Literal["none", "linear", "multiband"]


@dataclass
class Features:
    keypoints: Points            # (N, 2)
    descriptors: np.ndarray      # (N, D) float32, normalizados
    scales: np.ndarray           # (N,) nível da pirâmide / sigma
    orientations: np.ndarray     # (N,) radianos


@dataclass
class PairMatch:
    i: int
    j: int
    H_ij: Homography             # j -> i
    idx_i: np.ndarray            # (M,) índices em features[i]
    idx_j: np.ndarray            # (M,) índices em features[j]
    inlier_mask: np.ndarray      # (M,) bool
    n_inliers: int
    n_overlap: int               # n_f do paper
    accepted: bool               # n_inliers > alpha + beta * n_overlap


@dataclass
class RegistrationResult:
    images: list[Image]
    homographies: list[Homography | None]   # None = imagem fora do panorama escolhido
    ref_index: int
    components: list[list[int]]              # componentes conexas do grafo
    pair_inliers: dict[tuple[int, int], int] = field(default_factory=dict)
    image_paths: list[str] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        """Salva só homografias + metadados (.npz); imagens são relidas de image_paths."""
        H = np.stack([h if h is not None else np.full((3, 3), np.nan)
                      for h in self.homographies])
        meta = {"ref_index": self.ref_index, "components": self.components,
                "pair_inliers": [[i, j, n] for (i, j), n in self.pair_inliers.items()],
                "image_paths": self.image_paths}
        np.savez(path, homographies=H, meta=json.dumps(meta))

    @staticmethod
    def load(path: str | Path) -> "RegistrationResult":
        from .io import load_images
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        Hs = [None if np.isnan(h).any() else h for h in d["homographies"]]
        return RegistrationResult(
            images=load_images(meta["image_paths"]), homographies=Hs,
            ref_index=meta["ref_index"], components=meta["components"],
            pair_inliers={(i, j): n for i, j, n in meta["pair_inliers"]},
            image_paths=meta["image_paths"])


# ---- Funções públicas (assinaturas congeladas) ----
# Parte A: src/registration/__init__.py
# def register(images: list[Image], *, detector: str = "harris", n_features: int = 2000,
#              ratio: float = 0.8, ransac_iters: int = 500, ransac_eps: float = 3.0,
#              alpha: float = 8.0, beta: float = 0.3, seed: int = 0) -> RegistrationResult
#
# Parte B: src/rendering/__init__.py
# def render(result: RegistrationResult, *, blend: BlendMode = "multiband", gain: bool = True,
#            n_bands: int = 5, projection: Literal["planar", "cylindrical"] = "planar",
#            crop: bool = True, max_canvas_px: int = 40_000_000) -> Image
```

`common/geometry.py` (escrito junto na Semana 1, usado pelos dois):

```python
def to_homogeneous(p: Points) -> np.ndarray:        # (N,2) -> (3,N)
    return np.vstack([p.T, np.ones(len(p))])

def from_homogeneous(ph: np.ndarray) -> Points:     # (3,N) -> (N,2)
    w = ph[2]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)       # evita divisão por zero
    return (ph[:2] / w).T

def apply_h(H: Homography, p: Points) -> Points:
    return from_homogeneous(H @ to_homogeneous(p))
```

## Parte A — Registro geométrico (Aluno A)

Recomendação de features: **Harris multi-escala + descritor MOPS** (Multi-Scale Oriented Patches, Brown, Szeliski & Winder 2005, citado no paper como \[BSW05\]). É dos mesmos autores, invariante a rotação e iluminação, cabe em \~150 linhas de NumPy e é bem mais simples que um SIFT completo. Um DoG + histograma de gradientes estilo SIFT fica como extensão se sobrar tempo.

### features.py

```python
def build_pyramid(gray: np.ndarray, n_levels: int = 4, scale: float = 2.0, sigma: float = 1.0) -> list[np.ndarray]
def harris_response(gray: np.ndarray, sigma_d: float = 1.0, sigma_i: float = 1.5) -> np.ndarray
def anms(xy: Points, strength: np.ndarray, n: int, c_robust: float = 0.9) -> np.ndarray   # índices
def dominant_orientation(gray: np.ndarray, xy: Points, sigma_o: float = 4.5) -> np.ndarray
def mops_descriptor(gray: np.ndarray, xy: Points, theta: np.ndarray) -> np.ndarray     # (N, 64)
def detect_and_describe(img: Image, n_features: int = 2000) -> Features
```

Algoritmo:

1. Converter para cinza; montar pirâmide Gaussiana (blur + subamostragem por 2).
2. Em cada nível: gradientes Ix, Iy (Sobel via `cv2.filter2D`), tensor M = G\_σi \* \[Ix², IxIy; IxIy, Iy²\], resposta R = det(M)/tr(M) (média harmônica, como no MOPS).
3. Máximos locais 3×3 acima de um limiar; refinamento subpixel opcional (ajuste quadrático).
4. ANMS: para cada ponto, raio até o vizinho mais forte (R\_j > R\_i / 0.9); manter os n de maior raio. Garante distribuição espacial uniforme.
5. Orientação: ângulo do gradiente suavizado com σ=4.5 no ponto.
6. Descritor: amostrar janela 40×40 rotacionada por θ num nível mais borrado, subamostrar para 8×8 (espaçamento 5 px) com interpolação bilinear, normalizar (média 0, desvio 1) → vetor de 64.
7. Converter coordenadas de cada nível de volta para a imagem original (multiplicar por scale^nível).

Armadilhas: pontos perto da borda (descartar os que a janela 40×40 não cabe); esquecer de reescalar as coordenadas; descritor com desvio ≈ 0 em regiões lisas (somar ε); ANMS O(N²) estoura memória com N > 20k (limitar candidatos por nível antes).

### matching.py

```python
def pairwise_sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray           # (Na, Nb) via |a|² + |b|² − 2abᵀ
def match_ratio(da: np.ndarray, db: np.ndarray, ratio: float = 0.8, cross_check: bool = True) -> tuple[np.ndarray, np.ndarray]
def candidate_pairs(features: list[Features], m: int = 6) -> list[tuple[int, int]]
```

Algoritmo: distâncias vetorizadas em blocos (para não alocar 5000×5000×64), 2 vizinhos mais próximos com `np.argpartition`, ratio test d1/d2 < 0.8, cross-check opcional (i→j e j→i concordam). Para muitas imagens, `candidate_pairs` conta matches por par e mantém as m=6 com mais matches, como no paper. `scipy.spatial.cKDTree` é aceitável como estrutura de dados se o professor permitir; senão, força bruta em blocos basta para ≤ 10 imagens.

Armadilhas: distância ao quadrado negativa por erro numérico (fazer `np.maximum(d, 0)`); ratio test aplicado na distância ao quadrado com limiar não ao quadrado (usar ratio²).

### homography.py

```python
def normalize_points(p: Points) -> tuple[Points, np.ndarray]   # retorna p_norm e T (3×3)
def dlt(src: Points, dst: Points) -> Homography                 # dst ~ H · src, N >= 4
def reprojection_error(H: Homography, src: Points, dst: Points) -> np.ndarray   # (N,) em pixels
def symmetric_transfer_error(H, src, dst) -> np.ndarray         # opcional, mais robusto
```

Algoritmo (Hartley & Zisserman, Alg. 4.2):

1. Normalizar cada conjunto: transladar centróide para a origem e escalar para distância média √2 → T\_src, T\_dst.
2. Para cada correspondência (x, y) → (x', y'), empilhar duas linhas em A (2N × 9):
   - &#91;−x, −y, −1, 0, 0, 0, x·x', y·x', x'\]
   - &#91;0, 0, 0, −x, −y, −1, x·y', y·y', y'\]
3. `U, S, Vt = np.linalg.svd(A)`; h = Vt\[-1\]; H̃ = h.reshape(3, 3).
4. Desnormalizar: H = T\_dst⁻¹ · H̃ · T\_src; dividir por H\[2, 2\].

Armadilhas: sem normalização, A fica mal condicionada (coordenadas \~1000 vs 1); usar `Vt[-1]` e não `Vt[:, -1]`; 4 pontos colineares geram H degenerada (checar posto/área do quadrilátero e descartar a amostra).

### ransac.py

```python
def ransac_homography(src: Points, dst: Points, n_iters: int = 500, eps: float = 3.0,
                      confidence: float = 0.999, rng: np.random.Generator | None = None
                      ) -> tuple[Homography, np.ndarray]   # H refinada, inlier_mask
```

Algoritmo: a cada iteração sortear 4 correspondências, rejeitar amostra degenerada, estimar H por DLT, contar inliers com erro < ε. Guardar o melhor conjunto. Número adaptativo: N = log(1 − p) / log(1 − w⁴), com w = fração de inliers atual (paper: p\_i=0.5 e 500 iterações dão falha ≈ 1×10⁻¹⁴). No fim, reestimar H com DLT em todos os inliers e recalcular a máscara.

Armadilhas: menos de 4 matches (retornar falha); semente fixa para resultados reprodutíveis; erro calculado sem dividir por w.

### graph.py

```python
def match_all(features: list[Features], pairs: list[tuple[int, int]], **ransac_kw) -> dict[tuple[int, int], PairMatch]
def count_overlap_features(H_ij: Homography, kp_j: Points, shape_i: tuple[int, int]) -> int   # n_f
def connected_components(n: int, edges: list[tuple[int, int]]) -> list[list[int]]   # union-find
def choose_reference(component: list[int], matches: dict) -> int
def chain_homographies(component: list[int], ref: int, matches: dict) -> dict[int, Homography]
```

Algoritmo:

1. Para cada par candidato: RANSAC → n\_i; n\_f = features de j que caem dentro da imagem i após H\_ij; aceitar se n\_i > 8 + 0.3·n\_f.
2. Componentes conexas dos pares aceitos (union-find); escolher a maior como panorama, o resto vira “imagem ruído”.
3. Referência: nó de maior grau ponderado por inliers (ou o central de uma sequência), para reduzir a distorção nas pontas.
4. Árvore geradora máxima (Prim/Kruskal com peso = n\_i) a partir da referência; BFS compondo H\_ref←k = H\_ref←pai · H\_pai←k.

Armadilhas: direção da homografia invertida ao percorrer uma aresta ao contrário (usar inv(H\_ij) quando for de i para j); renormalizar H\[2, 2\] = 1 a cada composição; erro acumulado em cadeias longas (por isso a referência central).

## Parte B — Renderização (Aluno B)

Toda a Parte B trabalha com homografias que já chegam prontas; ela nunca olha para features. Por isso pode ser desenvolvida do primeiro dia com homografias sintéticas.

### canvas.py

```python
def image_corners(shape: tuple[int, int]) -> Points                     # 4 cantos (x, y)
def compute_canvas(shapes: list[tuple[int, int]], Hs: list[Homography],
                   max_px: int = 40_000_000) -> tuple[Homography, tuple[int, int]]   # T_offset, (H, W)
def to_canvas(Hs: list[Homography], T: Homography) -> list[Homography]  # T · H_i
```

Algoritmo: projetar os 4 cantos de cada imagem com `apply_h`; bounding box global (min/max de x e y); T = translação por (−x\_min, −y\_min); tamanho = ceil(max − min).

Armadilhas: homografia quase degenerada gera canvas gigante (checar `max_px` e abortar com mensagem clara); w ≤ 0 num canto significa ponto atrás da câmera, sinal de H errada.

### warp.py

```python
def bilinear_sample(img: Image, x: np.ndarray, y: np.ndarray) -> tuple[Image, np.ndarray]   # valores, máscara
def warp_image(img: Image, H_canvas: Homography, canvas_shape: tuple[int, int]
               ) -> tuple[Image, np.ndarray, tuple[int, int, int, int]]   # warped, mask, bbox
```

Algoritmo (warping inverso):

1. Calcular a bbox da imagem i no canvas (cantos projetados) e gerar a grade só dessa região, não do canvas inteiro.
2. Para cada pixel (u, v) da grade: (x, y) = apply\_h(H\_canvas⁻¹, (u, v)).
3. Máscara = 0 ≤ x ≤ W−1 e 0 ≤ y ≤ H−1.
4. Bilinear: x0 = floor(x), fx = x − x0; combinar os 4 vizinhos com pesos (1−fx)(1−fy), fx(1−fy), (1−fx)fy, fx·fy, tudo vetorizado com indexação avançada do NumPy.

Armadilhas: confundir (x, y) com (linha, coluna) na indexação `img[y, x]`; índice x0+1 fora da imagem na última coluna (fazer clip); grade float32 perde precisão em canvas largos (usar float64 nas coordenadas); memória — processar em faixas de linhas se o canvas passar de \~20 Mpx.

### cylindrical.py (opcional)

```python
def estimate_focal(Hs: dict[tuple[int, int], Homography], width: int) -> float
def cylindrical_warp(img: Image, f: float) -> tuple[Image, np.ndarray]
```

Para panoramas com mais de \~120° de abertura, a projeção planar estica muito as pontas. A solução é projetar cada imagem no cilindro antes do registro (x' = f·atan(x/f), y' = f·y/√(x² + f²), com coordenadas centradas). Nesse caso o registro entre imagens vira quase só translação. Se for implementado, roda ANTES da Parte A, então os dois precisam combinar a ordem no `main.py`.

### gain.py

```python
def overlap_stats(warped: list[Image], masks: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]   # N (n×n), I_mean (n×n)
def solve_gains(N: np.ndarray, I: np.ndarray, sigma_n: float = 10/255, sigma_g: float = 0.1) -> np.ndarray  # (n,)
def apply_gains(warped: list[Image], gains: np.ndarray) -> list[Image]
```

Algoritmo: para cada par (i, j), N\_ij = número de pixels na sobreposição; Ī\_ij = intensidade média da imagem i nessa região. Derivando a função de erro do paper (eq. 29) e igualando a zero, sai um sistema linear n × n:

```latex
\sum_{j \neq i} N_{ij}\left[\left(\frac{2\,\bar I_{ij}^2}{\sigma_N^2} + \frac{1}{\sigma_g^2}\right) g_i - \frac{2\,\bar I_{ij}\bar I_{ji}}{\sigma_N^2}\, g_j\right] = \sum_{j \neq i} \frac{N_{ij}}{\sigma_g^2}
```

Resolver com `np.linalg.solve` (uma vez por canal ou na luminância).

Armadilhas: σ\_N = 10 do paper vale para intensidades em \[0, 255\] (com imagens em \[0, 1\], usar 10/255); imagem sem sobreposição deixa a linha só com o termo de prior (tudo bem, g\_i = 1); clipar para \[0, 1\] depois de aplicar.

### pyramid.py

```python
def gaussian_kernel_5() -> np.ndarray                       # [1, 4, 6, 4, 1] / 16 (Burt & Adelson)
def pyr_down(img: np.ndarray) -> np.ndarray                 # blur + [::2, ::2]
def pyr_up(img: np.ndarray, shape: tuple[int, int]) -> np.ndarray   # zero-insert + blur·4, recorta para shape
def gaussian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]
def laplacian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]
def collapse(lap: list[np.ndarray]) -> np.ndarray
```

Armadilhas: dimensões ímpares (passar o shape alvo para `pyr_up` e recortar, nunca assumir 2×); multiplicar por 4 depois do zero-insert para preservar o brilho; borda com `cv2.BORDER_REFLECT`.

### blending.py

```python
def feather_weights(shape: tuple[int, int]) -> np.ndarray          # w(x)·w(y), 1 no centro, 0 na borda
def blend_none(warped, masks) -> Image                              # última imagem por cima (baseline)
def blend_linear(warped, weights) -> Image                          # eq. 30 do paper
def max_weight_maps(weights: list[np.ndarray]) -> list[np.ndarray] # W_max, eq. 31
def blend_multiband(warped, weights, n_bands: int = 5) -> Image
```

Algoritmo multi-band:

1. Calcular o peso de feathering de cada imagem e warpar junto com a imagem.
2. W\_max^i = 1 onde a imagem i tem o maior peso, 0 caso contrário.
3. Para cada imagem: pirâmide Laplaciana da imagem warpada e pirâmide Gaussiana de W\_max^i. A Gaussiana dos pesos faz o papel do borramento progressivo do paper.
4. Em cada nível k: L\_k = Σ\_i Lap\_k^i · G\_k^i / Σ\_i G\_k^i.
5. Colapsar a pirâmide resultante; aplicar a máscara de união no fim.

Armadilhas: divisão por zero onde nenhuma imagem cobre (usar `np.maximum(soma, 1e-8)`); vazamento de preto da região fora da máscara para dentro dos níveis baixos (preencher a área fora da máscara com a média da imagem antes da pirâmide ou normalizar pelos pesos); trabalhar no canvas inteiro com 5 níveis ocupa muita memória (limitar a resolução ou processar por bbox).

### crop.py

```python
def largest_valid_rectangle(mask: np.ndarray) -> tuple[int, int, int, int]   # y0, y1, x0, x1
```

Algoritmo: maior retângulo dentro da máscara de união (histograma por linha + pilha, O(H·W)). Opcional, só para o resultado ficar apresentável.

## Trabalho em paralelo: mocks e testes

Nenhum dos dois espera pelo outro: cada um valida a própria parte sozinho, e o `.npz` do `RegistrationResult` é a ponte entre eles.

**Aluno B sem a Parte A:**

- `tools/make_synthetic.py`: pega uma foto grande, aplica 3–5 homografias conhecidas (rotação leve + perspectiva + translação), recorta pedaços sobrepostos e salva as imagens + `.npz` com as H verdadeiras. Para testar gain compensation, multiplica cada recorte por um ganho diferente (0.7–1.3).
- `tools/make_mock.py`: roda `cv2.findHomography` UMA vez em fotos reais e salva o `.npz`. Fica em `tools/`, nunca é importado por `src/`, e um teste verifica isso (grep por `findHomography` em `src/`).

**Aluno A sem a Parte B:**

- `tools/viz.py`: desenha matches (todos) e inliers (verde) lado a lado; desenha o grafo de imagens com número de inliers nas arestas.
- Métricas: erro de reprojeção médio dos inliers (< 1,5 px esperado) e taxa de inliers por par.
- Comparação com `cv2.findHomography` só dentro de `tests/`, como oráculo.
- Sobreposição rápida para inspeção: um warp simples só de debug em `tools/` (pode usar `cv2.warpPerspective` ali, fora do pipeline).

**Testes mínimos (pytest):**

| Arquivo | Dono | Teste | Critério |
| --- | --- | --- | --- |
| test\_homography.py | A | DLT recupera H conhecida com 4 e com 50 pontos sem ruído | ‖H − H\_true‖ < 1e-6 |
| test\_homography.py | A | DLT com ruído gaussiano σ = 1 px em 100 pontos | erro de reprojeção médio < 1,5 px |
| test\_ransac.py | A | 200 matches, 50% outliers | ≥ 95% dos inliers verdadeiros recuperados |
| test\_features.py | A | imagem rotacionada 30° contra a original | ≥ 40% dos pontos com match correto |
| test\_graph.py | A | 3 imagens de um panorama + 1 imagem sem relação | 2 componentes, a imagem ruído isolada |
| test\_warp.py | B | warp com H identidade | igual à entrada (erro < 1e-6) |
| test\_warp.py | B | warp com translação inteira (5, 3) | igual a `np.roll` na região válida |
| test\_pyramid.py | B | collapse(laplacian\_pyramid(img)) | erro < 1e-5, inclusive com tamanho ímpar |
| test\_gain.py | B | recortes sintéticos com ganhos conhecidos | ganhos recuperados com erro < 5% (a menos de escala) |
| test\_blending.py | B | duas imagens idênticas sobrepostas | resultado igual à imagem, sem emenda |
| test\_rules.py | ambos | nenhum `findHomography`, `warpPerspective`, `Stitcher` ou `remap` em `src/` | grep vazio |

## Cronograma

Cinco semanas, com a primeira integração real no fim da Semana 3. Se o prazo for mais curto, as Semanas 4 e 5 se fundem e os itens opcionais (projeção cilíndrica, crop, DoG) saem.

| Semana | Aluno A | Aluno B | Marco conjunto |
| --- | --- | --- | --- |
| 1 | `homography.py` (DLT + Hartley) com testes; esqueleto do repo | `make_synthetic.py`, `canvas.py`, `warp.py` com testes | `common/` (types, io, geometry) escrito e congelado; fotos dos datasets tiradas |
| 2 | `ransac.py`; `features.py` (Harris multi-escala + ANMS) | `pyramid.py`, `blend_none` e `blend_linear` | Primeiro panorama sintético com H verdadeiras |
| 3 | Descritor MOPS, `matching.py`, `register()` para 2–3 imagens em sequência | `blend_multiband`, `gain.py` | **Integração 1:** `main.py` ponta a ponta em `set1` |
| 4 | `graph.py` (verificação, componentes, referência central, encadeamento) | `crop.py`, cilíndrica (opcional), otimização de memória | **Integração 2:** todos os datasets, imagem ruído rejeitada |
| 5 | Experimentos de RANSAC e features; seções 1–3 do relatório | Experimentos de gain/blending; seção 4 do relatório | Relatório, figuras, revisão cruzada de código, apresentação |

## Fluxo de Git

- `main` sempre funciona: só recebe merge via PR com `pytest` passando.
- Branches por parte e por tarefa: `a/dlt`, `a/ransac`, `a/features`, `b/warp`, `b/pyramid`, `b/gain`. Branches curtas (≤ 3 dias), merge frequente.
- Cada aluno mexe só na sua pasta (`src/registration/` ou `src/rendering/`) e nos seus testes. O outro revisa o PR, mas não bloqueia por estilo.
- `src/common/` e `main.py`: qualquer mudança exige aprovação dos dois no PR. Um arquivo `CODEOWNERS` com os dois em `src/common/` deixa isso automático no GitHub.
- Mudança de contrato: abrir issue antes, explicando o porquê; mudanças aditivas (campo novo com default) são preferidas a mudanças que quebram.
- Fotos grandes fora do git (`.gitignore` em `data/*/` com um `README` dizendo onde baixar) ou com Git LFS; `.npz` de mock pequenos podem ir no repo.
- Mensagens de commit no imperativo, em português, prefixadas pela parte: `A: normalização de Hartley no DLT`, `B: pyr_up com shape alvo`.

## Plano de experimentos

**Datasets** (fotos de celular, girando o corpo sem andar, \~30–40% de sobreposição, redimensionadas para \~1200 px de largura):

| Conjunto | Imagens | Objetivo |
| --- | --- | --- |
| `set1` — fachada/prédio do campus | 3–4 | Caso básico, cena distante e rica em cantos |
| `set2` — paisagem aberta (ex.: Guaíba) | 5–6 | Panorama largo; testa referência central e projeção cilíndrica |
| `set_exposure` — interior com janela | 3–4 | Exposição automática ligada; força diferenças de brilho para o gain compensation |
| `set_noise` — `set1` + 1–2 fotos sem relação | 5–6 | Verificação probabilística e componentes conexas |
| `synthetic` — gerado por `make_synthetic.py` | 3–5 | H verdadeiras conhecidas: erro numérico mensurável |

**Ablações e métricas:**

| Experimento | Dono | Variação | Métrica / figura |
| --- | --- | --- | --- |
| Precisão da homografia | A | DLT com × sem normalização de Hartley | Erro de reprojeção no `synthetic` e número de condição de A |
| RANSAC | A | iterações {50, 100, 250, 500, 1000} × ε {1, 3, 5} px | Taxa de inliers e erro médio, 20 sementes; gráfico de linha |
| Features | A | ratio {0.6, 0.7, 0.8, 0.9}; com × sem ANMS | Nº de matches corretos; figura de pontos sobre a imagem |
| Grafo | A | `set_noise` | Grafo de imagens desenhado; imagens ruído rejeitadas |
| Gain | B | sem × com gain compensation | Diferença média de intensidade na sobreposição; recorte ampliado da emenda |
| Blending | B | nenhum × linear × multi-band (bandas {3, 5, 7}) | Recortes ampliados da emenda lado a lado; tempo de execução |
| Projeção | B | planar × cilíndrica em `set2` | Panorama final; distorção nas pontas |
| Ponta a ponta | ambos | todos os datasets | Panorama final + tempo por etapa (tabela) |

Para as figuras de emenda, ampliar sempre a mesma região nas três versões (como as figuras 5 e 7 do paper) torna a comparação visual direta.

## Balanceamento de esforço

Com MOPS no lugar de SIFT, as duas partes ficam em torno de 35–40 horas cada. Os números são estimativas para quem já domina NumPy e incluem testes e depuração.

| Parte A | Horas | Parte B | Horas |
| --- | --- | --- | --- |
| features.py (Harris + ANMS + MOPS) | 12 | canvas.py | 3 |
| matching.py | 4 | warp.py | 6 |
| homography.py | 4 | gain.py | 5 |
| ransac.py | 4 | pyramid.py | 5 |
| graph.py | 8 | blending.py | 10 |
| viz.py + testes | 4 | crop.py + make\_synthetic.py + testes | 6 |
| — | — | main.py (CLI) | 2 |
| **Total** | **36** | **Total** | **37** |

Alavancas para reequilibrar:

- Se o descritor travar a Parte A (o maior risco de atraso), `graph.py` passa para o Aluno B. É lógica de grafo pura e só depende de `PairMatch`.
- Se a Parte B terminar antes, o Aluno B assume a projeção cilíndrica (≈ 6 h) e o DoG/SIFT simplificado como extensão.
- Se a Parte A terminar antes, o Aluno A assume `crop.py` e a otimização de memória do warp por faixas.

## Riscos e plano B

| Risco | Sinal | Plano B |
| --- | --- | --- |
| Descritor próprio pouco robusto | Menos de 30 inliers por par em `set1` | Ajustar ANMS/ratio; se não bastar, pedir ao professor para usar `cv2.SIFT_create` só na detecção/descrição, mantendo matching, RANSAC, DLT e todo o resto do zero. **Perguntar isso na Semana 1.** |
| Paralaxe (fotos tiradas andando) | Fantasmas mesmo com H correta | Refotografar girando sobre o próprio eixo; documentar como limitação (o paper também cita) |
| Canvas gigante / sem memória | `max_px` estourado ou MemoryError | Reduzir imagens para \~1000 px, referência central, projeção cilíndrica, warp em faixas |
| Erro acumulado em cadeias longas | Desalinhamento crescente nas pontas | Referência central e árvore de máximo de inliers; bundle adjustment fica como trabalho futuro |
| Multi-band com halos escuros | Bordas pretas vazando nas emendas | Normalizar pelos pesos por nível e preencher fora da máscara antes da pirâmide |
| Contrato muda no meio | PR em `common/` na Semana 3+ | Mudanças só aditivas, com default; os dois aprovam |
| Integração tardia | Nada roda ponta a ponta na Semana 3 | Integração 1 é obrigatória mesmo com features fracas; usar o mock enquanto isso |

Dúvidas para levar ao professor: se `cv2.SIFT_create` é aceitável só para features; se `cv2.remap` conta como função de alto nível (o plano assume que sim e implementa a bilinear à mão); se `scipy.spatial.cKDTree` pode ser usado no matching.
