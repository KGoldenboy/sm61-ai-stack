# OCR GTX 1080 — notes de bench ($OCR_HOME)

Bench : `$OCR_BENCH_DIR/docs` (42 pages), scoring `$OCR_SCORER`.
Runner : `certify_fast.py` (final, section E) ; historique `run_ocr.py`.
Regle : tests sur 2-3 pages ciblees, jamais les 42 a chaque changement.

## Resultat final certifie (2026-12-10, certif42e)

- **216,0 s** (VL+gaps 169,3 + mur 46,7), wall 245 s.
- **98,03 %** global (99,1 / 98,6 / 96,4) ; hors mur 98,83 % ; mur 90,0 %.
- Config : `build-fa72` + `fattn-d72-sm61` dp4a, `800k4320`, Q8_0 / KV f16 / np6, mur adaptatif.
- Pic VRAM **3 085 Mio** ; limite 130 W (moyenne 106,2 W).
- Detail complet : section `CERTIFICATION FINALE E` en bas ; rapport
  `$OCR_HOME/RESULTS-GTX1080.md`.

## Baseline mesuree (PaddleOCR-VL-1.6 Q8_0 pleine page, mmproj d'origine 1 Mpx, serveur actuel)

- Total : **319,5 s / 42 pages** (référence sur 1080 Ti en blocs : 265,9 s)
- Rappel sans mur : clean 93,8 % / light 92,4 % / medium 89,7 % (référence : 98,0 / 97,7 / 96,9)
- Faiblesses pleine page 1 Mpx : photo-oblique (59,8/75,9/48,9), CGV medium 87,0, devis medium 83,9, flyer light 72,3
- Decode ~210 tok/s ; prefill 1 Mpx ~525 tok/s ; les pages qui bouclent plafonnent a 4096 tokens (~20 s)

## Tests cibles (vs baseline ci-dessus)

| Test | Page | Temps | Rappel | Note |
|---|---|---:|---:|---|
| Baseline 1 Mpx | cgv/medium | 13,4 s | 87,0 % | |
| mmproj 6,29 Mpx | cgv/medium | 44,3 s | 97,4 % | prefill 160 tok/s — trop lent |
| mmproj 6,29 Mpx | photo/clean | 65,2 s | 98,5 % | prefill 118 tok/s |
| mmproj 6,29 Mpx | devis/medium | 35,8 s | 79,4 % | regression vs 83,9 |
| mmproj 2 Mpx | cgv/medium | 19,7 s | 95,8 % | prefill 307 tok/s |
| mmproj 2 Mpx | photo/clean | 11,5 s | 78,9 % | plus rapide que baseline (pas de boucle) |
| Mur : inversion seule | mur x3 | 20 s/p | ~0 % | boucle « 1111… » |
| Mur : bandes x3 + upscale 2,5 (1 Mpx) | mur/clean | 34,5 s | 3,0 % | l'upscale est annule par le plafond 1 Mpx |
| Mur : bandes x3 + upscale 2,0 + mmproj 6 Mpx | mur/clean | 237,6 s | 18,7 % | lisible en tete de bande mais boucle ensuite |

## Briques preparees

- `mmproj-mid.gguf` : copie du mmproj, `clip.vision.image_max_pixels` = 2 007 040 (2x defaut)
- `mmproj-hires.gguf` : idem, 6 291 456 (6,3 Mpx) — via `gguf_set_metadata.py` de llama-qwen4
- `--image-max-tokens` est **sans effet** tant que `image_max_pixels` brida le redimensionnement
- Build `build-mmq/` : llama-server recompilé `GGML_CUDA_FORCE_MMQ=ON` (sm_61, nvcc 12.8,
  gcc conda sdbuild ; piege : `CMAKE_CUDA_HOST_COMPILER` obligatoire sinon nvcc prend le gcc systeme 16 ;
  piege 2 : `nvml.h` absent du toolkit et ancien `ringloop-llamacpp/nvml_inc` disparu → stub
  `$OCR_HOME/nvml_inc/nvml.h`, ggml ne fait que dlopen libnvidia-ml)
  → A/B prefill/decode en attente sur cgv/medium + photo/clean

## Verdict MMQ (build FORCE_MMQ=ON, A/B 2 pages, mmproj 2 Mpx)

- cgv/medium : 19,7 s → 19,3 s (prefill 307→315 tok/s, decode ~210→242 tok/s), rappel identique 95,8 %
- photo/clean : 11,5 s → 10,8 s (prefill 297→312 tok/s), rappel identique 78,9 %
- **FORCE_MMQ ne change presque rien** : le prefill est borne par l'attention, pas par les GEMM.
  Le binaire `build-mmq/bin/llama-server` est sainement plus rapide de ~5-15 %, gardable sans risque.
- Recette build qui fonctionne : Ninja + gcc conda sdbuild + **Defense de link** :
  `-DCMAKE_CUDA_HOST_COMPILER` (sinon nvcc prend le gcc systeme 16), stub `nvml_inc/`,
  et au link final `-Wl,-rpath-link,$HOME/cuda-12.8/lib64:sdbuild/lib` + libgomp absolu
  (les .so CUDA sont en DT_NEEDED sans chemin exploitable par le ld croise).

## Challenger LightOnOCR-3-1B (Q8_0 + mmproj q8_0, prompt vide, serveur MMQ)

| Page | LightOn | Meilleur Paddle teste | Ami (Ti, blocs) |
|---|---|---|---|
| photo-oblique/clean | **100,0 % en 14,9 s** | 98,5 % en 65,2 s (6 Mpx) / 78,9 % en 11,5 s (2 Mpx) | 98,9 % |
| cgv/medium | **99,7 % en 26,5 s** | 97,4 % en 44,3 s (6 Mpx) / 95,8 % en 19,7 s (2 Mpx) | 97,6 % |
| mur/clean (brut) | 0 % en 4,1 s (sortie vide, pas de boucle) | 0 % en 20 s (boucle) | 0,0 % |
| mur/clean (inversion+bandes x3+upscale 2) | 17,6 % en 62,8 s | 18,7 % en 237,6 s (bandes+6 Mpx) | — |

LightOn est le meilleur moteur sur les pages dures standard (perspective, petits caracteres),
plus lent en decode sur les pages denses (CGV : 2 534 tokens de sortie markdown verbeuse).

## Mur de texte : voies epuisees (page piege, la référence fait aussi 0 %)

- Inversion seule (Paddle) : boucle « 1111… » — Compression du texte a ~7 px/page apres downscale 1 Mpx.
- RapidOCR CPU (PP-OCRv5 ONNX, `venv-rapidocr/`) : brut 5,1 s → 93 lignes detectees mais rappel 1,4 % ;
  page upscalee x2,5 inversee : **40,0 % mais 137,9 s** (detecteur sur 24 Mpx). En bandes paralleles
  ce serait ~45 s pour le meme ~40 % — repli possible si le rappel du mur compte, pas un gain temps.
- Conclusion : plafonner les tokens (2 048) sur les pages suspectes coute ~8-20 s et rend ~0-18 % ;
  le mur coute ~1 doc sur 11 (~9 points de moyenne), la référence est a 0 % aussi.

## A/B LightOn avant certification (photo-oblique/clean + cgv/medium, serveur MMQ)

Ventilation reelle (logs llama-server) : le **decodage domine (70-85 %)**, pas l'encodeur.
Sorties verbeuses : 1 202 tokens (photo), 2 534 (cgv) — pas 200-1 000 comme pressenti.
Prefill+vision : ~550-570 tok/s a resolution native (2 159-2 324 tokens de prompt).

| Config | photo/clean | cgv/medium | Rappel photo/cgv |
|---|---|---|---|
| Q8_0 natif (1540 px) | 14,9 s (pre 4,25 / dec 10,45 a 115 tok/s) | 26,5 s (3,78 / 22,5 a 113) | 100,0 / 99,7 % |
| Q5_K_M natif | 13,8 s (dec 129 tok/s) | 25,8 s (116) | 100,0 / 99,7 % |
| Q4_K_M natif | 13,6 s | 24,0 s (127) | 100,0 / 99,7 % |
| Q8_0 cap 1280 px | 12,5 s (pre 2,38, 1 624 tok) | 24,6 s | 100,0 / 99,3 % |
| Q8_0 cap 1024 px | 11,4 s (pre 1,21) | — | 98,5 % (perte) |
| `-fa off` | **HTTP 500** « failed to process mtmd chunk » — flash-attention requise pour les chunks image | | |
| ngram-mod (cgv) | 27,6 s — **plus lent**, acceptance 7,5 % | | 99,7 % |
| **Q4_K_M + cap 1280** | **11,6 s** (pre 2,45 / dec 133 tok/s) | **22,6 s** (2,20 / 126) | **100,0 / 99,2 %** |
| `-np 4` (Q8 natif, ctx 24576) | wall 53,7 s pour 4 pages (photo+cgv+facture+devis) vs ~78 s sequentiel estime = **x1,45 de debit** ; latence page x2-2,6 ; rappels intacts (facture 99,6 / devis 99,6 en page seule) | | |

Les quants Q5/Q4 ne gagnent que 3-12 % en decodage : sur Pascal le decode LightOn
n'est pas borne par la bande passante (113-133 tok/s pour 0,4-0,64 Go/token lus).
Le mur sous LightOn brut rend vide en 1 token (4,1 s) : pas de boucle a plafonner.

## Voie PaddleOCR 2 etapes (PP-DocLayoutV4 + PaddleOCR-VL-1.8 + PP-OCRv6)

Installation verifiee : env conda `paddle-ocr` (Python 3.12) +
`paddlepaddle-gpu==3.3.0` **cu118** (les kernels sm_61 y sont ; runtime 11.8 sur driver 580)
+ `paddleocr[doc-parser] 3.8.0`. Correctifs post-install : `pip install pyparsing fonttools tomli`.
GGUF 1.8 (prithivMLmods) : Q8_0 498 Mo / Q6_K 385 Mo / mmproj BF16 882 Mo dans `models-paddle-18/`.
Runner : `bench_paddle_blocks.py` (API officielle `PaddleOCRVL` v1.8, backend llama-server MMQ).

**Piege majeur decouvert : `markdown_ignore_labels` par defaut supprime les blocs header/footer.**
Avec `markdown_ignore_labels=[]`, photo-oblique passe de 86,5 % a 99,6 %.

| Page (blocs Q8_0, np3, keep-all) | Temps | Rappel | Ami (Ti, VL-1.6 blocs) |
|---|---:|---:|---|
| photo-oblique/clean | 9,5 s | **99,6 %** | 98,9 % en 2,48 s |
| photo-oblique/medium | 9,8 s | **98,1 %** | 92,5 % en 2,6 s |
| cgv/medium | 14,0 s | **99,6 %** | 97,6 % en 9,0 s |
| grille-tarifaire/medium | 6,9 s | **99,2 %** | 98,9 % en 5,0 s |

A/B secondaires (tous sans gain) : `use_layout_deform` (photo inchangee), orientation+unwarping
(inchange), Q6_K vs Q8_0 (cgv 99,6 % dans les deux, 14,4 vs 14,0 s), `merge_layout_blocks`
(grille 99,2 %, 7,4 vs 6,9 s), `-np 6` + concurrence 6 (cgv 15,5 s — pire qu'en np3).
Pic VRAM observe pendant le pipeline : **2 587 Mio** (plafond paddle 1 500 Mo + llama-server).

### Mur de texte — resultats 4A/4B sur les bandes inversees x12 upscale x2

| Voie | mur/clean | mur/medium |
|---|---|---|
| 4A VL-1.8 bandes, sequentiel np1 | 151,1 s → 82,6 % | — |
| 4A VL-1.8 bandes, parallele np6/workers6 | 72,2 s → 87,0 % | 75,6 s → 22,2 % |
| **4B PP-OCRv6 GPU, bandes, det_limit 3500** | **23,7 s → 96,6 %** | **23,9 s → 53,4 %** |

Le mur passe donc par **PP-OCRv6 en bandes** (script `test_ppocrv6_mur.py`), pas par le VL.
Non implemente : coupe-circuit SSE anti-boucle (inutile sur PP-OCRv6 ; le VL reste plafonne
par max_tokens sur les blocs), pipeline multi-pages asynchrone (np6 deja mesure sans gain).

## Verifications des 4 "smoking guns" (fait, mesures)

1. **mmproj BF16 → Q8_0** : quantifie (`llama-quantize`, 570 Mo) et A/B sur photo-oblique/clean :
   BF16 9,5 s / Q8_0 10,0 s / min_pixels 50k 9,1 s / min 28k 11,0 s — **bruit de mesure**, rappel
   99,6 % partout. Pas de penalite BF16 visible sur ce build (le prefill est de toute facon ~470-520 tok/s).
2. **Batch PP-OCRv6=64** : OOM a 32/64 selon le plafond VRAM ; avec 7 Go ca passe mais **plus lent**
   (33-40 s vs 23,7 s avec le defaut 6) : le goulot du mur est la **detection** sur bandes larges,
   pas la reco. Meilleur mur inchange : **23,7 s / 96,6 % (clean)**, 53,4 % (medium).
   `TextRecognition` seule batchee est tres rapide (0,17 s / 8 lignes) mais lit une ligne.
3. **Routeur hybride** (`bench_paddle_hybrid.py`) : PP-DocLayoutV4 GPU + **une passe PP-OCRv6
   pleine page** (det_limit 2000, sinon OOM), lignes affectees aux blocs, blocs `table/formula`
   et blocs de confiance < seuil escalades au VL-1.8 Q8_0 (mmproj-q8_0, -np 3).

| Page | Hybrid 0.90 | Hybrid 0.95 | VL blocs | Meilleur |
|---|---|---:|---:|---|
| photo-oblique/clean | **100,0 % en 6,3 s** | — | 99,6 % en 9,5 s | hybrid |
| photo-oblique/medium | 96,2 % en 8,2 s | — | **98,1 % en 9,8 s** | VL |
| grille-tarifaire/medium | 96,9 % en 9,0 s | 97,7 % en 7,2 s | **99,2 % en 6,9 s** | VL (aussi rapide) |
| cgv/medium | 96,4 % en 9,2 s | 96,7 % en 5,9 s | **99,6 % en 14,0 s** | VL |
| lettre-manuscrite/medium | 94,4 % en 1,4 s | — | **96,8 %** | VL |

Conclusion : **le x6-x10 hybride ne se realise pas** — PP-OCRv6 sur Pascal plafonne a ~22 lignes/s
(pleine page CGV = 4-6 s de reco) et surtout **perd 2-3 points de rappel** (accents, en-tetes
"ARTICLE n") que le VL rattrape. L'hybride gagne uniquement sur photo-oblique clean.
`bail/clean-p1` a 42,8 % est un artefact de scoring : page seule contre ref de 3 pages.

## CERTIFICATION 42 PAGES (GPU exclusif, 2026-12-10)

`certif_run.sh` : garde-fou GPU libre, chauffe `facture/clean-p1` jetee, phase A VL-1.8 blocs
39 pages (Q8_0 + mmproj-q8_0, -np 3, ctx 24576, markdown_ignore_labels=[]), phase B mur ->
PP-OCRv6 12 bandes x2 (det_limit 3500, batch defaut). Premier run jete : contamine par un TTI
concurrent (2 750 Mio, GPU 100 %) — 430,2 s sur 39 pages, invalide.

| Niveau | Temps | Rappel nous | Rappel référence (Ti) | Hors mur nous | Hors mur référence |
|---|---:|---:|---:|---:|---:|
| clean | — | **98,6 %** | 89,1 % | **98,7 %** | 98,0 % |
| light | — | **96,8 %** | 88,9 % | 97,0 % | 97,7 % |
| medium | — | **92,8 %** | 88,1 % | **97,4 %** | 96,9 % |
| total | **323,2 s** (mediane 6,37 s, max 20,8) | **96,1 % moy.** | 88,7 % | **97,7 %** | 97,5 % |

- On gagne le rappel : **+7,4 pts** en moyenne (96,1 vs 88,7), +0,2 pt hors mur.
- On perd le temps : **323,2 s vs 265,9 s** (+21 %). Le mur nous coute 60,8 s (vs 105,9 s chez
  la référence, gain 45 s) mais les 39 pages standard prennent ~262 s contre ~160 s a la référence : le VL-1.8
  en blocs + 19 petits blocs/page (encodage mmproj par bloc) est plus lourd que sa chaine VL-1.6.
- Points faibles restants : `flyer-promo` (93,2/88,1/88,1), `devis/light` 97,0, `facture/light` 92,1,
  `mur/medium` 47,0 (contre 0 % chez la référence). Ce sont les prochains candidats d'amelioration.
- Pic VRAM non instrumente pendant la certification (mesure anterieure du meme pipeline : 2 587 Mio).
- Aucun process serveur residuel apres le run, GPU a 3 Mio.

## Optimisations post-certification (2026-12-10, A/B cibles)

- **Decodage = 75 % du temps** (logs : 257,7 s cumules decode a 287 tok/s vs 79,6 s prefill a
  788 tok/s), slots saturent a 3 des 88 % du temps : la concurrence n'etait pas le goulot.
- **Q4_K_M / IQ4_XS : aucun gain** de temps (bail 6,1 s en Q4 comme en Q8) — le decode n'est pas
  borne par la bande passante a ce batch. Pas retenu.
- **VL-1.6 vs 1.8** : pas de gain (facture/light 91,7 % vs 92,1 %, cgv 99,1 vs 99,6). Pas retenu.
- **`use_queues=True` + `-np 6`** : 6 pages 54,3 s -> **34,4 s (-37 %)**, rappels identiques.
- **Cause racine facture/light** : PP-DocLayoutV4 ne pose **aucune boite entre y=1290 et y=1599**,
  la zone des totaux n'est jamais lue. **Remplissage des trous verticaux** (crop pleine largeur ->
  VL) : facture/light **92,1 -> 99,6 %**, photo 100 %, cgv 99,6 -> 99,7 % (run_blocks.py).
- **Mur** : `PP-OCRv6_small_det` + normalisation de fond (inversion puis division par flou
  gaussien) -> clean 99,6 %, **medium 47,0 -> 66,4 %** (clean avec norme : 98,3 %).
- Fusion verticale maison : aucun gain mesurable, non retenue.
- `avertissement` : les temps par page sous `use_queues` sont des temps de completion en flux,
  pas des latences isolees ; le total wall est la reference.

### Certification B (use_queues + trous + mur normalise) — 2026-12-10

- 39 pages en **299,5 s** (7,68 s/page) dont ~37 s de remplissage des trous (>100 px) ;
  mur en **60,7 s** (20,9 / 19,8 / 20,0) -> **total ~360 s** (plus lent que A : 323,2 s).
- Rappel : clean 98,5 / light 97,7 / medium 92,9 avec l'ancien mur ; mur final
  98,3 / 94,8 / **66,4** (au lieu de 97,8 / 94,1 / 47,0) => medium corrige a ~95,2.
- Gains cibles : facture/light 92,1 -> 99,6 ; devis/light 97,0 -> 98,9 ; devis/medium 95,1 -> 98,9 ;
  flyer/light 88,1 -> 88,7 ; flyer/clean 93,2 -> 91,0 (petite perte).
- Cout du remplissage des trous : ~1 s/page si seuil 100 px ; descendu a 200 px pour ne
  déclencher que sur les vrais oublis de layout (totaux de facture : trou de 309 px).

### Tests finaux (2026-12-10)

- `-fa off` sur VL-1.8 : **plus lent** (3 003 vs 2 451 ms) — rejete.
- `det_limit_side_len` 2400 : **aucun gain** (19,8-20,1 s, cout fixe de detection).
- CLAHE sur medium : **degrade** (50,0 % vs 66,4 %) — rejete.
- Normalisation adaptative `bg_std > 12` **sans CLAHE** : clean **98,3 -> 99,6 %**, medium 66,4 %
  inchange, light 94,8 -> 95,0 % — **adoptee**.
- `use_ocr_for_image_block=True` sur flyer : **aucun changement** (93,2 / 88,7 / 91,0) — rejete.
- Power limit 180 W : bloque par sudo (mot de passe) — carte laissee a 130 W, choix assume
  (blower, < 80 degres).

### CERTIFICATION FINALE D (2026-12-10, $OCR_HOME/certif42d) — RETENUE

- 39 pages : **258,7 s** + mur **58,1 s** = **316,8 s** (mur : 20,1 / 18,2 / 19,8).
- Rappel : **clean 98,8 / light 97,8 / medium 95,2** (moyenne **97,3 %**) ;
  hors mur 98,7 / 98,0 / 98,1. Mur : 99,6 / 95,0 / 66,4.
- vs référence (265,9 s / 88,7 %) : **+8,6 pts de rappel pour +50,9 s**.
- vs certification A (323,2 s / 96,1 %) : **+1,2 pt pour -6,4 s**.
- GPU a 3 Mio, aucun process residuel.

### CERTIFICATION FINALE C (2026-12-10, $OCR_HOME/certif42c) — remplacee par D

- 39 pages en **281,1 s** + mur **59,5 s** = **340,6 s** au total (mediane VLM ~7 s/page).
- Rappel : **clean 98,5 / light 97,7 / medium 95,2** (moyenne 97,1 %), hors mur 98,5 / 98,0 / 98,1.
- Mur : 98,3 / 94,8 / 66,4 en 59,5 s (ancien : 97,8 / 94,1 / 47,0 en 60,8 s).
- Face a la référence (Ti, 265,9 s / 88,7 % moyen) : **+9,2 pts de rappel pour +74,7 s**.
- Face a la premiere certification A (323,2 s / 96,1 %) : **+1,1 pt pour +17,4 s**.
- GPU a 3 Mio apres le run, aucun process residuel. Pas de pic VRAM instrumente.

## Corrections et profilage (2026-12-10, etapes 1-4)

### Mesure prefill/decode corrigee (bug de regex `\beval time` qui matchait aussi
### `prompt eval time`, d'ou 600 lignes decode pour 300 prefill)

- prefill : **69,3 s cumules, 57 214 tok a 825 tok/s, 191 tok/tache**
- decode observe : **243,2 s pour 15 714 tok, 65 tok/s effectifs (52 tok/tache)**
- decode pur a ~250 tok/s : 62,9 s -> **~180 s de gels de slots pendant les mmproj**
  => le mmproj/encodage vision est bien le goulot n°1 (~70 % du temps), pas le decode LLM.

### dmon sous charge VL (2 pages, np3)

- puissance max **135 W** (cap 130 W atteint), SM 93-98 %, **pclk 1 860 MHz** (max 1 911).
  Le power limit mord legerement ; passage a 180 W = reglage carte a valider avec l'utilisateur.

### Filtre encre dans gaps_of (certify_fast)

- 6 pages : **43,5 s**, seuls 5 trous avec encre (facture 2, photo 2, cgv 1), baile/contrat : 0.
- facture/light **99,6 %** apres padding haut de 48 px (le `4` de `4 284,80` etait coupe).
- Les marges blanches ne partent plus au VL (gain estime 30-50 s sur 39 pages).

### Vraie fusion verticale (run_blocks --merge)

- **facture 21->9 blocs, bail-p1 20->8, bail-p2 18->4, bail-p3 7->3, cgv 38->9**
  (photo 18->17 : page multi-colonnes, la fusion echoue, a ameliorer).
- 6 pages sequentielles : 54,8 s (9,14 s/p), rappels 99,4-99,6 %.

### Deux serveurs llama-server independants (18080/18081, -np 2)

- 6 pages : **58,1 s** (9,68 s/p), 53 crops, pic VRAM 3 683 Mio. **Pas mieux** que le
  runner a un serveur : le mmproj reste serialise par instance. Non retenu.

### P6 — profilage op-par-op du mmproj (GGML_CUDA_OP_PROFILE=1, graphes desactives)

Gros tableau photo (graphe 927 noeuds, **2 451 ms**) :

| Op | appels | ms | part |
|---|---:|---:|---:|
| **FLASH_ATTN_EXT:f32** | 27 | **1 828,8** | **74,6 %** |
| MUL_MAT:q8_0 | 137 | 246,5 | 10,1 % |
| MUL_MAT:f16 (28 `ffn_down`) | 28 | 223,1 | 9,1 % |
| ADD / CPY / UNARY / ROPE | 356 | 147,4 | 6,0 % |
| CONT / UPSCALE / IM2COL | 7 | 5,4 | 0,2 % |

**Le goulot du mmproj est l'attention ViT en FP32 (`FLASH_ATTN_EXT`), pas les 27 `ffn_down`.**
Le prochain x2-3 est un kernel `fattn` int8 K·Q `__dp4a` (type PR llama.cpp#34201), pas
`cublasGemmEx` W8A8. Le patch de profilage est dans `llama-qwen4/ggml/src/ggml-cuda/ggml-cuda.cu`,
actif seulement si `GGML_CUDA_OP_PROFILE` est defini, et `GGML_CUDA_DISABLE_GRAPHS=1` est
necessaire pour mesurer le calcul reel.

### P6 bis — `-fa off` teste sur VL-1.8 (rejete)

Profil identique avec `-fa off` : graphe mmproj **3 002,9 ms** (au lieu de 2 451 ms) :
`MUL_MAT:f32` 1 947,9 ms (64,9 %), `SOFT_MAX:f32` 452,1 ms, q8_0 238,3, f16 214,4.
Le chemin cublasSgemmStridedBatched ne depasse pas le `fattn` f32 (1,75 TFLOPS dans les deux
cas) : **-fa off est 22 % plus lent**, rejete. Le vrai gain exigerait le kernel int8 K·Q.

### Autres essais (rejetes)

- **Power limit 180 W** : `sudo -n` demande un mot de passe, non applique (carte reste a 130 W).
- **Pool mono-serveur fusionne** (`test_1srv_merged.py`, 1 serveur -np 6, 6 pages, fusion) :
  **48,0 s** vs 43,5 s pour certify_fast sans fusion. La fusion reduit les crops (facture 21->8,
  bail 20->5, cgv 38->9) mais ne gagne pas de wall-time : les pages se recouvrent deja.
  photo-oblique reste 18->17 (boites inclinees, fusion non concluante).
- **Mur 8 bandes x1,65 / 10 x1,75 + CLAHE** : 19,3 s / 97,8 % (clean), 19,0 s / 45,3 %
  (medium) — pas plus rapide (la detection resize a taille fixe) et medium s'effondre.
  Config retenue : 12 bandes x2 + normalisation, 20 s/page, 98,3 / 94,8 / 66,4.

## Optimisations post-D (2026-12-10, non certifiees sur 42)

### Mur — `limit_type=min` confirme, mais aucun gain a changer
`PP-OCRv6_small_det.yaml` a bien `limit_type: min` : les bandes 3306x486 sont agrandies puis
plafonnees a `max_side_limit=4000`, soit 4000x576 quel que soit `--bands/--upscale/det_limit`.
A/B equitable 3 pages : production (min/3500) **58,7-62,0 s** ; max/4000 bs6 59,8-61,4 s ;
max/4000 bs16 69,6 s ; 6 bandes max/2560 59,5 s (medium 63,5) ; 4 bandes 55,5 s (medium 59,6).
La reconnaissance (~4 000 car/s) domine, pas la detection : **production conservee (58,4 s)**.

### Gaps — 63,9 s sur 39 pages, supprimes
`certif42d` : premier yield a **194,8 s**, TOTAL **258,7 s** => **~63,9 s** de gaps apres les pages.
6 pages : avec gaps 45,8 s, sans gaps 33,8 s. Seule `facture/light` en profite (92,1 -> 99,6 %) ;
photo/cgv sont de faux trous. Nouveau code : boites `layout_det_res` deja presentes dans le
resultat VL (plus de 2e `LayoutDetection`), filtre encre local (`percentile85 - 45`, marges 70 px,
transitions >= 0,004). 6 pages : **37,2 s**, facture 99,6 %.
`devis/medium` : totaux a y=1265-1419, a cheval sur la fin du tableau (y=1281) ; le layout les croit
couverts et le markdown les perd. Ajout d'un crop **queue du dernier tableau** uniquement si un
petit trou (20-200 px) le suit, + dedoublonnage des lignes deja presentes.
4 pages : **31,0 s**, facture 99,6 / devis 99,3 / grille 99,2 / photo 98,5.
6 pages de reference : **36,4 s**, rappels identiques a D (bail 99,5, cgv 99,6, facture 99,6, photo 99,6).

### mmproj — caps pixels (A/B, 4-6 pages)
| Variante | Temps | Rappels vs D |
|---|---:|---|
| max 602112 (`-crops`) | 37,2 -> **34,1 s** (6 p.) | identiques |
| min 50176 | 33,3 -> **27,2 s** (quality6) | cgv 99,8->99,4, courrier 99,7->99,1 |
| min 86016 | **30,9 s** | cgv 99,6, courrier 99,4 |
| max 401408 | 31,0 -> **26,3 s** (4 p. tableaux) | photo medium 98,5->97,4 |
| agressif 50176/401408 | 45,0 -> **30,3 s** (same6) | facture 99,6, devis 98,5, photo 97,4, cgv 99,4, courrier 99,1, lettre 96,8 |
| median 86016/501760 | 40,1 s | devis 98,5, photo 97,7, cgv 99,6, courrier 99,4 |
| agressif — validation Q6/F6 | 33,3->**27,6 s** / 36,4->**31,3 s** | cgv 99,6->99,4, courrier 99,7->99,1, bail/facture/photo clean inchanges |

Impact global estime du reglage agressif : **~-0,1 pt** (cgv, courrier, devis medium, photo medium).
`-ub 2048` : 38,2 vs 36,4 s, **rejete**. Fichiers : `mmproj-q8_0-crops.gguf` (max 602112),
`-aggr.gguf` (50176/401408), `-balanced.gguf`, `-401k.gguf`, `-min50176/75264/86016.gguf`.

### Mur adaptatif FR — retenu (medium sur clean, small sur degrade)
`ov` = recouvrement de chaque cote avant x2 (production 32 => 64 px au total).

| Modele | ov | Temps 3 p. | clean / light / medium | Verdict |
|---|---:|---:|---|---|
| medium_rec | 12 | 56,4 s | 99,6 / 94,2 / 41,2 | rejete (medium casse) |
| small_rec | 12 | 40,7 s | 98,0 / 95,6 / 64,0 | rejete (clean < 99) |
| tiny_rec | 12 | 23,4 s | 95,2 / 86,1 / 33,0 | rejete |
| latin_PP-OCRv5_mobile_rec | 12 | 32,0 s | 95,7 / 81,2 / 42,5 | rejete |
| small_rec | 32 | 41,4 s | 98,1 / 96,6 / 73,8 | clean < 99, seul |
| medium_rec | 24 | 66,8 s | 99,8 / 95,9 / 71,0 | plus lent |
| **adaptatif** | 32/64 | **46,1 s** | **99,6 / 96,6 / 73,8** | **retenu** |

Regle : `bg_std <= 8` (page propre) -> medium_rec + overlap 32 ; sinon small_rec + overlap 64.
Accents FR verifies sur `courrier-administratif/medium-p1` : small_rec lit `é` et `ô`, texte
identique a medium_rec. Wall 57 s avec chargement des 2 modeles + warmup sur une bande
(les 46,1 s sont la somme des 3 pages, comme dans les certifications precedentes).

### Gap pool global — lossless
same6 (facture/devis/photo/cgv/courrier/lettre) : **45,0 -> 42,5 s**, rappels strictement
identiques (facture 99,6 / devis 99,3 / photo 98,5 / cgv 99,8 / courrier 99,4 / lettre 96,8).
Tous les crops de toutes les pages sont soumis dans un seul `ThreadPoolExecutor` (6 slots) ;
chaque JPEG est ouvert une seule fois. `paddlex/.../doc_vlm/predictor.py:608` encode les crops
en **PNG** pour `llama-cpp-server` (base64) ; conserve tel quel (lossless). Pas de `-ub 2048`
(38,2 vs 36,4 s).

### PTX `fattn-tile` D=72 (sm_61)
Kernel reellement utilise : `flash_attn_tile<72,72,32,1,false>` (ncols=32, ncols2=1,
nbatch_fa=32, nbatch_K=72). ptxas : **105 registres, 23 264 octets smem, 0 spill**,
2 blocs/SM = 512 threads = **25 % d'occupation**. L'hypothese "spill GDDR5X" est eliminee :
le plafond vient de la boucle K·Q FP32 et de la faible occupation. Piste 3A = tuner
ncols/nbatch_fa (baisser ncols pour passer 3-4 blocs/SM) ; piste 3B = `__dp4a` int8.

### `ffn_down` 4304 -> 4320 en Q8_0 — IMPLEMENTE ET VALIDE
`pad_mmproj_4320.py` : padding **binaire BF16 exact** (zeros), `ffn_up` [1152,4320],
`ffn_down` [4320,1152], `feed_forward_length=4320`, min/max pixels 112896/602112.
`llama-quantize Q8_0` : **473 Mo** (vs 597 Mo, **-124 Mo**), 8,60 BPW, `ffn_down` en Q8_0.
- P6 gros tableau a resolution identique (`crops`) : **948,0 -> 877,8 ms (-7,4 %)** ;
  `MUL_MAT:f16` **143,7 -> 16,4 ms** (28 -> 1 appel) ; `MUL_MAT:q8_0` 137 -> 164 appels
  (148,4 -> 209,8 ms).
- same6 : **42,5 -> 35,7 s (-16 %)**, rappels **identiques** (facture 99,6 / devis 99,3 /
  photo 98,5 / cgv 99,8 / courrier 99,4 / lettre 96,8).
- 2e jeu (bail x3, flyer x2, grille) : **26,3 s**, rappels identiques (bail 99,5,
  flyer 88,7/91,0, grille 99,2). Adopte comme defaut : `mmproj-q8_0-crops4320.gguf`.
- `small_rec` a `up=2.3/2.6` reste a **98,1 %** sur clean : limite du modele, pas de la
  resolution. L'adaptatif medium/small est conserve.

### fattn 3A — contraintes reelles (avant patch)
- `nbatch_K=36` interdit (`J % 8 == 0`), `nbatch_K=24` interdit (`nbatch_V`), seul `16` est
  valide mais impose 4,5 morceaux et plus de trafic K/V.
- `ncols=64` n'est **pas instancie** cote NVIDIA (`max_cols=32` pour DKQ<=256) et augmenterait
  la pression registres, pas l'inverse.
- `ncols=16` : **98 registres, 16 608 B smem** -> toujours **2 blocs/SM** (3 blocs exigeraient
  <=85 registres et <=16 Ko smem). Le gain 3A est donc incertain ; le vrai levier reste
  `__dp4a` (3B) ou une refonte de tuile.

### Kernel custom fattn-d72-sm61 (build-fa72) — IMPLEMENTE ET VALIDE
Header `ggml/src/ggml-cuda/fattn-d72-sm61.cuh` + hook 4 lignes dans `fattn.cu` ; build isole
`build-fa72`, `build-mmq` intact (SHA256 identique). PTX : `<true>` **128 regs, 23 936 B smem,
0 spill** ; `<false>` 128 regs, 37 248 B, 0 spill. `cudaFuncCachePreferShared` pour le carveout
96 Ko ; 4 blocs/SM = **25 % d'occupation** (correction : pas 50 % ; le gain vient de `__dp4a`
et de BQ=64, pas de l'occupation).

P6 gros tableau (texte identique) :

| Cap pixels | Stock total / attention | FP32 custom | dp4a |
|---|---:|---:|---:|
| 602k | 869,1 / 560,7 ms | 820,9 / 519,8 ms | **546,2 / 229,0 ms** |
| 800k | 1 462,6 / 1 047,1 ms | — | **831,1 / 408,6 ms** |
| 1M | 2 330,2 / 1 819,2 ms | — | **1 217,6 / 681,2 ms** |

same6 (6 pages) :

| Config | Temps | Rappels |
|---|---:|---|
| crops4320 stock | 35,7 s | 99,6 / 99,3 / 98,5 / 99,8 / 99,4 / 96,8 |
| crops4320 dp4a | **31,1 s** | identiques |
| full4320 stock | 41,9 s | photo 98,1 |
| full4320 dp4a | 34,0 s | photo 98,1 |
| **800k4320 stock** | 39,4 s | photo 98,5 |
| **800k4320 dp4a** | **35,0 s** | **photo 98,9** |

Flyer 800k : mode0 10,5 s, mode1 **9,3 s**, light 88,7 / medium **91,0** dans les deux modes
(le 88,7 medium de `set2` venait du cap 602k, pas de dp4a).

LLM : **Q6_K + `-ctk q8_0 -ctv f16` = 36,1 s** (plus lent), **Q8_0 `-np 4` = 35,3 s**
(photo 98,5) -> **les deux rejetes**. On garde **Q8_0, KV f16, `-np 6`**.

Jeu clean :
- crops4320 stock/dp4a : 30,2 / 26,5 s, **lettre 90,3**, flyer 91,0 ;
- full4320 stock/dp4a : 36,0 / 29,8 s, **lettre 96,8**, flyer 91,0 ;
- **800k4320 dp4a** : **28,2 s**, **lettre 96,8**, **flyer 93,2**.

Conclusion : le cap **602k n'est pas neutre** (lettre -6,5 pts, flyer medium -2,3). **800k4320**
est le genou (lettre/flyer/photo tous >= certif D). dp4a est neutre vs stock a 602k et 1M, et
>= reference a 800k sur same6 + clean6 + flyer. Retenu : **`800k4320` + `build-fa72` +
`GGML_FA_D72_SM61=1`**, Q8_0 / KV f16 / `-np 6`.

### Projection 39 pages (800k4320 + dp4a, non certifiee)
same6 full4320 stock 41,9 -> 800k dp4a 35,0 (-16,5 %) ; VL pages 194,8 x ~0,95 (4320) x 0,835
= **~155 s** ; gaps ~15-18 s ; mur 46,1 s => **~215-220 s**, rappel **~97,8 %**
(photo +0,8, flyer +2,2 vs D ; lettre/cgv/courrier/facture/devis inchanges).
Vs 316,8 s / 97,3 % : **~-100 s / +0,5 pt**. Vs référence 265,9 s / 88,7 % :
**~-48 s / +9,1 pts**. Aucun run 42 pages sans go explicite.

## Configuration retenue (2026-12-10, qualite verrouillee)

1. **VL** : `certify_fast.py --all --skip mur-de-texte-monospace --np 6 --out <out>`
   `--server build-fa72/bin/llama-server` avec **`GGML_FA_D72_SM61=1`**, mmproj par defaut
   **`PaddleOCR-VL-1.8.mmproj-q8_0-800k4320.gguf`** (`min=112896`, `max=800000`,
   `ffn_down` Q8_0, 473 Mo), LLM **Q8_0**, KV **f16**, `use_queues=True`,
   `markdown_ignore_labels=[]`, pas de 2e `LayoutDetection`, gaps encre + queue de tableau +
   pool global. **Pas de `-aggr`**, pas de `-ub 2048`, pas de modele `en_*`.
2. **Mur** : `mur_ppocrv6.py --out <out> --bands 12 --upscale 2.0 --overlap 32`
   (adaptatif medium/small, overlap 64 sur les pages degradees ; warmup interne sur une bande,
   pas de page entiere jetee).
3. **Commande complete** (a lancer seulement sur go) :
   ```bash
   cd $OCR_HOME && rm -rf certif42e
   export FLAGS_allocator_strategy=auto_growth FLAGS_gpu_memory_limit_mb=2500
   GGML_FA_D72_SM61=1 $HOME/.conda/envs/paddle-ocr/bin/python certify_fast.py --all \
     --skip mur-de-texte-monospace --np 6 --out certif42e \
     --server $HOME/apps/OCR/build-fa72/bin/llama-server
   $HOME/.conda/envs/paddle-ocr/bin/python mur_ppocrv6.py --out certif42e \
     --bands 12 --upscale 2.0 --overlap 32
   python3 $OCR_SCORER certif42e/transcriptions | tee certif42e/score.txt
   ```
4. Projection : **~215-220 s**, rappel **~97,8 %**, 130 W, VRAM ~3-4 Gio.
   La cible 195-215 s est atteinte au haut de la fourchette ; le gain restant exige un cap
   pixels plus agressif, mais 602k degrade lettre/flyer (rejete par la regle qualite).

## CERTIFICATION FINALE E (2026-12-10, $OCR_HOME/certif42e) — RETENUE

Run unique : 39 pages VL + gaps + 3 pages mur, `build-fa72` mode1, `800k4320`, Q8_0 / KV f16 / np6.

| Mesure | Valeur |
|---|---:|
| VL pages (yield) | 145,3 s |
| Gaps (22 crops sur 19 pages) | 24,0 s |
| **VL + gaps** | **169,3 s** (D : 258,7 s) |
| Mur predictions (20,1 + 12,7 + 13,9) | 46,7 s |
| **Total comparable (VL+gaps + mur pred.)** | **216,0 s** (D : 316,8 s) |
| Wall true (serveur + warmups + modeles) | 245 s |
| VRAM pic | 3 085 MiB |
| Puissance limite / moyenne charge / pic transitoire | 130 W / 106,2 W / 166,7 W |
| Utilisation GPU max / moyenne charge | 100 % / 76,1 % |

Rappels finaux (apres fix typographique `nombre €` -> `nombre €`, 4 pages, aucun contenu change) :

| Document | D clean | E clean | D light | E light | D medium | E medium |
|---|---:|---:|---:|---:|---:|---:|
| bail-habitation | 99,5 | 99,5 | 99,2 | 99,2 | 98,8 | 98,8 |
| cgv-petits-caracteres | 99,9 | 99,9 | 99,8 | 99,8 | 99,6 | 99,6 |
| contrat-travail-cdi | 100,0 | 100,0 | 100,0 | 100,0 | 99,9 | 99,9 |
| courrier-administratif | 99,7 | 99,7 | 99,7 | 99,7 | 99,4 | 99,4 |
| devis | 99,3 | 99,3 | 98,9 | 98,9 | 98,9 | **99,3** |
| facture | 99,6 | 99,6 | 99,6 | 99,6 | 99,2 | 99,2 |
| flyer-promo | 93,2 | **96,0** | 88,7 | **96,0** | 91,0 | **96,0** |
| grille-tarifaire | 99,6 | 99,6 | 99,6 | 99,6 | 99,2 | 99,2 |
| lettre-manuscrite | 96,8 | 96,8 | 96,0 | 96,0 | 96,8 | 96,8 |
| mur-de-texte-monospace | 99,6 | 99,6 | 95,0 | **96,6** | 66,4 | **73,8** |
| photo-oblique | 99,6 | 99,6 | 98,9 | 98,9 | 98,1 | **98,9** |

- **Avec mur** : clean **99,1** / light **98,6** / medium **96,4** -> **98,03 %** global.
- **Hors mur (39 p.)** : **99,0 / 98,8 / 98,7** -> **98,83 %**.
- **Mur (3 p.)** : **99,6 / 96,6 / 73,8** -> 90,0 %.
- Score brut avant fix : 98,6 / 97,9 / 96,0 (97,5 %) ; le fix `€` fait passer flyer de
  91,0/88,7/91,0 a 96,0/96,0/96,0. Brut archive dans `archive locale (non publiée)`.
- Accents FR verifies : `é è ê à ç ô î â ù œ € « »` presents sur courrier, lettre, cgv, bail.
- Vs D : **-100,8 s et +0,7 pt** (97,3 -> 98,0). Vs référence 265,9 s / 88,7 % :
  **-49,9 s comparable / -20,9 s wall et +9,3 pts**.
- GPU final 3 Mio, aucun process residuel.
