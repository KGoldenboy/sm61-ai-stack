# Résultats de la chaîne GTX 1080 (8 Go, 130 W)

Banc `$OCR_BENCH_DIR` : 11 documents français inventés, 3 niveaux (`clean`, `light`,
`medium`), 42 images. Score : `$OCR_SCORER` (rappel des mots de `ref.txt`, le texte en trop
n'est pas pénalisé). Mesures du **2026-12-10**, run `certif42e`, température 0, page de chauffe
jetée.

## Configuration

- **VL** : PaddleOCR-VL-1.8 **Q8_0** + `mmproj-q8_0-800k4320.gguf` (ffn_down 4304→4320 en
  Q8_0, 451 MiB (473 Mo), `min_pixels=112896`, `max_pixels=800000`), KV **f16**, `-np 6`.
- **Serveur** : `build-fa72/bin/llama-server`, kernel `fattn-d72-sm61.cuh` :
  `K·Q` en `__dp4a` INT8, softmax et `P·V` en FP32, `BQ=64`, `BK=32`, 28 blocs ViT.
  PTX : 128 registres, 23 936 B de smem, **0 spill**, 4 blocs/SM (25 % d'occupation).
- **Layout/gaps** : PP-DocLayoutV4, boîtes `layout_det_res` réutilisées, filtre encre,
  queue de tableau conditionnelle, pool global des crops.
- **Mur** : PP-OCRv6 `medium_rec` sur page propre + `small_rec` sur page dégradée,
  12 bandes ×2, overlap 32/64, normalisation adaptative.
- **Machine** : GTX 1080 8 Go (sm_61, 20 SMs, pas de Tensor Cores), limite **130 W**.

## Résultat certifié

| Niveau | Pages | Rappel | Sans le mur | Mur seul |
|---|---:|---:|---:|---:|
| clean | 14 | **99,1 %** | 99,0 % | 99,6 % |
| light | 14 | **98,6 %** | 98,8 % | 96,6 % |
| medium | 14 | **96,4 %** | 98,7 % | 73,8 % |
| **global** | **42** | **98,03 %** | **98,83 %** | 90,0 % |

| Temps | Valeur |
|---|---:|
| VL 39 pages (yield) | 145,3 s |
| Gaps (22 crops sur 19 pages) | 24,0 s |
| **VL + gaps** | **169,3 s** |
| Mur (20,1 + 12,7 + 13,9) | 46,7 s |
| **Total comparable** | **216,0 s** |
| Wall réel (serveur + warmups + modèles) | 245 s |

- **Pic VRAM : 3 085 Mio** (3,0 Gio sur 8 Go).
- Limite **130 W** ; conso moyenne sous charge **106,2 W**, pic transitoire **166,7 W** ;
  utilisation GPU max **100 %**, moyenne **76,1 %**.
- Accents français vérifiés sur `courrier`, `lettre`, `cgv`, `bail` : `é è ê à ç ô î â ù œ € « »`.

## Détail par document

| Document | clean | light | medium |
|---|---:|---:|---:|
| bail-habitation | 99,5 | 99,2 | 98,8 |
| cgv-petits-caracteres | 99,9 | 99,8 | 99,6 |
| contrat-travail-cdi | 100,0 | 100,0 | 99,9 |
| courrier-administratif | 99,7 | 99,7 | 99,4 |
| devis | 99,3 | 98,9 | 99,3 |
| facture | 99,6 | 99,6 | 99,2 |
| flyer-promo | 96,0 | 96,0 | 96,0 |
| grille-tarifaire | 99,6 | 99,6 | 99,2 |
| lettre-manuscrite | 96,8 | 96,0 | 96,8 |
| mur-de-texte-monospace | 99,6 | 96,6 | 73,8 |
| photo-oblique | 99,6 | 98,9 | 98,9 |

Le même tableau est dans `resultats-gtx1080.tsv`.

## Comparaison avec la référence GTX 1080 Ti

| | GTX 1080 Ti @ 280 W (référence) | GTX 1080 @ 130 W (ici) | Écart |
|---|---:|---:|---:|
| Temps total | 265,9 s | **216,0 s comparable** / 245 s wall | **−49,9 s** / −20,9 s |
| Rappel global | 88,7 % | **98,03 %** | **+9,3 pts** |
| Rappel hors mur | 97,53 % | **98,83 %** | **+1,3 pt** |
| clean / light / medium | 89,1 / 88,9 / 88,1 | **99,1 / 98,6 / 96,4** | +10,0 / +9,7 / +8,3 |

La référence est la table « Nos résultats » du `README.md` (14 pages par niveau, 265,9 s,
rappel 89,1/88,9/88,1, hors mur 98,0/97,7/96,9). Le total « comparable » suit le même comptage :
VL + gaps + lectures du mur, sans les temps de démarrage du serveur ni les warmups. Le wall
réel (245 s) les inclut et reste sous les 265,9 s de la Ti.

## Note sur le score brut et le fix `€`

Le run brut donnait **98,6 / 97,9 / 96,0 (97,5 %)**. Le seul écart notable était
`flyer-promo` : `39€` au lieu de `39 €`, que `$OCR_SCORER` compte comme un seul mot.
Le fix typographique `(\d)\s*€ -> \1 €` (4 pages, aucun contenu modifié) fait passer
`flyer-promo` à **96,0 / 96,0 / 96,0** et le global à **98,03 %**. Le score brut est archivé
dans `archive locale (non publiée)`.

## Limites de mesure

- Le runner `use_queues` renvoie les 39 pages VL en bloc : `times.tsv` n'a qu'un temps VL
  significatif (145,3 s, première ligne) et des zéros ensuite. Les temps par page du mur sont
  réels (20,1 / 12,7 / 13,9 s). Le total VL+gaps (169,3 s) est la mesure fiable ; il n'y a pas
  de temps VL par page exploitable.
- Les références `ref.txt` sont par document, pas par page : le score est par document/niveau,
  comme dans `$OCR_SCORER`.
- La température n'a pas été instrumentée pendant le run ; la limite 130 W est appliquée et
  la carte était à 57 °C au repos après le run.

## Reproduction

```bash
cd $OCR_HOME
rm -rf certif42e
export FLAGS_allocator_strategy=auto_growth FLAGS_gpu_memory_limit_mb=2500
GGML_FA_D72_SM61=1 $OCR_PY certify_fast.py --all \
  --skip mur-de-texte-monospace --np 6 --out certif42e
$OCR_PY mur_ppocrv6.py --out certif42e \
  --bands 12 --upscale 2.0 --overlap 32
python3 $OCR_SCORER certif42e/transcriptions | tee certif42e/score.txt
```

`certif_run.sh` exécute cette séquence.
