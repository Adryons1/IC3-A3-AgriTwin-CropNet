# AgriTwin — estimarea randamentului porumbului în Iowa

**Inteligență Computațională III · Master SIVA · A3**  
Dumitru Florin-Adrian

Proiectul urmărește estimarea randamentului anual al porumbului la nivel de comitat în statul Iowa (SUA). Rezultatul ar urma să sprijine planificarea veniturilor agricole înainte de recoltare, ideal folosind date meteorologice și satelitare disponibile până la 31 august.

În primele experimente am pornit de la o referință mai simplă, bazată pe istoricul randamentelor USDA. Aceasta ajută la verificarea protocolului de evaluare înainte de integrarea surselor multimodale.

## Date

Am utilizat partea USDA din [CropNet](https://huggingface.co/datasets/CropNet/CropNet), pentru **30 de comitate din Iowa, 2017–2022**. Fișierul `data/usda_corn_iowa_pilot30_2017_2022.csv` are **180 de înregistrări comitat × an** și ținta `yield_bu_ac`, în bushels/acru. Pilotul nu este un eșantion aleatoriu al tuturor comitatelor din Iowa.

Predictorii sunt calculați numai din randamentele **anterioare anului prezis**: `lag1`, `lag2`, `history_mean`, `history_std`, `last3_mean` și `yearly_change`. Datele Sentinel-2 și WRF-HRRR nu sunt încă integrate, deci rezultatele de mai jos nu reprezintă predicții bazate pe condițiile sezonului în curs.

## Etapele de evaluare

- **CP2:** test temporal pentru anul 2022; baseline media istorică versus persistență și Random Forest.
- **CP3:** evaluare de tip *rolling* pe 2020, 2021 și 2022, cu intervale bootstrap de 95% pe comitate.
- **CP4:** evaluare mai dificilă, în care fiecare model RF prezice **comitate excluse din antrenarea sa**, în ani ulteriori celor de antrenare. Sunt comparate patru seturi de descriptori istorici USDA.

La CP4 am folosit **5 grupuri de câte 6 comitate** (`seed=42`). Pentru fiecare an-țintă din 2020–2022, RF învață numai din celelalte 24 de comitate, folosind exemple din 2019 până în anul anterior testului. Istoricul vechi al comitatului de test rămâne disponibil pentru construirea predictorilor și pentru baseline. Grupurile sunt aleatoare, **nu** regiuni geografice compacte.

Random Forest are 300 de arbori, `max_depth=5`, `min_samples_leaf=3` și `random_state=42`. Hiperparametrii au fost păstrați pentru toate variantele.

## Rezultate CP4 — anul 2022

| Variantă | MAE (BU/AC) | RMSE (BU/AC) | ΔMAE față de media istorică |
|:--|--:|--:|--:|
| **Media istorică** | **11,47** | **14,01** | **0,00** |
| Persistență | 13,22 | 15,94 | +1,75 |
| RF fără lag-uri | 15,63 | 17,92 | +4,16 |
| RF doar cu `lag1` | 17,66 | 21,88 | +6,19 |
| RF cu toți descriptorii USDA | 30,94 | 33,73 | +19,47 |
| RF fără agregări istorice | 31,98 | 34,68 | +20,51 |

*MAE mai mic indică o eroare mai mică. Diferența pozitivă față de baseline înseamnă deteriorarea rezultatului.*

Intervalul bootstrap de 95% pentru `ΔMAE` al variantei RF cu toți descriptorii față de media istorică este **[+14,68; +23,80] BU/AC**. Rezultatul este nefavorabil modelului RF. Pentru intervale am resamplat cele 30 de comitate în perechi cu predicțiile și țintele lor, de 5.000 de ori; RF nu a fost reantrenat la resamplare.

Pe toate cele trei perioade de test **2020–2022**, MAE total este **17,74 BU/AC** pentru media istorică și **25,93 BU/AC** pentru RF cu toți predictorii.

![Ablația CP4 (anul 2022)](outputs/ablation_cp4_A3.png)

### Ce măsoară ablația

Am eliminat pe rând grupuri de predictori derivați din **aceeași sursă USDA**. Acest experiment nu permite concluzii despre contribuția datelor meteorologice sau satelitare. O ablație de surse propriu-zisă — de exemplu HRRR versus HRRR + Sentinel-2 — este **neexecutată** la CP4, deoarece fișierele respective nu sunt încă aliniate la nivel de comitat și an. Situația fiecărei surse este păstrată explicit în `outputs/source_availability_cp4_A3.csv`.

## Cum se rulează

```bash
python -m pip install -r requirements.txt
python run_cp2.py
python run_cp3.py
python run_cp4.py
```

Pentru CP4 sunt produse:

| Fișier | Conținut |
|:--|:--|
| `ablation_cp4_A3.csv` | MAE, RMSE, intervale bootstrap și diferențe față de baseline |
| `outputs/predictions_cp4_A3.csv` | Predicțiile pentru fiecare comitat și an testat |
| `outputs/ablation_cp4_A3.png` | Figura comparativă pentru 2022 |
| `outputs/source_availability_cp4_A3.csv` | Sursele folosite și sursele încă indisponibile |
| `outputs/protocol_cp4_A3.json` | Grupurile de comitate, anii, seed-urile și parametrii |
| `Methods_A3_CP4.md` | Draftul secțiunii Methods |

## Interpretare și continuare

Datele existente arată că istoricul anual singur nu este suficient pentru a justifica un Random Forest mai complex. La CP4 păstrez întrebarea de cercetare și tema A3, dar propun să schimb reprezentarea de intrare: mai întâi variabile meteorologice disponibile până la 31 august, apoi indici de vegetație Sentinel-2 acolo unde există acoperire.

Limitările actuale sunt mărimea și selecția pilotului, grupurile de comitate necontigue și lipsa datelor din sezonul curent. Rezultatele sunt utile ca diagnostic și punct de referință, nu ca demonstrație a unui model operațional de prognoză la 31 august.

## Referințe

- [CropNet — set de date](https://huggingface.co/datasets/CropNet/CropNet)
- [CropNet — codul autorilor](https://github.com/fudonglin/CropNet)
- Lin et al. (2024), *An Open and Large-Scale Dataset for Multi-Modal Climate Change-aware Crop Yield Predictions*, [arXiv:2406.06081](https://arxiv.org/abs/2406.06081)
