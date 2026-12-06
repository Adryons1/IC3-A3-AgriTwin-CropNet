# 2. Materials and Methods (draft) — CP4

**A3 · AgriTwin — estimarea randamentului porumbului la nivel de comitat, Iowa**  
Dumitru Florin-Adrian · Inteligență Computațională III, Master SIVA

## 2.1. Obiectiv și unitatea de analiză

Obiectivul proiectului este estimarea randamentului anual al porumbului într-un an încă neobservat, pentru a sprijini bugetarea veniturilor agricole. Unitatea de analiză este perechea **comitat × an**, identificată prin codul FIPS. Variabila de răspuns este randamentul USDA NASS exprimat în **BU/AC** (bushels/acru). Proiectul final urmărește o estimare disponibilă până la 31 august, dar experimentele din CP2–CP4 reprezintă o etapă intermediară construită numai din randamentele anuale din trecut.

## 2.2. Date și domeniul experimental

S-au utilizat seriile de randament porumb USDA incluse în colecția CropNet, pentru un pilot fix de **30 de comitate din Iowa** și perioada **2017–2022**. Tabelul conține **180 de observații** și nu are goluri în variabila țintă pentru comitatele selectate. Selecția comitatelor nu este aleatorie și nu trebuie considerată reprezentativă pentru întregul stat. Seturile Sentinel-2 și WRF-HRRR sunt prevăzute în proiect, dar **nu au fost încă aliniate/folosite** la nivel comitat × an; din acest motiv, nu raportăm efectul eliminării lor din model.

## 2.3. Reprezentarea predictivă

Pentru o observație din anul *t*, descriptorii sunt calculați exclusiv din randamentele aceluiași comitat în anii anteriori lui *t*: `lag1` (anul *t−1*), `lag2` (*t−2*), `history_mean` (media anilor anteriori), `history_std` (abaterea standard a acestora), `last3_mean` (media ultimilor cel mult trei ani) și `yearly_change` (diferența dintre *t−1* și *t−2*). Randamentul din anul testat nu intră nici în descriptori, nici în procesarea de antrenare. Exemplele cu cel puțin doi ani de istoric încep în 2019.

## 2.4. Modele și ablație

Comparația include două repere fără antrenare: **media istorică locală** a comitatului și **persistența** (randamentul în *t−1*). Modelul de învățare este `RandomForestRegressor`, cu **300 de arbori**, `max_depth=5`, `min_samples_leaf=3`, `random_state=42` și un singur fir de execuție. Hiperparametrii sunt păstrați din CP2, fără selectare pe anul testat.

Ablația CP4 cuprinde patru variante RF cu aceeași arhitectură și același protocol: (i) toți cei șase descriptori USDA, (ii) fără grupul de lag-uri (`lag1`, `lag2`, `yearly_change`), (iii) fără statisticile istorice agregate (`history_mean`, `history_std`, `last3_mean`) și (iv) numai `lag1`. Aceasta este **o ablație pe grupuri de predictori ai sursei USDA**, nu o ablație între surse independente. Ablația pe surse meteorologie versus satelit se va putea efectua numai după integrarea WRF-HRRR/Sentinel-2.

## 2.5. Protocol experimental pentru cazuri noi

Pentru a verifica generalizarea, comitatele sunt împărțite aleator și reproductibil în **cinci grupuri disjuncte**, câte șase comitate pe grup (`seed=42`). Pentru fiecare an de test **2020, 2021 și 2022** și fiecare grup, RF este antrenat pe celelalte **24 de comitate**, numai cu exemple etichetate în anii **2019 până la *t−1***. Predicțiile se fac exclusiv pentru cele șase comitate excluse din ajustarea acelui model, în anul *t*. Astfel, fiecare comitat contribuie cu exact o predicție pentru fiecare an de test, în total **90 de evaluări comitat × an**. Pentru anul 2022 se obțin 30 de predicții de test din cinci fold-uri.

Comitatele de test nu au furnizat observații în etapa de ajustare a RF din fold-ul propriu. În schimb, **randamentele lor din anii anteriori sunt presupuse cunoscute** și sunt utilizate la formarea descriptorilor, inclusiv pentru baseline. Prin urmare, evaluarea testează transferul modelului către comitate nefolosite la ajustare, **nu** situația unui comitat fără niciun istoric al randamentului. Grupurile sunt aleatoare, nu blocuri geografice compacte, așadar nu testăm transferul către o zonă geografică complet nouă în sens strict.

## 2.6. Metrici și incertitudine

Raportăm eroarea medie absolută (MAE) și rădăcina erorii medii pătratice (RMSE), ambele în BU/AC. Pentru diferențele față de baseline utilizăm convenția `ΔMAE = MAE(model) − MAE(media istorică)`; o valoare pozitivă indică o performanță mai slabă. Intervalele empirice de 95% sunt estimate prin **bootstrap pereche pe comitate** (5.000 de resamplări, `seed=202604`). În analiza agregată, observațiile tuturor celor trei ani ale unui comitat rămân împreună în aceeași resamplare. **Nu reantrenăm** RF la fiecare resamplare: intervalele reflectă variabilitatea erorii de test în cadrul pilotului, condiționată de modelele ajustate, și nu includ incertitudinea reantrenării sau a selecției de comitate.

## 2.7. Reproductibilitate și limite

Experimentul este implementat în `run_cp4.py` și poate fi refăcut folosind `python run_cp4.py`. Fișierele `ablation_cp4_A3.csv` și `outputs/predictions_cp4_A3.csv` păstrează rezultatele pe metodă, an și comitat, iar `outputs/protocol_cp4_A3.json` descrie împărțirea pe fold-uri. Scopul CP4 este diagnosticarea robusteții unui baseline bazat pe istoricul USDA. Deoarece datele actuale **nu includ observații ale sezonului curent**, rezultatele nu demonstrează încă o prognoză realizabilă pe 31 august și nu pot fi extrapolate automat la toate comitatele din Iowa.

**Surse de date:** CropNet, https://huggingface.co/datasets/CropNet/CropNet ; Lin et al., *An Open and Large-Scale Dataset for Multi-Modal Climate Change-aware Crop Yield Predictions*, KDD 2024, https://arxiv.org/abs/2406.06081 .
