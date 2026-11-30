<p align="center">
  <img src="docs/assets/hero.svg" alt="Neural Network Foundation Â· Day 16 Â· Buá»•i 1 Track 4" width="100%">
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-2e548a?style=flat-square">
  <img alt="PyTorch CPU" src="https://img.shields.io/badge/PyTorch-CPU%20only-c83538?style=flat-square">
  <img alt="Lab" src="https://img.shields.io/badge/lab-120%20ph%C3%BAt-1a3355?style=flat-square">
  <img alt="Dataset" src="https://img.shields.io/badge/data-GTSRB%2043%20l%E1%BB%9Bp-2f8f5b?style=flat-square">
  <img alt="Track" src="https://img.shields.io/badge/AI20K-K5%20%C2%B7%20Day%2016%20%C2%B7%20Track%204-667085?style=flat-square">
</p>

<h3 align="center">Dáº¡y má»™t máº¡ng nÆ¡-ron nháº­n 43 loáº¡i biá»ƒn bĂ¡o.<br>Rá»“i há»c cĂ¡ch <em>nhĂ¬n</em> nĂ³ há»c: Ä‘Ăºng á»Ÿ Ä‘Ă¢u, sai á»Ÿ Ä‘Ă¢u, vĂ¬ sao.</h3>

---

**Day 16 Â· Buá»•i 1 Track 4 Â· BĂ i ná»™p cĂ¡ nhĂ¢n.** Xem [hÆ°á»›ng dáº«n ná»™p bĂ i](SUBMISSION.md).

Xe tá»± hĂ nh pháº£i biáº¿t ngay Ä‘Ă³ lĂ  biá»ƒn STOP hay giá»›i háº¡n tá»‘c Ä‘á»™. Trong 120 phĂºt báº¡n huáº¥n luyá»‡n má»™t **MLP** nháº­n biá»ƒn bĂ¡o **ngay trĂªn laptop (CPU)**, váº·n tá»«ng nĂºm (learning rate, momentum, optimizer, batch, dropoutâ€¦) vĂ  Ä‘á»c ra Ä‘iá»u chĂºng lĂ m vá»›i Ä‘Æ°á»ng cong loss, vá»›i tá»«ng áº£nh Ä‘oĂ¡n Ä‘Ăºng/sai, vá»›i gradient cá»§a tá»«ng lá»›p.

Má»¥c tiĂªu khĂ´ng pháº£i *gĂµ* backprop, mĂ  lĂ  **kiá»ƒm soĂ¡t Ä‘Æ°á»£c má»™t láº§n huáº¥n luyá»‡n**: Ä‘oĂ¡n trÆ°á»›c káº¿t quáº£, nhĂ¬n Ä‘Æ°á»ng cong Ä‘á»ƒ biáº¿t mĂ´ hĂ¬nh *underfit* hay *overfit*, nháº­n ra gradient *ná»•* hay *biáº¿n máº¥t*, rá»“i giáº£i thĂ­ch báº±ng báº±ng chá»©ng.

## Báº¡n sáº½ nhĂ¬n tháº¥y gĂ¬

Má»—i hĂ¬nh dÆ°á»›i Ä‘Ă¢y lĂ  **má»™t dĂ²ng lá»‡nh** (`L.viz.â€¦`). Xem `example.ipynb` Ä‘á»ƒ biáº¿t chĂºng trĂ´ng ra sao trĂªn má»™t láº§n cháº¡y tháº­t, Ä‘Ă£ cháº¡y sáºµn.

<table>
<tr>
<td width="50%"><img src="docs/assets/predictions.png" alt="áº¢nh Ä‘oĂ¡n Ä‘Ăºng (khung xanh) vĂ  sai (khung Ä‘á»)"></td>
<td width="50%"><img src="docs/assets/overfit.png" alt="Overfit: val loss tÄƒng trá»Ÿ láº¡i"></td>
</tr>
<tr>
<td><sub><b>ÄĂºng / sai.</b> <code>L.viz.predictions(r)</code>: khung xanh lĂ  Ä‘Ăºng, Ä‘á» lĂ  sai, kĂ¨m tĂªn tháº­t â†’ tĂªn Ä‘oĂ¡n vĂ  xĂ¡c suáº¥t.</sub></td>
<td><sub><b>Overfit.</b> <code>L.viz.curves(r)</code>: train gáº§n hoĂ n háº£o, nhÆ°ng val loss tÄƒng trá»Ÿ láº¡i.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/assets/vanishing.png" alt="Gradient biáº¿n máº¥t: báº­c thang qua cĂ¡c lá»›p"></td>
<td width="50%"><img src="docs/assets/exploding.png" alt="Gradient ná»•: tÄƒng theo cáº¥p sá»‘ nhĂ¢n Ä‘áº¿n NaN"></td>
</tr>
<tr>
<td><sub><b>Gradient biáº¿n máº¥t.</b> <code>L.viz.gradients(r)</code>: máº¡ng sĂ¢u dĂ¹ng sigmoid, lá»›p Ä‘áº§u chá»‰ cĂ²n cá»¡ 10â»â´.</sub></td>
<td><sub><b>Gradient ná»•.</b> learning rate quĂ¡ lá»›n: gradient tÄƒng theo cáº¥p sá»‘ nhĂ¢n cho tá»›i khi thĂ nh NaN.</sub></td>
</tr>
</table>

## Chuáº©n bá»‹ trÆ°á»›c buá»•i há»c

DĂ¹ng Python **3.10 trá»Ÿ lĂªn** vĂ  cháº¡y cĂ¡c lá»‡nh tá»« thÆ° má»¥c gá»‘c cá»§a repo. BÆ°á»›c chuáº©n bá»‹ dá»¯ liá»‡u táº£i khoáº£ng 224 MB.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/prepare_data.py
.\.venv\Scripts\python.exe check_setup.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/prepare_data.py
.venv/bin/python check_setup.py
```

> [!TIP]
> TrĂªn Linux, Ä‘á»ƒ cĂ i báº£n PyTorch CPU, cháº¡y `.venv/bin/python -m pip install "torch>=2.6" --index-url https://download.pytorch.org/whl/cpu` trÆ°á»›c khi cĂ i `requirements.txt`.

Khi tháº¥y â€œSáºµn sĂ ngâ€, má»Ÿ `starter.ipynb` báº±ng JupyterLab trong mĂ´i trÆ°á»ng áº£o. TrĂªn Windows cháº¡y `.\.venv\Scripts\python.exe -m jupyterlab starter.ipynb`. TrĂªn macOS hoáº·c Linux cháº¡y `.venv/bin/python -m jupyterlab starter.ipynb`.

## Luá»“ng cá»§a buá»•i lab

```mermaid
flowchart LR
    P["TrÆ°á»›c buá»•i<br/>cĂ i + táº£i dá»¯ liá»‡u"] --> M["PhĂºt 0<br/>coach Ä‘Æ°a mĂ£ phiĂªn"]
    M --> A["A Â· Thá»­ nghiá»‡m Ä‘áº§u<br/>report: Ä‘Ăºng/sai,<br/>Ä‘Æ°á»ng cong, gradient"]
    A --> D["Cháº©n Ä‘oĂ¡n<br/>vĂ¬ sao A kĂ©m?"]
    D --> E["C â†’ H<br/>Ä‘oĂ¡n trÆ°á»›c, cháº¡y,<br/>quan sĂ¡t"]
    E --> T["Tinh chá»‰nh<br/>val &gt; 90% Ä‘á»ƒ ná»™p"]
    T --> S["PhĂºt 80<br/>coach phĂ¡t test<br/>â†’ predictions.csv"]
    S --> R["TrĂ¬nh bĂ y<br/>4 nhĂ³m Ă— 5 phĂºt<br/>3 hĂ¬nh má»—i nhĂ³m"]
```

| ThĂ­ nghiá»‡m | Báº¡n Ä‘á»•i gĂ¬ | Hiá»‡n tÆ°á»£ng cáº§n tĂ¬m trĂªn hĂ¬nh |
|---|---|---|
| **A** | cáº¥u hĂ¬nh khá»Ÿi Ä‘iá»ƒm | train vĂ  val cĂ¹ng tháº¥p, Ä‘Æ°á»ng cong cĂ²n Ä‘ang Ä‘i xuá»‘ng |
| **B** | chuáº©n hoĂ¡ Ä‘áº§u vĂ o | thang Ä‘o Ä‘áº§u vĂ o áº£nh hÆ°á»Ÿng tháº¿ nĂ o tá»›i tá»‘c Ä‘á»™ há»c |
| **C** | momentum | Ä‘Æ°á»ng loss mÆ°á»£t vĂ  dá»‘c hÆ¡n |
| **D** | learning rate (thang log) | quĂ¡ nhá»: underfit Â· vĂ¹ng tá»‘t Â· quĂ¡ lá»›n: **phĂ¢n ká»³, gradient ná»•** |
| **E** | optimizer (SGD, Adam, AdamW, RMSProp), giá»¯ lr khi so sĂ¡nh Ä‘áº§u tiĂªn | tĂ¡c Ä‘á»™ng cá»§a optimizer, sau Ä‘Ă³ dĂ² lr riĂªng cho optimizer Ä‘Ă£ chá»n |
| **F, F-lr** | F Ä‘á»•i batch size, F-lr giá»¯ batch size vĂ  dĂ² lr | tĂ¡c Ä‘á»™ng riĂªng cá»§a batch size vĂ  val tá»‘t nháº¥t sau khi dĂ² lr |
| **G** | Ä‘á»™ rá»™ng, Ä‘á»™ sĂ¢u, **hĂ m kĂ­ch hoáº¡t** | dung lÆ°á»£ng mĂ´ hĂ¬nh; sigmoid sĂ¢u â†’ **gradient biáº¿n máº¥t** |
| **H** | sá»‘ epoch | **overfit**: train tá»‘t lĂªn, val dá»«ng hoáº·c xáº¥u Ä‘i |
| **I, J** | dropout, weight decay | khoáº£ng cĂ¡ch trainâ€“val thu háº¹p |
| **K, L** | lá»‹ch lr, nhiá»…u Ä‘áº§u vĂ o, label smoothing | ká»¹ thuáº­t ngoĂ i bĂ i giáº£ng (báº­c Boss) |

## Luáº­t chÆ¡i

> [!IMPORTANT]
> - Má»—i thĂ­ nghiá»‡m chá»‰ Ä‘á»•i **má»™t** tham sá»‘ so vá»›i lÆ°á»£t tham chiáº¿u Ä‘Ă£ cháº¡y. Gá»i `L.predict(...)` trÆ°á»›c má»—i láº§n cháº¡y, ká»ƒ cáº£ `final`, vĂ  ghi lÆ°á»£t tham chiáº¿u cĂ¹ng lĂ½ do trong `runs.csv`.
> - Chá»‰ dĂ¹ng `val` Ä‘á»ƒ chá»n cáº¥u hĂ¬nh. KhĂ´ng huáº¥n luyá»‡n hay chá»n tham sá»‘ trĂªn áº£nh test.
> - **Seed láº¥y tá»« mĂ£ sá»‘ + mĂ£ phiĂªn.** Coach Ä‘Æ°a *mĂ£ phiĂªn* á»Ÿ **Ä‘áº§u buá»•i lab** (khĂ´ng cĂ´ng bá»‘ trÆ°á»›c). KhĂ´ng Ä‘á»•i seed á»Ÿ báº£n ná»™p.
> - **Chá»‰ ná»™p khi accuracy val > 90%.** `save_submission` tá»« chá»‘i náº¿u chÆ°a Ä‘áº¡t; tiáº¿p tá»¥c tinh chá»‰nh rá»“i ná»™p sau.
> - Chá»‰ dĂ¹ng MLP (Linear, hĂ m kĂ­ch hoáº¡t, Dropout; â‰¤ 2 triá»‡u tham sá»‘) trĂªn Ä‘áº·c trÆ°ng cá»§a `labkit`. KhĂ´ng CNN, khĂ´ng mĂ´ hĂ¬nh tiá»n huáº¥n luyá»‡n.
> - ÄÆ°á»£c dĂ¹ng agent Ä‘á»ƒ há»i vĂ  hiá»ƒu. BĂ i Ä‘Æ°á»£c cháº¥m cáº£ **quĂ¡ trĂ¬nh** (`runs.csv`), **tĂ¡i láº­p**, bĂ¡o cĂ¡o vĂ  báº£o vá»‡ miá»‡ng. DĂ¹ng trá»ng sá»‘ cá»§a báº¡n khĂ¡c sáº½ bá»‹ phĂ¡t hiá»‡n (coach so trá»ng sá»‘ vĂ  huáº¥n luyá»‡n láº¡i tá»« `config.json`).

## Cháº¥m Ä‘iá»ƒm

100 Ä‘iá»ƒm cÆ¡ báº£n (Ä‘á»™ chĂ­nh xĂ¡c 35 Â· dá»± Ä‘oĂ¡n vĂ  quĂ¡ trĂ¬nh 20 Â· cháº©n Ä‘oĂ¡n vĂ  giáº£i thĂ­ch 20 Â· báº£o vá»‡ miá»‡ng 15 Â· tĂ¡i láº­p 10) **cá»™ng tá»‘i Ä‘a +10** theo báº­c accuracy (â‰¥ 91,5% Â· 92,5% Â· 93,5% Â· 95%). Chi tiáº¿t, vĂ­ dá»¥ tĂ­nh Ä‘iá»ƒm: **[`Rubric.md`](Rubric.md)**.

## Ná»™p bĂ i

Xem [hÆ°á»›ng dáº«n ná»™p Day 16](SUBMISSION.md) Ä‘á»ƒ Ä‘áº·t tĂªn repo theo máº«u `K5-L3-Track4-DAY16-â€¦`, kiá»ƒm Ä‘á»§ tá»‡p, Ä‘áº©y lĂªn GitHub vĂ  gá»­i link trÆ°á»›c háº¡n.

## Báº£n Ä‘á»“ repo

```text
starter.ipynb      notebook cá»§a báº¡n (trá»‘ng)         example.ipynb     báº£n máº«u ÄĂƒ CHáº Y, cĂ³ Ä‘á»§ hĂ¬nh
labkit/            data Â· features Â· model Â· train Â· viz Â· submit   (docstring Google-style)
scripts/prepare_data.py      táº£i áº£nh, chia train/val, tĂ­nh HOG + mĂ u
check_setup.py     kiá»ƒm tra mĂ´i trÆ°á»ng              data/  nguá»“n, link, trĂ­ch dáº«n, hÆ°á»›ng tá»«ng bÆ°á»›c
AGENTS.md          dĂ nh cho agent Ä‘ang giĂºp báº¡n     REPORT_TEMPLATE.md  máº«u bĂ¡o cĂ¡o
Rubric.md          cĂ¡ch cháº¥m Ä‘iá»ƒm vĂ  Ä‘iá»ƒm cá»™ng
docs/ly-thuyet-bo-sung.md    Ä‘á»c thĂªm: máº¡ng sĂ¢u, khá»Ÿi táº¡o, momentum, F1 theo lá»›p
```

## Dá»¯ liá»‡u

**GTSRB** (German Traffic Sign Recognition Benchmark): 43 loáº¡i biá»ƒn bĂ¡o giao thĂ´ng Äá»©c. Repo **khĂ´ng chá»©a dá»¯ liá»‡u**; `scripts/prepare_data.py` táº£i áº£nh train tá»« [Hugging Face `tanganke/gtsrb`](https://huggingface.co/datasets/tanganke/gtsrb), resize 32Ă—32, chia **train 22 770 / val 3 870** theo khá»‘i 30 áº£nh (cĂ¹ng má»™t biá»ƒn náº±m cĂ¹ng má»™t phĂ­a), tĂ­nh **1812 Ä‘áº·c trÆ°ng** má»—i áº£nh (HOG 1764 + lÆ°á»›i mĂ u 48). Nguá»“n, link, cĂ¡ch chia, cĂ¡ch tĂ­nh HOG, trĂ­ch dáº«n vĂ  tĂ¬nh tráº¡ng giáº¥y phĂ©p: xem **[`data/README.md`](data/README.md)**.

<details>
<summary><b>Lá»—i thÆ°á»ng gáº·p</b></summary>

| Triá»‡u chá»©ng | NguyĂªn nhĂ¢n | CĂ¡ch gá»¡ |
|---|---|---|
| `ChÆ°a cĂ³ dá»¯ liá»‡u. Cháº¡y trÆ°á»›c: python scripts/prepare_data.py` | chÆ°a chuáº©n bá»‹ dá»¯ liá»‡u | cháº¡y bÆ°á»›c 2 á»Ÿ trĂªn |
| `Cáº¢NH BĂO: dá»¯ liá»‡u KHĂC manifest` | nguá»“n dá»¯ liá»‡u Ä‘Ă£ Ä‘á»•i | dá»«ng, bĂ¡o coach |
| `ModuleNotFoundError: skimage` | thiáº¿u thÆ° viá»‡n | `pip install -r requirements.txt` |
| `Äiá»n GUESSâ€¦` hoáº·c `ChÆ°a Ä‘iá»n giĂ¡ trá»‹ cho: [...]` | Ă´ cĂ²n chá»— trá»‘ng | Ä‘iá»n giĂ¡ trá»‹ trÆ°á»›c khi cháº¡y |
| `save_submission` bĂ¡o val chÆ°a vÆ°á»£t 90% | cáº¥u hĂ¬nh chÆ°a Ä‘á»§ tá»‘t | tinh chá»‰nh tiáº¿p; chá»‰ ná»™p khi vÆ°á»£t 90% |
| accuracy ráº¥t tháº¥p, `diagnose` bĂ¡o "phĂ¢n ká»³" | learning rate quĂ¡ lá»›n | giáº£m lr 10 láº§n, báº­t `normalize` |
| cháº¡y ráº¥t lĂ¢u | CPU yáº¿u, batch nhá», nhiá»u epoch | batch 128â€“512, giáº£m epoch |

</details>

## GĂ³p Ă½ bĂ i lab (30 giĂ¢y)

Má»Ÿ [form gĂ³p Ă½ K5](https://docs.google.com/forms/d/e/1FAIpQLSd8Mh7YkGEn-hnaePgbli4KqJ8-rkzCrFOIjr3YyCcrDs1UHA/viewform?usp=publish-editor) vĂ  chá»n **Day 16** cá»§a Level báº¡n há»c khi lá»±a chá»n Ä‘Ă³ xuáº¥t hiá»‡n. Náº¿u form chÆ°a cĂ³ Day 16, Ä‘á»£i Key Coach thĂ´ng bĂ¡o Ä‘Ă£ cáº­p nháº­t.

## Ghi cĂ´ng

Dá»¯ liá»‡u GTSRB: Stallkamp, Schlipsing, Salmen, Igel, *The German Traffic Sign Recognition Benchmark* (IJCNN 2011) vĂ  *Man vs. computer* (Neural Networks 2012). BibTeX trong [`data/README.md`](data/README.md). VinUniversity Â· AI20K Â· Track 4.
