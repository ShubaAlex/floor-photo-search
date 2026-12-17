# Visual Product Search by Photo (Flooring)

**[Русская версия](README.md)**

![Status: live on the website](https://img.shields.io/badge/status-live_on_the_website-2ea44f) ![Notebooks: 2](https://img.shields.io/badge/notebooks-2-blue) ![CPU, no paid APIs](https://img.shields.io/badge/CPU-no_paid_APIs-lightgrey)

A customer uploads a photo of a floor: a designer's project, a visualisation, a picture from the internet. The service finds the floor in the photo, recognises the laying pattern and material, compares the floor with an online flooring store's catalogue by colour and shows similar products. Everything runs on open models, on a regular CPU, with no paid APIs.

The task is split into two parts, each with its own notebook showing the full path to the solution. The notebooks are in Russian.

| | part | what's inside | main result |
|---|---|---|---|
| 1 | [**Laying pattern and material**](pattern_material/floor_pattern_material.ipynb) | manual labelling of 10,613 photos, four neural networks compared, honest validation by collection, choice of classifier | pattern **0.953**, material **0.996** on unseen collections |
| 2 | [**Search by colour and texture**](color_texture/floor_color_texture.ipynb) | floor mask, patches, DINOv2 and CIELAB, settings tuned on one half of the queries and checked on the other | correct product in the top 10: **22 → 32 %**, on the first page: **35 → 57 %** |

```
                 customer's photo
                        │
                        ▼
             where is the floor (UperNet,
             colour-based fallback)
                        │
         ┌──────────────┼────────────────────┐
         ▼              ▼                    ▼
    floor colour   floor texture      pattern and material
     (CIELAB)        (DINOv2)        (SigLIP 2 + DINOv2,
         │              │           logistic regression)
         └──────┬───────┘                    │
                ▼                            │
     on the website: colour only             │
          (part 2)                           │
                │                            │
                └─────────────┬──────────────┘
                              ▼
       results: products with the same pattern and material first
```

![Search by photo on the website: herringbone detected, filter set automatically](pattern_material/images/site_herringbone.jpg)

## Why

Customers don't know collection names. They know what the floor looks like and come with a picture: "I want this one". According to the store's managers, most of them have a designer's project where both the colour and the laying pattern are already chosen. Without the service, a manager scrolls through hundreds of decors by hand, and the result depends on their experience.

Generic image search compares whole pictures and, for an interior photo, finds a similar room or sofa rather than the floor. So the service is assembled from off-the-shelf open models for this specific task: find the floor first, then compare only the floor.

---

## Part 1. Laying pattern and material

**Notebook:** [pattern_material/floor_pattern_material.ipynb](pattern_material/floor_pattern_material.ipynb)

If the photo shows herringbone and the results show a plank floor of the same tone, the customer won't be satisfied. People rarely use filters, and not everyone knows the difference between classic and French herringbone. So the pattern is recognised from the photo:

- **pattern**: plank, classic herringbone, French herringbone, modular parquet;
- **material**: wood-look or stone-look.

![Four laying patterns](pattern_material/images/patterns.png)

The two herringbones differ only in how the board ends meet: classic has square ends meeting at 90°, French has ends cut at an angle. This is the hardest part of the whole task.

### Data: product cards can't be trusted

The obvious idea is to take the pattern from the product attributes. But product cards often contradict the photo: the card says "herringbone" while the photo shows planks, or vice versa. Training on such labels is pointless, so I labelled the catalogue myself:

1. **Draft labels from product cards** for part of the catalogue, about 5,000 products, then manual cleaning: 417 pattern fixes and 35 material fixes.
2. **First model**: logistic regression on SigLIP 2 embeddings.
3. **Checking the whole catalogue.** The model proposed an answer for every photo, and I checked **every photo** regardless of its confidence, confirming correct answers and fixing errors.

Identical images shared by many products were deduplicated by SHA-256. That left **10,613 unique photos**: about 7,500 products from 791 collections and eight catalogue sections. For the review I built a small FastAPI page with a "model is unsure" filter.

![Labelling: "model is unsure" filter](pattern_material/images/label_unsure.png)

The first model's errors were not random: it took herringbone for planks and confused the two herringbones. And almost all errors sat in low-confidence answers: **photos with confidence below 0.8 made up 23 % of the sample and 92 % of the errors**. Among 4,300 photos with confidence above 0.95 there was not a single error. So on the next catalogue update, low-confidence photos should be reviewed first.

![Share of corrected answers by first-model confidence](docs/pattern_confidence.png)

### Model: frozen embeddings and a linear classifier

The networks are not fine-tuned: the models are large and there are only 10,000 photos. A pretrained network turns each photo into a vector, and a logistic regression with `class_weight="balanced"` is trained on top: there is 12 times less modular parquet than plank.

**Honest validation.** 5-fold cross-validation split **by collection** (`GroupKFold`). Products of one collection usually share a photo shoot: the same interior and angle, only the decor colour changes. When splitting by product, the model recognises a neighbouring product's photo in the test fold, and balanced accuracy comes out 2 points higher than it really is.

**Which network is best.** Four networks, each on the whole photo and on a cropped floor square:

![Four networks compared](docs/pattern_models.png)

- SigLIP 2 is best, but by a small margin: +1.2 points over DINOv2, 95 % interval [+0.3; +2.2] from a bootstrap over collections.
- The pattern is easier to see on the whole photo; for material the input hardly matters.
- Concatenating SigLIP 2 and DINOv2 vectors adds another +1.0 point [+0.3; +1.7]. DINOv2 is already computed in the search for texture, so this addition is almost free.

**Why logistic regression.** On the same features I compared it with a linear SVM, kNN, an MLP, a random forest and gradient boosting:

| classifier | accuracy | balanced accuracy | on hard photos | time |
|---|---|---|---|---|
| **logistic regression** | **0.954** | **0.923** | **0.647** | 15 s |
| linear SVM | 0.955 | 0.920 | 0.624 | 30 s |
| MLP, 512 units | 0.955 | 0.918 | 0.606 | 2 min |
| gradient boosting | 0.945 | 0.887 | 0.542 | 58 min |
| random forest | 0.937 | 0.871 | 0.578 | 1.6 min |
| kNN, 10 neighbours | 0.920 | 0.860 | 0.581 | 7 s |

"Hard photos" are the ones where I corrected the first model. Linear models and the MLP are level; trees are clearly worse: in a neural embedding the meaning is spread across all dimensions, while a tree splits on one feature at a time. Logistic regression has the best balanced accuracy and the best result on hard photos, and it outputs the probabilities shown on the website. I also tuned the main setting of kNN and the MLP separately; the conclusion did not change.

### Result

| | accuracy | balanced accuracy | features |
|---|---|---|---|
| pattern, 4 classes | **0.953** | 0.922 | SigLIP 2 + DINOv2, whole photo |
| material, 2 classes | **0.996** | 0.990 | SigLIP 2, whole photo + floor square |

The new labels helped exactly where the model was weakest: recall for classic herringbone rose **from 0.87 to 0.95**, for French herringbone **from 0.78 to 0.85**. About two thirds of the gain came from the data, the rest from the features.

![Pattern confusion matrix](docs/pattern_confusion.png)

The main remaining error is between the two herringbones. Across catalogue sections, accuracy ranges from 0.92 for vinyl tiles to 0.99 for parquet.

### On the website

The pattern seen in the photo is preselected in the "Pattern" filter, and the page shows what the model saw and with what probability. If the model is wrong, the customer switches the filter in one click. The probability can be trusted: at confidence 0.8 and above, the model answers on 93 % of photos and is right 98 % of the time.

![Plank floor in the photo](pattern_material/images/site_plank.jpg)

The models have been live on the website since December 2026.

---

## Part 2. Search by colour and texture

**Notebook:** [color_texture/floor_color_texture.ipynb](color_texture/floor_color_texture.ipynb)

The question here is different: how to compare the floor in a customer's photo with catalogue products, and how to pick the comparison method honestly out of hundreds of variants.

### Measuring quality without manual labels

A product's gallery usually contains an interior shot with the floor installed. That is a ready-made query with a known answer: **the query is an interior from the product card, the correct answer is the product itself**, and the search runs over the main photos of the whole catalogue. The measurement used the "Laminate" section: 2,052 products and 200 queries, randomly split in half into a **tuning** set (settings are chosen here) and a **control** set (the best variant is checked here once, at the end).

### How it works

1. **Floor mask.** UperNet (ConvNeXt-tiny, ADE20K) in ONNX int8 on CPU. The share of floor selects the mode: interior, close-up or whole frame. The last one is for boards shot from above: the network was trained on rooms and does not see such a board as a floor. White backgrounds touching the frame edge are removed.
2. **Patches.** Square patches of three sizes are placed almost entirely on the floor. For queries they come from the part of the floor nearest to the camera first; patches touching furniture, glare or deep shadow are dropped.
3. **Texture**: DINOv2-small embeddings. **Colour**: CIELAB, difference by CIEDE2000.
4. **Fusion** of the two rankings by rank (Reciprocal Rank Fusion).

![Patches on catalogue photos, cut by the measurement code](color_texture/images/squares_real.jpg)

![Query: interior with light herringbone](docs/search_interior.jpg)

*An interior with light herringbone on the internal search page: the floor is 56 % of the frame, patches come from the part of the floor nearest to the camera, and the results are light oaks of the same tone.*

### Tuning

The heavy part (mask, embeddings, colour) is computed once; switching the comparison method takes a fraction of a second. So the settings were searched in stages: texture, colour, fusion and weights. Below is the best top-10 on the tuning set for each value of each switch:

![Effect of each switch](docs/color_switches.png)

- **Median colour beats the mean** (0.27 vs 0.23): glare and dark joints shift the mean.
- **Lighting correction hurts**: from 0.27 without it to 0.14 at full strength. A beige wall is mistaken for warm light.
- **Fusion by rank** beats summing scores: colour and texture scores live on different scales.
- **A little texture helps**, a lot hurts: the best weight is 0.3.

### Result on the control set

| variant | top-10 | top-48 | MRR |
|---|---|---|---|
| baseline | 0.22 | 0.35 | 0.134 |
| texture only | 0.14 | 0.31 | 0.100 |
| colour only | 0.25 | 0.56 | 0.122 |
| **best: colour + 30 % texture** | **0.32** | **0.57** | **0.194** |

The gain over the baseline is +0.10 [0.00; +0.19] from a bootstrap over collections. The gain of the best variant over colour only is +0.07 [−0.01; +0.17]: on 100 control queries it can't be told apart from chance.

### Decision: colour only

On paper, texture helps a little at the top, but on the control set the effect is within chance, and on the results page the difference is invisible. So the final call was visual: management compared results with and without texture and chose **search by colour only**. Without computing texture embeddings, the answer arrives about 8 seconds faster.

The same colour computation became the basis of the **catalogue colour scale**: every product falls into one of ten colour groups, and customers pick a tone by clicking a strip. The scale works in nine catalogue sections.

![Colour scale in the catalogue](color_texture/images/site_scale.png)

### Other findings in the data

- **177 groups of products (366 cards) share an identical photo**, most often the same decor sold in different collections. The measurement merges such groups; otherwise the metric would penalise indistinguishable products.
- **The shade in the product card doesn't always match the photo:** a "light" product can be darker than a "dark" one. So colour for the search is computed from the photo.
- **Objects on top-down board photos.** In whole-frame mode objects are not cut out, because on such a board the network labels the board itself as an "object". I checked the scale by eye: real objects appear on about 2 % of these photos.

---

## Measurement tool

Every stage of the search is a switch on an internal page: texture features, colour statistic and formula, lighting correction, fusion method, texture weight. A side-by-side mode compares results visually, and the same switches were run automatically over all queries.

![Internal search page with switches](docs/search_ui.jpg)

## Stack

Python, PyTorch, Hugging Face Transformers, ONNX Runtime (int8, CPU), scikit-learn, NumPy, pandas, Pillow, FastAPI.

| model | used for | licence |
|---|---|---|
| UperNet + ConvNeXt-tiny (ADE20K) | floor mask | MIT |
| DINOv2-small | texture; pattern features | Apache 2.0 |
| SigLIP 2 base | pattern and material | Apache 2.0 |

Only models whose licences allow commercial use were chosen.

## Repository contents

```
pattern_material/   part 1: notebook, images, requirements.txt
color_texture/      part 2: notebook, images, requirements.txt
docs/               charts and screenshots for this README
```

The notebooks are saved with all outputs and can be read directly on GitHub. They run on precomputed embeddings and labels from a `data/` folder. The photos belong to the store and the manufacturers, and the data belongs to the store, so they are not part of the public repository. The service code is not published either.

## Next steps

1. Compare results before and after the new pattern model, and look at which photos customers actually upload.
2. Add a "Is this a good match?" question to the results. The answers become both a quality measure and new labels.
3. Repeat the colour measurement on real customer queries and for all catalogue sections.
4. Search not only by a product's main photo but by all photos in its gallery.
5. Recognise the wood grade from the photo: natur, select, rustic.
6. Check whether the photo shows a floor at all. Right now, for a picture with no floor, the service either honestly answers "no floor found" or, if the picture passed the mask rules, returns a colour match, and the pattern model can confidently name a pattern that isn't there. The query's SigLIP 2 vector already exists, so the check is the mean cosine similarity to the 10 nearest catalogue photos plus a threshold chosen with a ROC curve on photos with and without a floor. About 5 ms against 11 thousand vectors.

## My role

I proposed this feature for the online store's website and implemented it, from the idea and the evaluation method to the working search by photo on the website. I also did the labelling of the 10,613 photos for part 1 myself.

Related project: [AI-Floor](https://github.com/ShubaAlex/ai-floor-visualizer), a try-on of the chosen floor in a photo of the room.
