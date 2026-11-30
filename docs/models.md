# Models, classifiers and benchmarks

A task turns each file into a vector with its embedder, then a classifier compares that vector with the task's examples and descriptions.

## Embedders

A task has one embedder, set when it is created and changeable with `fewshot config TASK --embedder SPEC`. Changing it clears the task's temperature and reject thresholds, which were fitted to the old model's scores. `fewshot models` prints the presets:

| Preset | Spec | Reads text | Needs |
|---|---|---|---|
| PE Core B/16 (default) | `openclip:PE-Core-B-16@meta` | yes | |
| PE Core L/14, 336 px | `openclip:PE-Core-L-14-336@meta` | yes | |
| SigLIP 2 B/16, 256 px | `openclip:ViT-B-16-SigLIP2-256@webli` | yes, in many languages | `siglip` extra |
| CLIP ViT-B/32 | `openclip:ViT-B-32@laion2b_s34b_b79k` | yes | |
| DINOv2 ViT-S/14 | `timm:vit_small_patch14_dinov2.lvd142m` | no | |
| DINOv2 ViT-L/14 | `timm:vit_large_patch14_dinov2.lvd142m` | no | |
| CLAP | `clap:laion/larger_clap_general` | yes | `audio` extra |
| Whisper small | `whisper:openai/whisper-small` | no | `audio` extra |

The last two take audio files; [audio.md](audio.md) covers them. A spec has the form `backend:model@pretrained`, and any `openclip:`, `timm:`, `clap:` or `whisper:` spec works, as does one registered from Python ([python.md](python.md#your-own-model)).

`fewshot compare TASK --presets`, or "Compare models" on the Evaluate tab, cross-validates the task's examples with each preset and the task's other settings. Nothing changes until you switch with "Use this model" or `fewshot config`.

## Classifiers

| Classifier | How it scores a file |
|---|---|
| `gda` (default) | class means with a shared covariance |
| `prototype` | cosine similarity to each class's mean |
| `knn` | similarity-weighted vote of the `k` nearest examples |
| `logreg` | logistic regression on the examples |

Set one with `fewshot config TASK --classifier knn --param k=3`. `knn` takes `k` and `scale`, `logreg` takes `C`, and `prototype` takes `scale`.

`gda` shrinks its covariance towards a sphere by D/(D + dof), where D is the embedding size and dof is the number of examples minus the number of classes. With one example per class it is a nearest-mean classifier. As examples accumulate, it uses how each class spreads.

## Descriptions and class names

A class can have examples, a text description, or both. `fewshot class describe TASK "a photo of a {}, a type of pet"` fills each class's empty description from a template, and `--overwrite` replaces the ones already set. With an embedder that reads text, the description adds a text score to the class. A task with descriptions and no examples classifies zero-shot.

In `gda`, each class mean is pulled towards its description as if the description were λ more examples. λ is set per task by empirical Bayes and grows with how far the examples scatter around their class means, relative to how far those means sit from their descriptions. The description's share of the mean falls as examples accumulate. The pull is skipped when the descriptions don't pick out their own classes better than chance at p < 0.05.

`gda` also chooses the weight of examples against text per task by leave-one-out cross-entropy, and `--text-weight` scales the text's share on top of that. At 1 it keeps the tuned balance, and near 0 the task fits almost as if there were no text. The other classifiers add the text score, times `--text-weight`, to the examples' score.

A class with examples and no description is described by its name, as "a photo of a Beagle.", when the names classify the examples better than chance at p < 0.05. Names that mean nothing to the model, such as `K-104`, fail it when the task has 4 or more named classes, where the test is a permutation test over the classes. With 2 or 3 classes it is a binomial test over the examples, which such names can pass when a class's examples look alike. `fewshot config TASK --no-names` turns names off.

## Crop search

A task with highlighted examples ([labelling.md](labelling.md#highlighting-what-tells-a-class)) learns them from their highlighted parts, while the images it predicts arrive whole. Crop search also embeds each image to predict as a 3 by 3 grid of half-size crops (a clip as 3 half-length windows), and each class takes the crop that fits it best. It costs one embedding per crop, about 9 times the work per image (4 times per clip); evaluation embeds each example's crops once, and they are cached.

`fewshot config TASK --crop-search` (or Settings on the web) takes:

| Value | Scoring |
|---|---|
| `auto` (default) | `combined` when an example is highlighted, else `off` |
| `combined` | the whole image's score plus each class's best crop's |
| `best` | each class's best crop alone; does better than `combined` when objects are small in busy scenes, and worse when the object fills the image |
| `off` | the whole image only |

Changing it clears a fitted temperature, as other scoring settings do. Without highlighted examples, crop search changes little.

## Rejecting unknown files

`--reject-below` answers "unknown" when a file's similarity to its predicted class is below the threshold. Set it on similarity, not confidence: confidence is relative to the task's classes and can be 1.00 for a file of a class the task doesn't have. With one class and a threshold, a task works as an in-or-out detector. Zero-shot predictions have their own threshold, `--reject-below-zero-shot`.

`fewshot eval` suggests a threshold that nearly all correct held-out predictions clear. It also suggests one per class for each class with at least 5 correct held-out predictions, and `--apply-class-thresholds` sets those.

## Calibration

A `gda` fit scales its scores to match confidence to accuracy on the examples, and `prototype` and `knn` multiply theirs by their `scale` parameter. Evaluation can also suggest a temperature fitted on held-out predictions, which corrects confidence on files the classifier hasn't seen. It is suggested when the task has 50 or more scored examples and the temperature lowers the calibration error. Apply it from the Evaluate tab or with `fewshot config TASK --temperature T`. Predictions stay the same and only confidence changes.

## How accuracy is measured

`fewshot eval` measures a task on its own examples. Each example is predicted by a classifier fitted without it: leave-one-out up to 100 examples, or up to 300 for `prototype` and `knn`; otherwise 10 folds up to 300 examples and 5 folds beyond.

To compare embedders and classifiers on a labelled dataset, `fewshot bench` runs episodes over a folder of `<class>/<image>` folders and reports the mean accuracy with a confidence interval. The project's protocol runs on six image datasets: Oxford Pets, DTD textures, Oxford Flowers, FGVC Aircraft, EuroSAT and Food-101. Each dataset is classified with all its classes at once, k examples per class, up to 50 test images per class, the `gda` classifier and a description per class that names the kind of thing, such as "a photo of a {}, a type of pet.". Results are averaged over 3 random draws. To run the same protocol on your own folder:

```bash
fewshot bench ./photos --way 0 --query 50 --episodes 3 --shots 1 --shots 16 --embedder openclip:PE-Core-B-16@meta --text-template "a photo of a {}, a type of pet"
```

`--way 0` uses every class with more images than `--shots` and names those it leaves out. Without it, episodes are 5-way. `--query` caps the test images per class. Use `--names` instead of `--text-template` to measure with class names as text, and repeat `--embedder` or `--classifier` to compare several in one run. The same `--seed` gives the same episodes, and embeddings stay in the workspace's cache until `fewshot cache prune` removes them.
