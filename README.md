# MARA: Modality-Aware Assembly Alignment

We release per-modality annotations for all 8,808 items of AVHBench and CMM, with 24,438 supported statements, grounded answers, and 16,886 single-fault pairs. Annotations are read from `../open_source_annotations`.

## Annotations

We annotate every item of AVHBench and CMM, preserving their media, questions, labels, task definitions, and official metrics. Annotation covers all 6,408 AVHBench items, 5,302 judgment questions and 1,106 captioning items, and all 2,400 CMM items. The annotations contain 24,438 supported statements and 25,499 negatives, from which 16,886 single-fault pairs are sampled.

Every object named by the question receives a short sentence of evidence and exactly one state, `observed`, `not_observed`, `possible`, or `unavailable`. Content that the question does not mention but that is plainly visible or audible is added as `observed`, with its time where that matters. When a modality is not supplied, its elements are marked `unavailable`. For matching questions the annotation records whether the two modalities match, do not match, or remain undetermined, and for items whose captions record when events occur, it records their order across the modalities. It then writes a list of atomic supported statements and a grounded answer that uses only what the states and relations determine.

A grounded answer keeps each piece of content in its modality, relates content only where the clip determines the relation, and hedges what the clip leaves undetermined. Each negative is written for one assembly error. Together, `SRC+`, `SRC−`, `REL`, `CER`, and `TGT` form the assembly errors. An `SRC+` negative attributes an element to a modality that does not contain it while the other does. An `SRC−` negative turns an element that one modality contains into an absence from the scene. A relation that the clip contradicts is a relation error (`REL`). An attribution or relation that is undetermined but stated as fact is a certainty error (`CER`). An answer to a question about one modality that addresses only the other modality contains a target error (`TGT`). We sample at most two negatives per item and pair each with the grounded answer.

| Benchmark | Items | Statements | Negatives | SRC+ | SRC− | REL | CER | TGT | Pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AVHBench | 6,408 | 19,191 | 19,291 | 3,786 | 3,640 | 1,575 | 481 | 2,761 | 12,243 |
| CMM | 2,400 | 5,247 | 6,208 | 452 | 771 | 245 | 79 | 3,096 | 4,643 |
| Total | 8,808 | 24,438 | 25,499 | 4,238 | 4,411 | 1,820 | 560 | 5,857 | 16,886 |

## Objective

MARA builds one entry for the content trace, one for the grounded answer, one for the benchmark-format answer when that answer is kept, and one entry for each sampled pair. Training walks this list. Each entry applies either the token loss of one target or the DPO loss of one pair, and the gradients accumulate across entries.

The content trace lists the elements of each modality separately, each with its state, followed by the relations that the clip determines or leaves undetermined, the joint description, the supported statements, and the final answer. The grounded answer is the answer to the original question. The benchmark-format answer is the reviewed short answer for judgment questions and the reference description for captioning items. Each single-fault pair contrasts the grounded answer with a negative that fails only the check of one type. The preference term uses DPO with the base model as the reference policy.

These terms update the same LoRA parameters in the attention and MLP projections of the language model,

```
L = w_tr L_tr + w_ga L_ga + w_bf L_bf + w_pref L_pref
```

with `(w_tr, w_ga, w_bf, w_pref) = (1, 1, 0.5, 1)` and `β = 0.1`, while the visual and audio encoders stay frozen.

## Training

We train on one benchmark and evaluate on the other. In AVHBench→CMM, training uses all 6,408 annotated AVHBench items and evaluation uses the 2,400 CMM questions. In CMM→AVHBench, training uses the 2,400 annotated CMM items and evaluation uses the 5,302 AVHBench judgment questions. The two benchmarks share no media. LoRA has rank 16 and `α = 32` on the attention and MLP projections of the language model. Training runs for one epoch with AdamW at a learning rate of `1e-4`, an effective batch size of 32 on the default two processes, and at most two pairs per item. Evaluation decodes greedily, with 16 frames for MiniCPM-o-4.5 and VideoLLaMA2.1-7B-AV and 2 frames per second for Qwen2.5-Omni-7B.

```bash
cd open_source_code
pip install -r requirements.txt
pip install -e .
```

Set the model path and the AVHBench and CMM media roots in `configs/default.yaml`.

```bash
bash scripts/train_avh.sh
bash scripts/infer_official.sh train_avh_mara_seed17 cmm_official mara_avh_to_cmm cmm

bash scripts/train_cmm.sh
bash scripts/infer_official.sh train_cmm_mara_seed17 avhbench_official mara_cmm_to_avh avhbench
```

Benchmark-Format only trains on the reviewed short answers alone. We ablate MARA by removing the content trace (w/o Trace), the grounded answer (w/o GA), or the preference term (w/o Pref.).

```bash
bash scripts/train_avh.sh configs/ablations/benchmark_format_only.yaml
bash scripts/train_avh.sh configs/ablations/no_trace.yaml
bash scripts/train_avh.sh configs/ablations/no_grounded.yaml
bash scripts/train_avh.sh configs/ablations/no_pref.yaml
bash scripts/build_all_ablations.sh avhbench
```

Explained answers are generated with:

```bash
python -m mara.inference.run_inference \
  --eval-set cmm_annotations --run-name mara_avh_to_cmm_explanatory \
  --adapter <adapter> --set infer.prompt_style=explanatory
```

## Comparisons

The comparison runs use the same seed, LoRA, AdamW learning rate, epoch count, and gradient accumulation as MARA, and they train on the sampled pairs from the same annotations. They do not train the content trace, the grounded answer, or the benchmark-format answer, so they do not take the same number of updates. OmniDPO applies DPO to each single-fault pair. When the clip has video, it also prefers the grounded answer on the original input over that answer on a black frame; when the clip has audio, it prefers the original input over silence. MoD-DPO keeps one DPO term on each pair and adds its invariance, sensitivity, and language-prior terms.

```bash
bash scripts/train_comparison.sh omnidpo avhbench
bash scripts/train_comparison.sh moddpo cmm
```
