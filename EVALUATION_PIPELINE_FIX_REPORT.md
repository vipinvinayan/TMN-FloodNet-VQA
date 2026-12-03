# Evaluation pipeline fix report

**Scope:** fixes were made by static inspection on this clone (no checkpoint or images here). Runtime verification was then done by the friend on his machine (CPU, Python/conda env, transformers 5.19.0) with the corrected command; results are in section 5.

## 1. Root cause
The command pointed at `FloodNet_VF_Train_20/TMN_FloodNet_L1_Ep20.bin`. The trainer (`Trainers/TMN_FloodNet_VF_Trainer.py`, save code ~L463/L724) writes `Model/<--save_name>/TMN_FloodNet_L<layers>_Ep<epochs>_ImSize<size>.bin`. With the README training command (`--save_name FloodNet_VF_Test`), and per `tree.txt`, the real file is `Model/FloodNet_VF_Test/TMN_FloodNet_L1_Ep20_ImSize64.bin`. Both directory and filename were wrong. This was also wrong in README.

## 2. Issues found and changes (severity)
| # | Sev | File | Issue → change |
|---|-----|------|----------------|
| 1 | High | `README.md` | Wrong checkpoint path; trainer command pointed to non-existent root script; .sh names without folder → corrected, added checkpoint-naming/output notes |
| 2 | High | `TMN_FloodNet_VF_Evaluator.py` ~L117 | Bare `torch.load` after expensive model init, no validation → `resolve_checkpoint()` runs first (resolved path + candidate list, never substitutes); `load_checkpoint_strict()` uses `weights_only=True`, `map_location="cpu"`, strips `module.` prefix only if all keys have it, `strict=True` |
| 3 | High | same, np.save | `y_pred.npy` saved `y_true` → saves `y_pred_np` (the existing `y_pred.npy` in the friend's Results is therefore a copy of y_true) |
| 4 | High | same | Road_Condition_Recognition has 0 samples in `Test_Questions_Programs.json` (467 cond / 177 yes-no / 131 complex / 116 simple) → `ZeroDivisionError` and empty-metric/confusion errors at the end of the run → `safe_div`/`safe_metric` return NaN, confusion matrix prints a note |
| 5 | High | same | `model.eval()` never called, so dropout was active during evaluation (trainer's own test loop calls eval) → added. **This changes reported numbers vs. any earlier run; it is correct inference behaviour.** |
| 6 | Med | `TMN/models/module_s.py` | Friend's local edit `if hidden_states.dim()==2: unsqueeze(0)` was a diagnostic shim: newer transformers returns a bare tensor from `BertLayer`, so `[0]` strips the batch dim. Correct here only because each module call has batch size 1. Kept the behaviour but made it explicit (tuple vs tensor). Does not change parameter names → checkpoint-compatible |
| 7 | Med | `TMN_FloodNet/Config.py` | Paths from `os.getcwd()` → derived from file location (works from any directory); removed dead `sys.path.append("../../FloodNet/Code")` |
| 8 | Low | evaluator | Same `sys.path` hack replaced by repo-root insertion |
| 9 | Low | `visual_tokenizer.py`, `extractor.py` | `resnet101(pretrained=True)` → `weights=ResNet101_Weights.IMAGENET1K_V1` (identical weights; fallback for old torchvision) |

Kept unchanged on purpose: `module_vf.py` local edit (BertLayer import path, needed for transformers ≥4.x); `weight_norm` (deprecated but still works; the new parametrization would rename `weight_g/weight_v` and break checkpoint loading); model hyper-parameters, splits, metrics.

## 3. Observations (not changed)
- Three evaluators exist. The documented entry point is the root `TMN_FloodNet_VF_Evaluator.py` (the one fixed). `TMN_FloodNet/TMN_FloodNet_VF_Evaluator.py` and `Evaluators/...` are older copies using removed imports (`AdamW`/`WEIGHTS_NAME` from transformers) and hardcoded `/DATA/...` paths; `.sh` scripts and `Train_Test_Split.py`/`Synthetic_Dataset` also contain hardcoded Linux paths (training/other use only).
- `Trainers/TMN_FloodNet_VF_Trainer.py` L1–~393 is a dead triple-quoted block; the live trainer is the second half.
- `DataLoader.py`: `partition == 'train'` never matches `'Train'`, so train augmentation is never applied (original behaviour); the Test partition reads images from `Train_Image/`.
- `requirements.txt` pins `transformers==4.10.3`, which the code no longer targets (friend runs 5.19.0).
- The `Test` answers are all in `Answers_Vocab.json` (41 entries = `num_labels=41`) — verified.

## 4. Checkpoint / dependency / dataset status
- Checkpoint: **absent from clone**; per `tree.txt` exists on the friend's machine at the path above. Key/shape match, 64×64 / 1-layer training and file format: **BLOCKED** (trainer saves a raw `state_dict`; the loader handles raw, nested `state_dict` and `module.`-prefixed forms).
- Dependencies: `tree.txt` shows the friend's venv is Python 3.10; original project was Python 3.8. Global Python here is 3.14 with a broken transformers/huggingface-hub pairing, so no tests were run here.
- Dataset: JSONs and vocabs present and consistent; images **absent** here. Friend's tree shows `Data/Images/*_Image` folders listing only zips at top level — they must be extracted so `Data/Images/Train_Image/<ID>.JPG` exists.

## 5. Tests
| Test | Status | Notes |
|---|---|---|
| Python syntax (`py_compile`) of changed files | PASS | run here |
| Vocabulary/answer consistency of test split | PASS | run here |
| CLI argument parsing | PASS | friend's run |
| Checkpoint path resolution + strict weights-only load | PASS | no key/shape mismatch: checkpoint is a raw state_dict matching 1 module layer, 64x64, arch `s`, `vt` |
| Model initialization | PASS | friend's run |
| Dataset initialization / image loading | PASS | friend's run |
| Single-batch / full test-set inference (891 questions, batch 32) | PASS | friend's run, CPU |
| Metrics, confusion matrices, `y_true.npy`/`y_pred.npy` saving | PASS | "Labels Saved" printed; Road_Condition prints NaN + note instead of crashing |
| Missing-checkpoint error message | BLOCKED | not exercised (checkpoint existed) |
| CUDA/GPU run | BLOCKED | run was on CPU |

### Friend's evaluation result (eval mode, dropout off)
| Split | Accuracy | F1 | Precision |
|---|---|---|---|
| Total | 0.7576 | 0.7511 | 0.7471 |
| Simple Counting | 0.2328 | 0.2108 | 0.1949 |
| Complex Counting | 0.2214 | 0.2013 | 0.1937 |
| Yes/No | 0.9040 | 0.9040 | 0.9040 |
| Condition Recognition | 0.9829 | 0.9810 | 0.9793 |
| Road Condition | NaN (0 test samples) | NaN | NaN |

Cross-entropy loss 0.0223. Remaining warnings are harmless: `weight_norm` deprecation (intentionally unchanged to keep checkpoint key names) and a transformers `AttentionInterface` notice. Earlier results from this checkpoint (dropout active) and any earlier `y_pred.npy` are not comparable/valid.

## 6. Commands
Final evaluation command and friend steps: see `FRIEND_SETUP_INSTRUCTIONS.md`.
```powershell
python .\TMN_FloodNet_VF_Evaluator.py --from_pretrained .\TMN_FloodNet\Results\FloodNet_VT\Model\FloodNet_VF_Test\TMN_FloodNet_L1_Ep20_ImSize64.bin --im_height 64 --im_width 64 --seed 1 --batch_size 32 --num_module_layers 1 --arch s --vf vt
```

## 7. Remaining unknowns
None blocking. Optional: verify on a CUDA machine.

## 8. Step 2 – data/training gaps (code changes, training NOT run)
| File | Change |
|---|---|
| `TMN_FloodNet/DataLoader.py` | `FloodNetVQA` got `val_fraction`, `split_seed`, `augment`. New `'Val'` partition = deterministic **image-wise** hold-out of the Train questions (no image leakage). Augmentation typo (`'train'` vs `'Train'`) fixed; it is opt-in (`augment=False` default) so behaviour matches existing checkpoints. Defaults (`val_fraction=0`) keep `'Train'` = all 3620 questions. Unknown partitions now raise. Removed unused `import transformers` (it broke imports on mismatched installs); question file handle is closed. |
| `TMN_FloodNet/Trainers/TMN_FloodNet_VF_Trainer.py` (live half) | Replaced the question-level `random_split` (same image in train and val) with the image-wise split (`--val_fraction`, default 0.25); added `--augment`; re-enabled per-epoch validation (eval mode) and saves the best-validation model as `*_best.bin` in addition to the usual final-epoch `.bin` (evaluator naming unchanged); fixed `train_dataset.num_dataset` AttributeError (reachable when `--gas > 1`). |
| `TMN_FloodNet/Utils/Check_Splits.py` (new) | Reports per-type counts, answer-vocab coverage, train/test image overlap, the image-wise val split, and (`--check_images`) missing images. |

Findings: Train/Test share **0** images; all answers are in the vocab. **Road_Condition_Recognition appears in neither Train nor Test**: road-condition questions (`Filter(Road) & Condition`) are labelled `Condition_Recognition`, so the evaluator's Road-Condition row is always empty (NaN). This is a labelling matter in the data, not changed. The dead triple-quoted first half of the trainer was left untouched.

Tests: syntax PASS; split logic PASS (2743 train + 877 val = 3620, disjoint images, deterministic, default unchanged); `Check_Splits.py` data checks PASS, image presence BLOCKED here (no images); training run BLOCKED (not authorised / no GPU/images).
