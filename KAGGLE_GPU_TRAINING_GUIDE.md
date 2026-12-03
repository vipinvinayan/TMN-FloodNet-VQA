# Train TMN-FloodNet on a free GPU (Kaggle) – complete guide

Goal: retrain at **224×224, 6 module layers, 30 epochs** (the settings in `TMN_FloodNet/Scripts/TMN_FloodNet_VF_Trainer.sh`) to improve the weak counting scores of the 64×64 / 1-layer baseline (~22% on counting), then evaluate, and bring the checkpoint back to your laptop.

> Honest caveats: I could not run training here (no GPU, no images), so the *first run on Kaggle is a smoke test* (Step 5). The time per epoch is unknown until you measure it. Counting accuracy is not guaranteed to improve – it is the expected benefit of a higher resolution and a deeper model, to be confirmed by the evaluation.
> The old checkpoint (`...FloodNet_VF_Test/TMN_FloodNet_L1_Ep20_ImSize64.bin`) is **not** needed for training and is never overwritten (new runs use a different `--save_name`).

---
## 0. What you need before starting
| Item | Where it is | Needed on Kaggle? |
|---|---|---|
| Code (with the latest fixes: trainer import fix, `--num_workers`, image-wise validation) | GitHub `main` (must be pushed first – see Step 1) | Yes |
| `Data/Questions/*.json`, `Data/Vocabs/*.json` | inside the repo | Yes (comes with the repo) |
| **Images**: every file in `Data/Images/Train_Image/` (JPG) | your / your friend's laptop (extracted from the `Train_Image-*.zip` parts) | **Yes – upload as a Kaggle Dataset** |
| `Test_Image/` and `Valid_Image/` folders | laptop | **No.** The code reads test images from `Train_Image/` too (the test image IDs are all in `Train_Image/`). Check with `Check_Splits.py --check_images` (Step 4) |
| Old 64×64 checkpoint | friend's laptop | No (only if you want to re-evaluate it there) |
| Kaggle account, **phone-verified** | kaggle.com | Yes – phone verification is required to enable GPU and Internet |

## 1. Make sure the code on GitHub is the latest
The Kaggle notebook clones GitHub, so the trainer fixes must be on `main` first (the old trainer fails to start on new `transformers` because it imports `WEIGHTS_NAME`, and it can't be launched from its folder). Whoever owns the repo runs:
```powershell
git status
git push origin main
```
If the repo is **private**, Kaggle can't clone it without a token. Instead: zip the repo folder (without `Data/Images`, `.git` not needed) and upload it as a second Kaggle Dataset named e.g. `tmn-floodnet-code`, then in Step 4 use the "private repo variant".

## 2. Prepare the images for upload (on your laptop)
1. Extract all `Train_Image-*-00X.zip` parts into **one** folder `Train_Image` (about 1,448 images are referenced by the question files; extra images are harmless).
2. Folder to upload must look like:
```
Train_Image/
    10165.JPG
    10166.JPG
    ...
```
3. Note the image size: Kaggle dataset limit is large (100 GB) but uploads are slow on weak internet – you can zip the folder (Kaggle unzips uploaded zips automatically) or upload just the folder.

## 3. Create the Kaggle Dataset
1. kaggle.com → **Datasets → New Dataset**.
2. Drag in the `Train_Image` folder (or its zip). Title: `floodnet-train-images`. Visibility: **Private**.
3. Click **Create** and wait until processing finishes.
4. Remember the resulting path, shown in a notebook as `/kaggle/input/floodnet-train-images/...`. (If you uploaded the folder, images are at `/kaggle/input/floodnet-train-images/Train_Image/`; if you uploaded loose files, they're directly under `/kaggle/input/floodnet-train-images/`. Step 4 shows how to detect it.)

## 4. Create the notebook and set it up
1. **Code → New Notebook**.
2. Right panel **Settings**:
   - **Accelerator:** `GPU T4 x2` (or `GPU P100`). Prefer a single GPU for the first run (see note in Step 6).
   - **Internet:** **On** (needed to `git clone`, and because the model downloads the ImageNet ResNet101 weights from `download.pytorch.org` at start-up).
   - **Persistence:** "Files only" is fine.
3. **Add Input → Your Datasets →** add `floodnet-train-images`.
4. Paste these cells in order.

**Cell 1 – get the code and check the GPU**
```python
!nvidia-smi
!git clone https://github.com/vipinvinayan/TMN-FloodNet-VQA.git /kaggle/working/TMN-FloodNet-VQA
%cd /kaggle/working/TMN-FloodNet-VQA
!git log --oneline -3
```
*Private repo variant:* skip the clone, add the code dataset as input and run `!cp -r /kaggle/input/tmn-floodnet-code /kaggle/working/TMN-FloodNet-VQA` then `%cd` into it.

**Cell 2 – link the images (no copy needed)**
```python
import os, glob
src_candidates = glob.glob('/kaggle/input/floodnet-train-images/**/Train_Image', recursive=True)
src = src_candidates[0] if src_candidates else '/kaggle/input/floodnet-train-images'
print('Images folder:', src, '| files:', len(os.listdir(src)))
os.makedirs('Data/Images', exist_ok=True)
if not os.path.exists('Data/Images/Train_Image'):
    os.symlink(src, 'Data/Images/Train_Image')
```

**Cell 3 – check the dependencies (Kaggle already has torch, torchvision, transformers, scikit-learn)**
```python
!python -c "import torch, torchvision, transformers, sklearn; print(torch.__version__, torchvision.__version__, transformers.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```
Expect `True` and 1 or 2 devices. If `False`, the accelerator isn't enabled – fix in Settings. Don't `pip install` anything unless an import fails; do **not** install the repo's pinned `transformers==4.10.3`.

**Cell 4 – verify data before spending GPU hours**
```python
!python TMN_FloodNet/Utils/Check_Splits.py --check_images
```
You must see `Images missing ...: 0` and `RESULT: OK`. If images are missing, the dataset path/extraction is wrong – fix now. (Expected note: no `Road_Condition_Recognition` type in the data; that's a labelling matter, not an error.)

## 5. Smoke test (1 epoch) – measures time and proves everything runs
```python
!CUDA_VISIBLE_DEVICES=0 python TMN_FloodNet/Trainers/TMN_FloodNet_VF_Trainer.py \
  --save_name smoke --im_height 224 --im_width 224 --num_epochs 1 --batch_size 32 \
  --num_module_layers 1 --arch s --vf vt --num_workers 2 --learning_rate 1e-5 2>&1 | tee smoke.log
```
Look for: `Training Data Examples`/`Validation Data Examples` printed (expected ~2743 / ~877 questions), `Training Epoch:... Accuracy ... Loss`, a `Validation Epoch:0 ...` line, then final test accuracy. **Write down the wall-clock time of the epoch.** Multiply by 30 to estimate the full run; Kaggle GPU notebooks stop after about 12 hours and you have a weekly GPU quota (about 30 h – shown in your profile), so if 30 epochs don't fit, reduce epochs or batch size, or use 2 runs with resume (Step 7).
If you get `CUDA out of memory`: lower `--batch_size` (16, 8). If the process is killed/RAM errors: lower `--num_workers` to 2.

## 6. Full training (run it as a *committed* notebook so it survives closing the browser)
Cell (replace nothing else; 224 / 6 layers / 30 epochs are the repo's own documented settings):
```python
!CUDA_VISIBLE_DEVICES=0 python TMN_FloodNet/Trainers/TMN_FloodNet_VF_Trainer.py \
  --save_name FloodNet_L6_224 --im_height 224 --im_width 224 --num_epochs 30 --batch_size 32 \
  --num_module_layers 6 --arch s --vf vt --num_workers 2 --learning_rate 1e-5 \
  --val_fraction 0.25 --seed 42 2>&1 | tee train_L6_224.log
```
Notes:
- `--augment` (random flips) is **off** by default so results are comparable with the earlier checkpoint. Add it to try augmentation as a separate experiment (use a different `--save_name`).
- Single GPU (`CUDA_VISIBLE_DEVICES=0`) is deliberate: with 2 GPUs the trainer wraps the model in `DataParallel` (untested here). Try 2 GPUs only after the single-GPU run works.
- Then, in the same notebook, add the evaluation cell (Step 8) **after** the training cell so it runs automatically.
- Run it: top right **Save Version → Save & Run All (Commit)**. It runs in the background on Kaggle's servers; you can close the browser. Watch progress under **Versions → (running version) → Logs**.
- The trainer saves, in `TMN_FloodNet/Results/FloodNet_VT/Model/FloodNet_L6_224/`:
  - `TMN_FloodNet_L6_Ep30_ImSize224_best.bin` – best **validation** accuracy so far (written during training; your insurance if the session dies).
  - `TMN_FloodNet_L6_Ep30_ImSize224.bin` – final epoch (written only at the end).
  At the end the trainer also prints test accuracy of the **final** model.

## 7. If the session dies / time runs out
- The `_best.bin` file exists if at least one epoch finished and **only if the notebook was committed** (outputs of an unfinished interactive session can be lost). Download it from the version's Output tab.
- To continue, upload that `.bin` as a Kaggle Dataset and start a new run with `--from_pretrained /kaggle/input/<dataset>/<file>.bin --start_epoch <N>` (N = epochs already done) and a new `--save_name`. Caveat: the optimizer and learning-rate schedule restart (only weights are saved), so results aren't identical to one uninterrupted run – note this in your report.

## 8. Evaluate on the Kaggle GPU (same notebook, after training)
Use the **same** `--im_height/--im_width/--num_module_layers` as training, or the strict load will fail on purpose.
```python
CKPT = 'TMN_FloodNet/Results/FloodNet_VT/Model/FloodNet_L6_224/TMN_FloodNet_L6_Ep30_ImSize224_best.bin'
!python TMN_FloodNet_VF_Evaluator.py --from_pretrained {CKPT} --im_height 224 --im_width 224 \
  --seed 1 --batch_size 32 --num_module_layers 6 --arch s --vf vt 2>&1 | tee eval_best.log

CKPT = 'TMN_FloodNet/Results/FloodNet_VT/Model/FloodNet_L6_224/TMN_FloodNet_L6_Ep30_ImSize224.bin'
!python TMN_FloodNet_VF_Evaluator.py --from_pretrained {CKPT} --im_height 224 --im_width 224 \
  --seed 1 --batch_size 32 --num_module_layers 6 --arch s --vf vt 2>&1 | tee eval_final.log
```
Rule for honest reporting: **choose** best-vs-final using validation accuracy (printed per epoch in `train_L6_224.log`), not the test score. Report the chosen one's test metrics; mention the other.

## 9. What to do when training has finished (checklist)
1. Open the finished version → **Output** tab → confirm these exist, then download them:
   - `TMN_FloodNet/Results/FloodNet_VT/Model/FloodNet_L6_224/*.bin`
   - `train_L6_224.log`, `eval_best.log`, `eval_final.log` (and `smoke.log`)
   - `TMN_FloodNet/Results/FloodNet_VF_Test/Confusion_Matrix/y_true.npy` and `y_pred.npy` (note: both evaluator runs write to the same folder, the **last** run overwrites; copy/rename after each run if you want both).
   Tip: the checkpoint files can be large (hundreds of MB with ResNet101); if the browser download is slow use `kaggle kernels output` or add the notebook output to a Dataset.
2. Put the checkpoint on your laptop at exactly:
   `TMN_FloodNet\Results\FloodNet_VT\Model\FloodNet_L6_224\TMN_FloodNet_L6_Ep30_ImSize224_best.bin` (folder name = `--save_name`). Do **not** delete/overwrite the old 64×64 checkpoint.
3. `.gitignore` excludes `*.bin` and `TMN_FloodNet/Results/` – so checkpoints will **not** be committed. Share them via Drive/Kaggle, not git.
4. Verify locally on CPU (same settings as training):
```powershell
python .\TMN_FloodNet_VF_Evaluator.py --from_pretrained .\TMN_FloodNet\Results\FloodNet_VT\Model\FloodNet_L6_224\TMN_FloodNet_L6_Ep30_ImSize224_best.bin --im_height 224 --im_width 224 --seed 1 --batch_size 8 --num_module_layers 6 --arch s --vf vt
```
   The metrics should match Kaggle's `eval_best.log` closely (small float differences between CPU/GPU are normal). Strict loading errors here mean the settings differ from training.
5. Try the single-image tool with the new model:
```powershell
python .\predict.py --image .\Data\Images\Train_Image\8224.JPG --question "How many buildings are flooded?" --im_height 224 --im_width 224 --num_module_layers 6 --from_pretrained .\TMN_FloodNet\Results\FloodNet_VT\Model\FloodNet_L6_224\TMN_FloodNet_L6_Ep30_ImSize224_best.bin
```
6. Fill in a results table comparing runs (same test split, same evaluator):
| Run | Image | Layers | Epochs | Total | Simple count | Complex count | Yes/No | Condition |
|---|---|---|---|---|---|---|---|---|
| Baseline | 64 | 1 | 20 | 0.7576 | 0.2328 | 0.2214 | 0.9040 | 0.9829 |
| New (best-val) | 224 | 6 | 30 | | | | | |
7. Add the numbers, logs and the Kaggle notebook link to `EVALUATION_PIPELINE_FIX_REPORT.md` (or tell me and I'll update it), and commit only text/code changes.
8. Before the weekly quota runs out, download everything; Kaggle outputs of old versions can be deleted later.

## 10. Troubleshooting
| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: TMN_FloodNet` | you ran an old trainer; `git pull`/re-clone after the push (Step 1) |
| `ImportError: cannot import name 'WEIGHTS_NAME'` | same: old trainer |
| `URLError`/download error at model start | Internet toggle is Off (ResNet101 weights download) |
| `FileNotFoundError ... .JPG` | wrong image folder/symlink; rerun Cell 2 & 4 |
| `CUDA out of memory` | smaller `--batch_size` |
| `size mismatch` / `Missing key(s)` on load | evaluation settings (`--im_height`, `--num_module_layers`) differ from training |
| Very slow epochs | python per-sample loop inside the model (`module_s.py`) is the bottleneck, not the GPU; this is the original design – reduce epochs or use `--batch_size 64` if memory allows |
| `nan` for Road Condition | expected: that question type is absent from the data |

## 11. Other free GPU providers (same steps)
- **Google Colab (free T4):** mount Drive, `git clone`, put images on Drive (or unzip to `/content`), same commands; sessions disconnect more often, so keep copying `_best.bin` to Drive. Replace `/kaggle/working` with `/content`.
- Lightning AI / SageMaker Studio Lab: also offer limited free GPU hours; same commands.
