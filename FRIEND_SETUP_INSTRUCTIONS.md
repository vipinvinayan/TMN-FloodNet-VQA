# Friend setup instructions (Windows PowerShell)

1. Get the fixed code (from your repo folder):
```powershell
git pull origin main
```
2. Use your existing working environment (the one that already ran the model init; transformers 5.x is fine). Activate it, e.g.:
```powershell
.\old\Scripts\Activate.ps1   # or whichever venv you used
```
3. Make sure these exist (paths are relative to the repo folder):
   - Checkpoint: `TMN_FloodNet\Results\FloodNet_VT\Model\FloodNet_VF_Test\TMN_FloodNet_L1_Ep20_ImSize64.bin`
   - Images extracted (not just the zips): `Data\Images\Train_Image\*.JPG` (the Test split reads from `Train_Image` too)
   - `Data\Questions\Test_Questions_Programs.json` and `Data\Vocabs\*.json` (already in git)
4. Run (from any folder; paths resolve relative to the repo):
```powershell
python .\TMN_FloodNet_VF_Evaluator.py --from_pretrained .\TMN_FloodNet\Results\FloodNet_VT\Model\FloodNet_VF_Test\TMN_FloodNet_L1_Ep20_ImSize64.bin --im_height 64 --im_width 64 --seed 1 --batch_size 32 --num_module_layers 1 --arch s --vf vt
```
   If you run out of GPU memory, lower `--batch_size` (e.g. 8). It also runs on CPU.
5. Outputs: metrics + confusion matrices printed; `TMN_FloodNet\Results\FloodNet_VF_Test\Confusion_Matrix\y_true.npy` and `y_pred.npy`.

If the checkpoint path is wrong, the script now stops immediately, prints the resolved path and lists the checkpoints it found.
Please send back the full console output (especially any `Missing key(s)` / `size mismatch` error from the strict checkpoint load).
