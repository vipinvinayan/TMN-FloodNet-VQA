"""Sanity-check the FloodNet question splits (and optionally image presence).

  python TMN_FloodNet/Utils/Check_Splits.py [--val_fraction 0.25] [--seed 42] [--check_images]
Reports per-question-type counts, train/test image overlap, answer-vocab coverage and the
image-wise validation split used by the trainer.
"""
import os, sys, json, argparse, collections

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_fraction", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check_images", action="store_true", help="verify Data/Images/Train_Image/<ID> exists")
    a = ap.parse_args()
    q = os.path.join(ROOT, "Data", "Questions")
    tr = json.load(open(os.path.join(q, "Train_Questions_Programs.json")))
    te = json.load(open(os.path.join(q, "Test_Questions_Programs.json")))
    ans = json.load(open(os.path.join(ROOT, "Data", "Vocabs", "Answers_Vocab.json")))

    sys.path.insert(0, ROOT)
    from TMN_FloodNet.DataLoader import FloodNetVQA
    ok = True
    for name, d in (("Train", tr), ("Test", te)):
        print(f"{name}: {len(d)} questions, {len({v['Image_ID'] for v in d.values()})} images")
        print("  types:", dict(collections.Counter(v['Question_Type'] for v in d.values())))
        missing = {str(v['Ground_Truth']) for v in d.values()} - set(ans)
        print("  answers missing from vocab:", sorted(missing) or "none"); ok &= not missing
    overlap = {v['Image_ID'] for v in tr.values()} & {v['Image_ID'] for v in te.values()}
    print("Train/Test image overlap:", len(overlap)); ok &= not overlap
    missing_types = {v['Question_Type'] for v in tr.values()} - {v['Question_Type'] for v in te.values()}
    if missing_types:
        print("WARNING: question types in Train but absent from Test:", sorted(missing_types))

    keys = list(tr)
    vk = set(FloodNetVQA._split_keys(tr, keys, 'Val', a.val_fraction, a.seed))
    tk = set(FloodNetVQA._split_keys(tr, keys, 'Train', a.val_fraction, a.seed))
    vi = {tr[k]['Image_ID'] for k in vk}; ti = {tr[k]['Image_ID'] for k in tk}
    print(f"Image-wise split (val_fraction={a.val_fraction}, seed={a.seed}): train={len(tk)} val={len(vk)} questions, "
          f"image overlap={len(vi & ti)}, covers all={len(vk | tk) == len(keys)}")
    ok &= not (vi & ti) and len(vk | tk) == len(keys) and not (vk & tk)
    if a.check_images:
        d = os.path.join(ROOT, "Data", "Images", "Train_Image")
        miss = [i for i in sorted({v['Image_ID'] for v in list(tr.values()) + list(te.values())})
                if not os.path.isfile(os.path.join(d, i))]
        print(f"Images missing from {d}: {len(miss)}", miss[:5]); ok &= not miss
    print("RESULT:", "OK" if ok else "PROBLEMS FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
