r"""Answer a free-text question about a single image with a trained TMN-FloodNet checkpoint.

Example:
  python .predict.py --image .some.JPG --question "How many buildings are flooded?" ^
      --from_pretrained .\TMN_FloodNet\Results\FloodNet_VT\Model\FloodNet_VF_Test\TMN_FloodNet_L1_Ep20_ImSize64.bin
Use --question multiple times to ask several questions. Settings must match the checkpoint
(--im_height/--im_width/--num_module_layers); defaults match the documented 64x64, 1-layer model.
"""
import os
import sys
import json
import argparse

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from TMN_FloodNet.Question_Parser import parse_question, SUPPORTED


def encode_program(program_string, func_vocab, args_vocab):
    """Same encoding as FloodNetVQA.__getitem__: [2 steps x (function, arg1, arg2)]."""
    import numpy as np
    args = np.zeros((2, 3))
    for step, part in enumerate(program_string.split(' & ')):
        if '(' in part:
            func = part[:part.index('(')]
            arg_list = part[part.index('(') + 1:part.index(')')].split(', ')
        else:
            func, arg_list = part, []
        for i, a in enumerate(arg_list):
            args[step][i + 1] = args_vocab[a]
        args[step][0] = func_vocab[func]
    return args


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--question", action="append", required=True, help="repeatable")
    ap.add_argument("--from_pretrained", required=True)
    ap.add_argument("--im_height", type=int, default=64)
    ap.add_argument("--im_width", type=int, default=64)
    ap.add_argument("--num_module_layers", type=int, default=1)
    args = ap.parse_args()

    # Validate cheap inputs first.
    if not os.path.isfile(args.image):
        sys.exit("Image not found: " + os.path.abspath(args.image))
    programs = []
    for q in args.question:
        try:
            programs.append(parse_question(q))
        except ValueError as e:
            sys.exit(str(e))

    import torch
    import numpy as np
    from PIL import Image
    import torchvision.transforms as transforms
    from transformers import BertConfig
    from TMN_FloodNet.Config import PATH
    from TMN_FloodNet_VF_Evaluator import resolve_checkpoint, load_checkpoint_strict
    from TMN.models.module_s import TransformerModuleNet
    from TMN.models.module_vf import TransformerModuleNetWithExtractor
    from TMN.models.visual_tokenizer import VisualTokenizer

    ckpt = resolve_checkpoint(args.from_pretrained)
    cfg = PATH()
    vocab_dir = os.path.join(cfg.dataset_path, "Vocabs")
    func_vocab = json.load(open(os.path.join(vocab_dir, "Functions_Vocab.json")))
    args_vocab = json.load(open(os.path.join(vocab_dir, "Arguments_Vocab.json")))
    ans_vocab = json.load(open(os.path.join(vocab_dir, "Answers_Vocab.json")))
    id_to_answer = {v: k for k, v in ans_vocab.items()}

    # Same model construction as TMN_FloodNet_VF_Evaluator.py (arch 's', vf 'vt').
    config = BertConfig.from_pretrained(cfg.config_file)
    config.num_module_layer = args.num_module_layers
    config.arch = 's'
    config.vf = 'vt'
    config.num_region = 151
    config.use_location_embed = False
    extractor = VisualTokenizer(config)
    transformer = TransformerModuleNet(config, num_modules=6, max_prog_seq=2,
                                       num_progs=6, num_args=6, num_labels=41)
    model = TransformerModuleNetWithExtractor(config, transformer, extractor)
    load_checkpoint_strict(model, ckpt)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    tf = transforms.Compose([transforms.Resize((args.im_height, args.im_width)), transforms.ToTensor()])
    img = tf(Image.open(args.image).convert("RGB")).float().unsqueeze(0).to(device)

    with torch.no_grad():
        for question, (program, qtype) in zip(args.question, programs):
            arg_t = torch.as_tensor(encode_program(program, func_vocab, args_vocab)).long().unsqueeze(0).to(device)
            _, pred = model(img, None, None, arg_t, region_props=None, image_info=None)
            probs = torch.softmax(pred, dim=1)[0]
            top = int(probs.argmax())
            print(f"Q: {question}\n  program: {program}  ({qtype})\n  answer:  {id_to_answer[top]}  (confidence {probs[top]:.2f})")


if __name__ == "__main__":
    main()
