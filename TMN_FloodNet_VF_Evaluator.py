import sys
import os
# Make the repo root importable regardless of the directory the script is launched from.
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import math
import glob
import random
import logging
import argparse
import numpy as np
from sklearn.metrics import f1_score, precision_score, confusion_matrix
import torch
from torch import nn
from tqdm import tqdm, trange
from torch.utils.data import DataLoader
from torch.utils.data import random_split
#from transformers import (WEIGHTS_NAME, AdamW, get_linear_schedule_with_warmup, BertConfig, BertTokenizer)
from transformers import (
    BertConfig,
    BertTokenizer,
    get_linear_schedule_with_warmup,
)

from torch.optim import AdamW

WEIGHTS_NAME = "pytorch_model.bin"
from TMN_FloodNet.Config import PATH
from TMN_FloodNet.DataLoader import FloodNetVQA
from TMN.models.module_vf import TransformerModuleNetWithExtractor

logging.basicConfig(format = "%(asctime)s [%(levelname)s] %(name)s:%(lineno)s %(funcName)s %(message)s",
                    level = logging.INFO)
logger = logging.getLogger(__name__)


def resolve_checkpoint(path_str):
    """Resolve and validate the checkpoint path BEFORE building the (expensive) model.
    Never silently substitutes another checkpoint; lists candidates on failure."""
    ckpt = os.path.abspath(os.path.expanduser(path_str))
    if os.path.isfile(ckpt):
        return ckpt
    model_root = os.path.join(REPO_ROOT, "TMN_FloodNet", "Results", "FloodNet_VT", "Model")
    candidates = []
    for ext in (".bin", ".pt", ".pth", ".ckpt"):
        candidates += glob.glob(os.path.join(model_root, "**", "*" + ext), recursive=True)
    msg = [f"Checkpoint not found: {ckpt}"]
    if os.path.isdir(ckpt):
        msg.append("(that path is a directory; pass the full path to the .bin file)")
    if candidates:
        msg.append("Available checkpoint candidates under " + model_root + ":")
        msg += ["  " + c for c in sorted(candidates)]
        msg.append("Pass one of them with --from_pretrained (the trainer names files "
                   "TMN_FloodNet_L<layers>_Ep<epochs>_ImSize<size>.bin inside Model/<save_name>/).")
    else:
        msg.append("No checkpoint files (.bin/.pt/.pth/.ckpt) found under " + model_root)
    raise FileNotFoundError(os.linesep.join(msg))


def load_checkpoint_strict(model, ckpt_path):
    """Load a raw state_dict (as written by the trainer) with strict key/shape matching.
    weights_only=True avoids arbitrary pickle execution; map_location makes CPU-only machines work."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    if isinstance(state, dict) and state and all(k.startswith("module.") for k in state):
        state = {k[len("module."):]: v for k, v in state.items()}  # DataParallel-saved checkpoint
    model.load_state_dict(state, strict=True)


def safe_div(a, b):
    return a / float(b) if b else float("nan")


def safe_metric(fn, y_true, y_pred):
    return fn(y_true, y_pred, average='weighted', zero_division=0) if len(y_true) else float("nan")


def main():
    parser = argparse.ArgumentParser()
    # Dataset Arguments
    parser.add_argument("--im_height", default=64, type=int, help="image height")
    parser.add_argument("--im_width", default=64, type=int, help="image width")
    # Evaluation Arguments
    parser.add_argument("--seed", type=int, default=42, help="random seed for initialization")
    parser.add_argument("--batch_size", default=32, type=int, help="training batch size")
    # Model Arguments
    parser.add_argument("--from_pretrained", default='', type=str, help="model path")
    parser.add_argument("--num_module_layers", type=int, default=1, help="Number of module layers.")
    parser.add_argument("--arch", type=str, default='s', help="Network architecture (stack, tree)", choices=['s', 't'])
    parser.add_argument("--vf", type=str, default='vt', help="use othre visual features", choices=['region', 'vt'])
    args = parser.parse_args()

    ckpt_path = resolve_checkpoint(args.from_pretrained) if args.from_pretrained else None
    
    print('Arguments: ')
    print(args)
    print("Importing path Configs")

    path_cfgs = PATH()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpu = torch.cuda.device_count()

    config = BertConfig.from_pretrained(path_cfgs.config_file)
    config.num_module_layer = args.num_module_layers
    config.arch = args.arch
    config.vf = args.vf
    config.use_location_embed = True
    
    print('Bert Model Configuration: ')
    print(config)
    print("Number of Module Layers: ", config.num_module_layer)
    print("Visual Features: ", 'Visual-Tokenizer' if args.vf == 'vt' else 'region')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if n_gpu > 0:
        torch.cuda.manual_seed_all(args.seed)
    print('Seeds set for Reproducbility.')

    if args.arch == 's':
        from TMN.models.module_s import TransformerModuleNet
        print("Selected Architecture:  Stacked TMN")
    elif args.arch == 't':
        from TMN.models.module_t import TransformerModuleNet
        print("Selected Architecture:  Tree TMN")
        print('Tree TMN not Compatible with FloodNet')
        exit()
    else:
        print("Architecture should be [s, t], for FloodNet only stack")
        exit()

    # Set Up Model for Training
    extractor = None
    if not args.vf:
        print("use pre-trained object detector")
        exit()
    else:
        if args.vf == 'region':
            print("Selected Feature Extractor: Regional features without Visual Genome")
            print("Please select Visual Tokenizer")
            exit()
        elif args.vf == 'vt':
            from TMN.models.visual_tokenizer import VisualTokenizer
            extractor = VisualTokenizer(config)
            print("Selected Feature Extractor: Grid Features as Tokens with Visual Tokenizer")
            if args.arch == 's':
                config.num_region = 151
            elif args.arch == 't':
                config.num_region = 302
            config.use_location_embed = False    

    transformer = TransformerModuleNet(config, 
                                       num_modules = 6,  # Number of Module corresponding to each function (typically equals to num_progs) 
                                       max_prog_seq = 2, # Maximum Program Sequence
                                       num_progs = 6,    # Number of different programs
                                       num_args = 6,     # Number of different arguments
                                       num_labels = 41)  # Number of Possible Answers in Entire Dataset
    model = TransformerModuleNetWithExtractor(config, transformer, extractor)

    if args.from_pretrained:
        load_checkpoint_strict(model, ckpt_path)
        print(f'Loaded Pretrained Model From {ckpt_path}')
    else:
        print('WARNING: --from_pretrained not given; evaluating randomly initialised weights.')

    model.to(device)
    model.eval()  # disable dropout for inference (trainer's own test loop does this too)
    print('Model Initialized to: ',device)
    
    test_dataset = FloodNetVQA(dataroot = path_cfgs.dataset_path,
                               partition = 'Test',
                               height = args.im_height,
                               width = args.im_width)

    test_data_loader = DataLoader(test_dataset, 
                                  batch_size = args.batch_size, 
                                  num_workers = 4)
                    
    logger.info('Model Testing Started')
    torch.set_grad_enabled(False)

    eval_total_matches = 0
    eval_total_loss = 0

    total_simple = 0
    total_complex = 0
    total_yesno = 0
    total_condition = 0
    total_road_condition = 0
    eval_simple_matches = 0
    eval_complex_matches = 0
    eval_yesno_matches = 0
    eval_condition_matches = 0
    eval_road_condition_matches = 0
    y_true_total = []
    y_pred_total = []
    y_true_simple = []
    y_pred_simple = []
    y_true_complex = []
    y_pred_complex = []
    y_true_yesno = []
    y_pred_yesno = []
    y_true_condition = []
    y_pred_condition = []
    y_true_road_condition = []
    y_pred_road_condition = []

    '''for step, batch in enumerate(test_data_loader):
        if device != torch.device("cpu"):
            #batch = tuple(t.cuda(device=device, non_blocking=True) for t in batch)
            img, qs, qs_type, pg_str, arguments, answer_id = (batch)
        regions, img_info, spatials, image_mask  = None, None, None, None  # Visual Tokenizer does not use these arguments
        #spatials = np.zeros((self.region_len, 5))
        
        img = img.type(torch.FloatTensor).to(device)'''''
    for step, batch in enumerate(test_data_loader):
        iterId = step

        # Unpack the batch on both CPU and GPU.
        img, qs, qs_type, pg_str, arguments, answer_id = batch

        regions, img_info, spatials, image_mask = None, None, None, None

        img = img.float().to(device)
        arguments = arguments.long().to(device)
        answer_id = answer_id.long().to(device)
        arguments = arguments.type(torch.LongTensor).to(device)
        answer_id = answer_id.type(torch.LongTensor).to(device)
        _, pred =  model(img, spatials, image_mask, arguments, region_props=regions, image_info=img_info)

        loss_fn = nn.CrossEntropyLoss()
        loss = loss_fn(pred, answer_id)

        if n_gpu > 1:
            loss = loss.mean() 

        logits = torch.max(pred, 1)[1].data  # argmax

        # Total Accuracy Calculation
        count_matches = ((logits - answer_id) == 0).sum().float()
        eval_total_matches += count_matches.item()   
        eval_total_loss += loss.item()

        # Question Typewise Score Calculation
        for id in range(len(qs_type)):
            y_true_total.append(answer_id[id].cpu())
            y_pred_total.append(logits[id].cpu())
            if qs_type[id] == 'Simple_Counting':
                total_simple += 1
                if logits[id] == answer_id[id]:
                    eval_simple_matches += 1
                y_true_simple.append(answer_id[id].cpu())
                y_pred_simple.append(logits[id].cpu())
            if qs_type[id] == 'Complex_Counting':
                total_complex += 1
                if logits[id] == answer_id[id]:
                    eval_complex_matches += 1
                y_true_complex.append(answer_id[id].cpu())
                y_pred_complex.append(logits[id].cpu())
            if qs_type[id] == 'Yes_No':
                total_yesno += 1
                if logits[id] == answer_id[id]:
                    eval_yesno_matches += 1
                y_true_yesno.append(answer_id[id].cpu())
                y_pred_yesno.append(logits[id].cpu())
            if qs_type[id] == 'Condition_Recognition':
                total_condition += 1
                if logits[id] == answer_id[id]:
                    eval_condition_matches += 1
                y_true_condition.append(answer_id[id].cpu())
                y_pred_condition.append(logits[id].cpu())
            if qs_type[id] == 'Road_Condition_Recognition':
                total_road_condition += 1
                if logits[id] == answer_id[id]:
                    eval_road_condition_matches += 1
                y_true_road_condition.append(answer_id[id].cpu())
                y_pred_road_condition.append(logits[id].cpu())

    y_true_np = np.array(y_true_total)
    y_pred_np = np.array(y_pred_total)
    #path = '/DATA/FloodNet/Code/TMN_FloodNet/Confusion_Matrix/'
    import os

    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "TMN_FloodNet",
        "Results",
        "FloodNet_VF_Test",
        "Confusion_Matrix"
    )

    os.makedirs(path, exist_ok=True)
    path = path + os.sep
    np.save(path+'y_true.npy',y_true_np)
    np.save(path+'y_pred.npy',y_pred_np)
    print('Labels Saved')

    eval_acc = eval_total_matches / float(len(test_dataset))
    eval_f1 = safe_metric(f1_score, y_true_total, y_pred_total)
    eval_prec = safe_metric(precision_score, y_true_total, y_pred_total)
    
    eval_simple_acc = safe_div(eval_simple_matches, total_simple)
    eval_simple_f1 = safe_metric(f1_score, y_true_simple, y_pred_simple)
    eval_simple_prec = safe_metric(precision_score, y_true_simple, y_pred_simple)
    
    eval_complex_acc = safe_div(eval_complex_matches, total_complex)
    eval_complex_f1 = safe_metric(f1_score, y_true_complex, y_pred_complex)
    eval_complex_prec = safe_metric(precision_score, y_true_complex, y_pred_complex)
    
    eval_yesno_acc = safe_div(eval_yesno_matches, total_yesno)
    eval_yesno_f1 = safe_metric(f1_score, y_true_yesno, y_pred_yesno)
    eval_yesno_prec = safe_metric(precision_score, y_true_yesno, y_pred_yesno)
    
    eval_condition_acc = safe_div(eval_condition_matches, total_condition)
    eval_condition_f1 = safe_metric(f1_score, y_true_condition, y_pred_condition)
    eval_condition_prec = safe_metric(precision_score, y_true_condition, y_pred_condition)
    
    eval_road_condition_acc = safe_div(eval_road_condition_matches, total_road_condition)
   
    eval_road_condition_f1 = safe_metric(f1_score, y_true_road_condition, y_pred_road_condition)
    eval_road_condition_prec = safe_metric(precision_score, y_true_road_condition, y_pred_road_condition)
    
    eval_loss = eval_total_loss / float(len(test_dataset))

    print('Test Results:') 
    print(f'Total::                         Accuracy: {"{:.4f}".format(eval_acc)}       F1 Score: {"{:.4f}".format(eval_f1)}        Precision: {"{:.4f}".format(eval_prec)}', flush=True)
    print(f'Simple Counting::               Accuracy: {"{:.4f}".format(eval_simple_acc)}       F1 Score: {"{:.4f}".format(eval_simple_f1)}        Precision: {"{:.4f}".format(eval_simple_prec)}', flush=True)
    print(f'Complex Counting::              Accuracy: {"{:.4f}".format(eval_complex_acc)}       F1 Score: {"{:.4f}".format(eval_complex_f1)}        Precision: {"{:.4f}".format(eval_complex_prec)}', flush=True)
    print(f'Yes-No Question                 Accuracy: {"{:.4f}".format(eval_yesno_acc)}       F1 Score: {"{:.4f}".format(eval_yesno_f1)}        Precision: {"{:.4f}".format(eval_yesno_prec)}', flush=True)
    print(f'Condition-Recongnition Question Accuracy: {"{:.4f}".format(eval_condition_acc)}       F1 Score: {"{:.4f}".format(eval_condition_f1)}        Precision: {"{:.4f}".format(eval_condition_prec)}', flush=True)
    print(f'Road Condition Question         Accuracy: {"{:.4f}".format(eval_road_condition_acc)}       F1 Score: {"{:.4f}".format(eval_road_condition_f1)}        Precision: {"{:.4f}".format(eval_road_condition_prec)}', flush=True)
    print(f'Total Cross-Entropy::               Loss: {"{:.4f}".format(eval_loss)}', flush=True)
    logger.info('Model Testing Finished')
    print('Experiment Finished')

    print('Confusion Matrix::')
    print('Final Confusion Matrix Overall')
    print(confusion_matrix(y_true_total, y_pred_total) if len(y_true_total) else 'No samples of this question type in the test split.')
    print('Simple Counting')
    print(confusion_matrix(y_true_simple, y_pred_simple) if len(y_true_simple) else 'No samples of this question type in the test split.')
    print('Complex Counting')
    print(confusion_matrix(y_true_complex, y_pred_complex) if len(y_true_complex) else 'No samples of this question type in the test split.')
    print('Yes-No')
    print(confusion_matrix(y_true_yesno, y_pred_yesno) if len(y_true_yesno) else 'No samples of this question type in the test split.')
    print('Image Condition Recongnition')
    print(confusion_matrix(y_true_condition, y_pred_condition) if len(y_true_condition) else 'No samples of this question type in the test split.')
    print('Road Condition Recognition')
    print(confusion_matrix(y_true_road_condition, y_pred_road_condition) if len(y_true_road_condition) else 'No samples of this question type in the test split.')

if __name__ == "__main__":
    main()