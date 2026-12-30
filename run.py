import argparse
import os
import random

import numpy as np
import torch

from exp.exp_main import Exp_Main


# =========================================================
# Random seed
# =========================================================
fix_seed = 2021


def set_seed(seed=2021):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(fix_seed)


# =========================================================
# Argument parser
# =========================================================
parser = argparse.ArgumentParser(description='xPatch')

# Basic configuration
parser.add_argument(
    '--is_training',
    type=int,
    required=True,
    default=1,
    help='status'
)

parser.add_argument(
    '--train_only',
    type=bool,
    required=False,
    default=False,
    help='perform training on full input dataset without validation and testing'
)

parser.add_argument(
    '--model_id',
    type=str,
    required=True,
    default='test',
    help='model id'
)

parser.add_argument(
    '--model',
    type=str,
    required=True,
    default='xPatch',
    help='model name, options: [xPatch]'
)


# Data loader
parser.add_argument(
    '--data',
    type=str,
    required=True,
    default='ETTh1',
    help='dataset type'
)

parser.add_argument(
    '--root_path',
    type=str,
    default='./dataset',
    help='root path of the data file'
)

parser.add_argument(
    '--data_path',
    type=str,
    default='ETTh1.csv',
    help='data file'
)

parser.add_argument(
    '--features',
    type=str,
    default='M',
    help=(
        'forecasting task, options: [M, S, MS]; '
        'M: multivariate predict multivariate, '
        'S: univariate predict univariate, '
        'MS: multivariate predict univariate'
    )
)

parser.add_argument(
    '--target',
    type=str,
    default='OT',
    help='target feature in S or MS task'
)

parser.add_argument(
    '--freq',
    type=str,
    default='h',
    help=(
        'frequency for time features encoding, options: '
        '[s: secondly, t: minutely, h: hourly, d: daily, '
        'b: business days, w: weekly, m: monthly]; '
        'more detailed frequencies such as 15min or 3h are also supported'
    )
)

parser.add_argument(
    '--checkpoints',
    type=str,
    default='./checkpoints/',
    help='location of model checkpoints'
)

parser.add_argument(
    '--embed',
    type=str,
    default='timeF',
    help='time features encoding, options: [timeF, fixed, learned]'
)


# Forecasting task
parser.add_argument(
    '--seq_len',
    type=int,
    default=96,
    help='input sequence length'
)

parser.add_argument(
    '--label_len',
    type=int,
    default=48,
    help='start token length'
)

parser.add_argument(
    '--pred_len',
    type=int,
    default=96,
    help='prediction sequence length'
)

parser.add_argument(
    '--enc_in',
    type=int,
    default=7,
    help='encoder input size'
)


# Patch configuration
parser.add_argument(
    '--patch_len',
    type=int,
    default=16,
    help='patch length'
)

parser.add_argument(
    '--stride',
    type=int,
    default=8,
    help='stride'
)

parser.add_argument(
    '--padding_patch',
    type=str,
    default='end',
    help='None: no padding; end: padding on the end'
)


# Moving average configuration
parser.add_argument(
    '--ma_type',
    type=str,
    default='ema',
    help='moving average type, options: [reg, ema, dema]'
)

parser.add_argument(
    '--alpha',
    type=float,
    default=0.3,
    help='alpha'
)

parser.add_argument(
    '--beta',
    type=float,
    default=0.3,
    help='beta'
)


# Optimization
parser.add_argument(
    '--num_workers',
    type=int,
    default=10,
    help='data loader num workers'
)

parser.add_argument(
    '--itr',
    type=int,
    default=1,
    help='experiment repetitions'
)

parser.add_argument(
    '--train_epochs',
    type=int,
    default=50,
    help='training epochs'
)

parser.add_argument(
    '--batch_size',
    type=int,
    default=32,
    help='batch size of training input data'
)

parser.add_argument(
    '--patience',
    type=int,
    default=5,
    help='early stopping patience'
)

parser.add_argument(
    '--learning_rate',
    type=float,
    default=0.0001,
    help='optimizer learning rate'
)

parser.add_argument(
    '--des',
    type=str,
    default='test',
    help='experiment description'
)

parser.add_argument(
    '--loss',
    type=str,
    default='mse',
    help='loss function'
)

parser.add_argument(
    '--lradj',
    type=str,
    default='type1',
    help='learning-rate adjustment strategy'
)

parser.add_argument(
    '--use_amp',
    action='store_true',
    default=False,
    help='use automatic mixed-precision training'
)

parser.add_argument(
    '--revin',
    type=int,
    default=1,
    help='use RevIN: 1 for True, 0 for False'
)

parser.add_argument(
    '--weight_decay',
    type=float,
    default=1e-5,
    help='optimizer weight decay'
)


# GPU
parser.add_argument(
    '--use_gpu',
    type=bool,
    default=True,
    help='use GPU'
)

parser.add_argument(
    '--gpu',
    type=int,
    default=0,
    help='GPU device ID'
)

parser.add_argument(
    '--use_multi_gpu',
    action='store_true',
    default=False,
    help='use multiple GPUs'
)

parser.add_argument(
    '--devices',
    type=str,
    default='0,1,2,3',
    help='device IDs for multiple GPUs'
)

parser.add_argument(
    '--test_flop',
    action='store_true',
    default=False,
    help='calculate FLOPs; see utils/tools for usage'
)


# Time-index embedding
parser.add_argument(
    '--hour_length',
    type=int,
    default=24,
    help='embedding length of hour index'
)

parser.add_argument(
    '--day_length',
    type=int,
    default=7,
    help='embedding length of day index'
)

parser.add_argument(
    '--layers',
    type=float,
    default=2,
    help='number of layers'
)

parser.add_argument(
    '--use_hour_index',
    type=int,
    default=1,
    help='1: use hour index; 0: do not use hour index'
)

parser.add_argument(
    '--use_day_index',
    type=int,
    default=0,
    help='1: use day index; 0: do not use day index'
)


# Model configuration
parser.add_argument(
    '--e_layers',
    type=int,
    default=2,
    help='number of encoder layers'
)

parser.add_argument(
    '--d_model',
    type=int,
    default=128,
    help='model hidden dimension'
)

parser.add_argument(
    '--drop_out',
    type=float,
    default=0.1,
    help='dropout probability'
)


# =========================================================
# Parse arguments
# =========================================================
args = parser.parse_args()

args.use_gpu = bool(
    torch.cuda.is_available() and args.use_gpu
)

if args.use_gpu and args.use_multi_gpu:
    args.devices = args.devices.replace(' ', '')
    device_ids = args.devices.split(',')

    args.device_ids = [
        int(device_id)
        for device_id in device_ids
    ]

    args.gpu = args.device_ids[0]


print('Args in experiment:')
print(args)


# =========================================================
# Experiment
# =========================================================
Exp = Exp_Main


def build_setting(current_args, iteration):
    """Construct the experiment identifier."""

    setting = (
        '{}_{}_{}_ft{}_sl{}_ll{}_pl{}_{}_{}'
        .format(
            current_args.model_id,
            current_args.model,
            current_args.data,
            current_args.features,
            current_args.seq_len,
            current_args.label_len,
            current_args.pred_len,
            current_args.des,
            iteration
        )
    )

    return setting


# =========================================================
# Main
# =========================================================
if __name__ == '__main__':

    if args.is_training:
        for ii in range(args.itr):
            # Reset the seed for each repeated experiment
            set_seed(fix_seed + ii)

            setting = build_setting(
                current_args=args,
                iteration=ii
            )

            exp = Exp(args)

            print(
                '>>>>>>> start training: {} '
                '>>>>>>>>>>>>>>>>>>>>>>>>>>'
                .format(setting)
            )

            exp.train(setting)

            if not args.train_only:
                print(
                    '>>>>>>> start testing: {} '
                    '<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'
                    .format(setting)
                )

                exp.test(setting)

            del exp

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    else:
        ii = 0

        set_seed(fix_seed)

        setting = build_setting(
            current_args=args,
            iteration=ii
        )

        exp = Exp(args)

        print(
            '>>>>>>> testing: {} '
            '<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'
            .format(setting)
        )

        exp.test(
            setting,
            test=1
        )

        del exp

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
