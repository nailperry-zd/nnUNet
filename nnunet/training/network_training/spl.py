import torch
import torch.nn as nn

import torch.nn.functional as F
from nnunet.training.loss_functions.focal_loss import FocalLossNonBatch
from nnunet.training.network_training.nnUNetTrainerV2_zonal import nnUNetTrainerV2_zonal

softmax_helper = lambda x: F.softmax(x, 1)

class FLCENonBatch_SPL(nn.Module):

    def __init__(self, fl_kwargs, ce_kwargs, epoch_for_weighting=0, max_num_epochs=1000, max_weight=2, reverse=False):
        super().__init__()
        self.fl = FocalLossNonBatch(apply_nonlin=softmax_helper, **fl_kwargs)
        self.ce = FocalLossNonBatch(apply_nonlin=softmax_helper, **ce_kwargs)
        self.epoch_for_weighting = epoch_for_weighting
        self.max_num_epochs = max_num_epochs
        self.max_weight = max_weight
        self.reverse = reverse

    def forward(self, logit, target):
        result_fl = self.fl(logit, target)
        result_ce = self.ce(logit, target)
        ls = 0.5 * result_fl + 0.5 * result_ce
        return ls.mean()


class nnUNet_602_FLCELossNonBatch_EW_500(nnUNetTrainerV2_zonal):
    """
    Info for Fabian: same as internal nnUNetTrainerV2_2
    """

    def __init__(self, plans_file, fold, output_folder=None, dataset_directory=None, batch_dice=True, stage=None,
                 unpack_data=True, deterministic=True, fp16=False):
        super().__init__(plans_file, fold, output_folder, dataset_directory, batch_dice, stage, unpack_data,
                         deterministic, fp16)
        self.max_num_epochs = 500
        print("Setting up self.loss = FLCELossNonBatch_SPL_EW")
        self.loss = FLCENonBatch_SPL({'gamma': 2}, {'gamma': 0}, max_num_epochs=self.max_num_epochs,
                                     epoch_for_weighting=self.max_num_epochs)

if __name__ == "__main__":
    # loss = torch.tensor([0, 0.8, 0.9, 0.1, 0.5, 1])  # loss = 1 - Dice
    # example_difficulty = loss
    # print(f"difficulty={example_difficulty}")
    # current_epoch = 100
    # spl = SymmetricSelfPacedLearning(current_epoch)
    # weight_matrix = spl.compute_weight_matrix(example_difficulty)
    # print(f"epoch={current_epoch}, weight_matrix={weight_matrix}")
    #
    # current_epoch = 500
    # spl = SymmetricSelfPacedLearning(current_epoch)
    # weight_matrix = spl.compute_weight_matrix(example_difficulty)
    # print(f"epoch={current_epoch}, weight_matrix={weight_matrix}")
    #
    # current_epoch = 800
    # spl = SymmetricSelfPacedLearning(current_epoch)
    # weight_matrix = spl.compute_weight_matrix(example_difficulty)
    # print(f"epoch={current_epoch}, weight_matrix={weight_matrix}")

    size = (2, 2, 16, 320, 320)
    size_label = (2, 1, 16, 320, 320)
    pre = torch.softmax(torch.rand(size), dim=1)
    label = torch.randint(0, 2, size_label)

    epoch = 900
