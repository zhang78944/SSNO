import torch
import torch.nn as nn
import torch.nn.functional as F



def ssim(pred, gt, C1=0.01**2, C2=0.03**2):

    mu_pred = F.avg_pool2d(pred, 3, 1, 0)
    mu_gt   = F.avg_pool2d(gt,   3, 1, 0)

    mu_pred2 = mu_pred * mu_pred
    mu_gt2   = mu_gt * mu_gt
    mu_pred_gt = mu_pred * mu_gt

    sigma_pred = F.avg_pool2d(pred * pred, 3, 1, 0) - mu_pred2
    sigma_gt   = F.avg_pool2d(gt * gt,     3, 1, 0) - mu_gt2
    sigma_pred_gt = F.avg_pool2d(pred * gt, 3, 1, 0) - mu_pred_gt

    SSIM_n = (2 * mu_pred_gt + C1) * (2 * sigma_pred_gt + C2)
    SSIM_d = (mu_pred2 + mu_gt2 + C1) * (sigma_pred + sigma_gt + C2)

    ssim_map = SSIM_n / SSIM_d
    return ssim_map.mean()



class MixedLoss(nn.Module):
    def __init__(self, l1_weight=0.8, ssim_weight=0.2, epi_weight=0.0):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.l1_w = l1_weight
        self.ssim_w = ssim_weight
        self.epi_w = epi_weight

    def forward(self, pred, gt):
        loss_l1 = self.l1(pred, gt)
        loss_ssim = 1 - ssim(pred, gt)

        loss = self.l1_w * loss_l1 + self.ssim_w * loss_ssim


        if self.epi_w > 0:
            diff_h = torch.abs(pred[:, :, 1:, :] - pred[:, :, :-1, :]).mean()
            diff_w = torch.abs(pred[:, :, :, 1:] - pred[:, :, :, :-1]).mean()
            epi_loss = diff_h + diff_w
            loss = loss + self.epi_w * epi_loss

        return loss
