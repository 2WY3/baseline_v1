import sys
sys.path.append('..')

from wrappers.basic_wrapper import DiffusionSparseWrapper
from networks.diffunet import UnetResNetBlock
from utilities.metrics import compute_SSIM
from datasets.aapmmyo import CTTools
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.functional as F

class FNet(nn.Module):
    """ Optical flow estimation network """
    def __init__(self, in_nc):
        super(FNet, self).__init__()
        self.encoder1 = nn.Sequential(nn.Conv2d(2*in_nc, 32, 3, 1, 1, bias=True), nn.LeakyReLU(0.2, inplace=True), nn.Conv2d(32, 32, 3, 1, 1, bias=True), nn.LeakyReLU(0.2, inplace=True), nn.MaxPool2d(2, 2))
        self.encoder2 = nn.Sequential(nn.Conv2d(32, 64, 3, 1, 1, bias=True), nn.LeakyReLU(0.2, inplace=True), nn.Conv2d(64, 64, 3, 1, 1, bias=True), nn.LeakyReLU(0.2, inplace=True), nn.MaxPool2d(2, 2))
        self.encoder3 = nn.Sequential(nn.Conv2d(64, 128, 3, 1, 1, bias=True), nn.LeakyReLU(0.2, inplace=True), nn.Conv2d(128, 128, 3, 1, 1, bias=True), nn.LeakyReLU(0.2, inplace=True), nn.MaxPool2d(2, 2))
        self.decoder1 = nn.Sequential(nn.Conv2d(128, 256, 3, 1, 1, bias=True), nn.LeakyReLU(0.2, inplace=True), nn.Conv2d(256, 256, 3, 1, 1, bias=True), nn.LeakyReLU(0.2, inplace=True))
        self.decoder2 = nn.Sequential(nn.Conv2d(256, 128, 3, 1, 1, bias=True), nn.LeakyReLU(0.2, inplace=True), nn.Conv2d(128, 128, 3, 1, 1, bias=True), nn.LeakyReLU(0.2, inplace=True))
        self.decoder3 = nn.Sequential(nn.Conv2d(128, 64, 3, 1, 1, bias=True), nn.LeakyReLU(0.2, inplace=True), nn.Conv2d(64, 64, 3, 1, 1, bias=True), nn.LeakyReLU(0.2, inplace=True))
        self.flow = nn.Sequential(nn.Conv2d(64, 32, 3, 1, 1, bias=True), nn.LeakyReLU(0.2, inplace=True), nn.Conv2d(32, 2, 3, 1, 1, bias=True))

    def forward(self, x1, x2):
        out = self.encoder1(torch.cat([x1, x2], dim=1))
        out = self.encoder2(out)
        out = self.encoder3(out)
        out = F.interpolate(self.decoder1(out), scale_factor=2, mode='bilinear', align_corners=False)
        out = F.interpolate(self.decoder2(out), scale_factor=2, mode='bilinear', align_corners=False)
        out = F.interpolate(self.decoder3(out), scale_factor=2, mode='bilinear', align_corners=False)
        out = torch.tanh(self.flow(out)) * 24
        return out

def backward_warp(x, flow, mode='bilinear', padding_mode='border'):
    n, c, h, w = x.size()
    iu = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(n, -1, h, -1)
    iv = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(n, -1, -1, w)
    grid = torch.cat([iu, iv], 1).to(flow.device)
    flow = torch.cat([flow[:, 0:1, ...] / ((w - 1.0) / 2.0), flow[:, 1:2, ...] / ((h - 1.0) / 2.0)], dim=1)
    grid = (grid + flow).permute(0, 2, 3, 1)
    if int(''.join(torch.__version__.split('.')[:2])) >= 14:
        output = F.grid_sample(x, grid, mode=mode, padding_mode=padding_mode, align_corners=True)
    else:
        output = F.grid_sample(x, grid, mode=mode, padding_mode=padding_mode)
    return output
def insert_interpolated_elements(view_list, k):
    if len(view_list) < 2 or k <= 0:
        return view_list.copy()

    new_list = []
    for i in range(len(view_list) - 1):
        current = view_list[i]
        next_val = view_list[i + 1]
        new_list.append(current)

        # Calculate step size
        step = (next_val - current) / (k + 1)

        # Generate and append interpolated values
        for j in range(1, k + 1):
            interpolated = current + step * j
            new_list.append(round(interpolated))

    # Add the last element from original list
    new_list.append(view_list[-1])
    return new_list

class ColdDiffusion(DiffusionSparseWrapper):
    def __init__(self,
         opt,
         **wrapper_kwargs
     ):
        super().__init__(**wrapper_kwargs)
        self.opt = opt
        self.denoise_fn = UnetResNetBlock(
            in_channels=2, #(当前帧 + 对齐后的前一帧)
            ch= opt.unet_dim
        )

        self.fnet = FNet(in_nc=1) # 增加光流网络
        self.view_list = [288, 234, 180, 126, 72, 54, 36, 18]

        self.num_timesteps = len(self.view_list)

        self.cttool = CTTools()

    def generate_sparse_and_gt_data(self, mu_ct, num_views):
        if self.opt.dist:
            sparse_mu, gt_mu = self.module.generate_sparse_and_full_ct(mu_ct, num_views= num_views)
        else:
            sparse_mu, gt_mu = self.generate_sparse_and_full_ct(mu_ct, num_views= num_views)

        return sparse_mu, gt_mu

    def forward(self, x_seq, t):
     # x_seq: [B, 2, C, H, W]
     x_prev = x_seq[:, 0]
     x_curr = x_seq[:, 1]

     # 1. 计算光流 (从 current 追溯到 prev)
     flow = self.fnet(x_curr, x_prev)

     # 2. 预测 t-1 帧 (没有前一帧引导，所以用0占位)
     in_prev = torch.cat([x_prev, torch.zeros_like(x_prev)], dim=1)
     pred_prev = self.denoise_fn(in_prev, t)

     # 3. 将 t-1 帧预测结果扭曲对齐到 t 帧视角
     warped_pred_prev = backward_warp(pred_prev, flow)

     # 4. 预测 t 帧 (拼接当前帧与对齐先验)
     in_curr = torch.cat([x_curr, warped_pred_prev], dim=1)
     pred_curr = self.denoise_fn(in_curr, t)

     # 返回序列预测结果和光流（供外部计算损失）
     return torch.stack([pred_prev, pred_curr], dim=1), flow

    @torch.no_grad()
    def sample(self, x_seq, t= None):
        self.denoise_fn.eval()
        if t == None:
            t = self.num_timesteps - 1

        b = x_seq.shape[0]
        x_deg_seq = x_seq.clone()
        t_start = t
        t_id_list = [t_start, 0]

        sequential_budget = t_start + 1
        t_id_list = insert_interpolated_elements(t_id_list, sequential_budget - 2)
        
        for id_id, t_id in enumerate(t_id_list):
            step = torch.full((b, ), t_id, dtype=torch.long, device=x_seq.device)
            
            # 使用光流辅助的序列预测
            x_prev = x_deg_seq[:, 0]
            x_curr = x_deg_seq[:, 1]
            flow = self.fnet(x_curr, x_prev)
            
            in_prev = torch.cat([x_prev, torch.zeros_like(x_prev)], dim=1)
            pred_prev = self.denoise_fn(in_prev, step)
            warped_pred_prev = backward_warp(pred_prev, flow)
            
            in_curr = torch.cat([x_curr, warped_pred_prev], dim=1)
            pred_curr = self.denoise_fn(in_curr, step)
            
            x0_hat_seq = torch.stack([pred_prev, pred_curr], dim=1)
            
            if id_id == 0:
                direct_recon_seq = x0_hat_seq
                
            x0_hat_flat = x0_hat_seq.view(b * 2, 1, x_prev.shape[2], x_prev.shape[3])
            x_curr_deg_flat, _ = self.generate_sparse_and_full_ct(x0_hat_flat, num_views=self.view_list[t_id])
            x_curr_deg_seq = x_curr_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])

            if id_id < len(t_id_list) - 1:
                x_nxt_deg_flat, _ = self.generate_sparse_and_full_ct(x0_hat_flat, num_views=self.view_list[t_id_list[id_id + 1]])
                x_nxt_deg_seq = x_nxt_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                x_deg_seq = x_deg_seq - x_curr_deg_seq + x_nxt_deg_seq
            else:
                x_deg_seq = x0_hat_seq

        return x_deg_seq, direct_recon_seq
    
    @torch.no_grad()
    def iterative_sample(self, x_deg_seq, t_start, iterative_budget, refine_budget=2):
        self.denoise_fn.eval()
        x_deg_seq_in = x_deg_seq.clone()

        current_t = t_start
        b = x_deg_seq.shape[0]

        previous_direct_recon_seq = None
        direct_recon_seq = None
        total_budget = 0

        while (iterative_budget > 0):
            total_budget += 1
            step = torch.full((b,), current_t, dtype=torch.long, device=x_deg_seq.device)
            
            x_prev = x_deg_seq[:, 0]
            x_curr = x_deg_seq[:, 1]
            flow = self.fnet(x_curr, x_prev)
            
            in_prev = torch.cat([x_prev, torch.zeros_like(x_prev)], dim=1)
            pred_prev = self.denoise_fn(in_prev, step)
            warped_pred_prev = backward_warp(pred_prev, flow)
            
            in_curr = torch.cat([x_curr, warped_pred_prev], dim=1)
            pred_curr = self.denoise_fn(in_curr, step)
            
            x0_hat_seq = torch.stack([pred_prev, pred_curr], dim=1)
            
            if direct_recon_seq is None:
                direct_recon_seq = x0_hat_seq
                
            if previous_direct_recon_seq is None:
                sequential_flag = True
            elif compute_SSIM(self.cttool.window_transform(self.cttool.mu2HU(x0_hat_seq[:, 1])),
                              self.cttool.window_transform(self.cttool.mu2HU(previous_direct_recon_seq[:, 1])), data_range=1,
                              spatial_dims=2) < self.opt.time_back_ssim_threshold:
                sequential_flag = True
            else:
                sequential_flag = False
                iterative_budget = iterative_budget - 1

            x0_hat_flat = x0_hat_seq.view(b * 2, 1, x_prev.shape[2], x_prev.shape[3])

            if iterative_budget == 0:
                x_curr_deg_flat, _ = self.generate_sparse_and_full_ct(x0_hat_flat, num_views=self.view_list[current_t])
                x_nxt_deg_flat, _ = self.generate_sparse_and_full_ct(x0_hat_flat, num_views=self.view_list[refine_budget - 1])
                current_t = refine_budget - 1
                x_curr_deg_seq = x_curr_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                x_nxt_deg_seq = x_nxt_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                x_deg_seq = x_deg_seq - x_curr_deg_seq + x_nxt_deg_seq
            else:
                if sequential_flag:
                    x_curr_deg_flat, _ = self.generate_sparse_and_full_ct(x0_hat_flat, num_views=self.view_list[current_t])
                    if current_t > 0:
                        x_nxt_deg_flat, _ = self.generate_sparse_and_full_ct(x0_hat_flat, num_views=self.view_list[current_t - 1])
                    else:
                        x_nxt_deg_flat = x0_hat_flat
                    x_curr_deg_seq = x_curr_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                    x_nxt_deg_seq = x_nxt_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                    current_t = current_t - 1
                    x_deg_seq = x_deg_seq - x_curr_deg_seq + x_nxt_deg_seq
                    previous_direct_recon_seq = x0_hat_seq
                else:
                    x_curr_deg_flat, _ = self.generate_sparse_and_full_ct(x0_hat_flat, num_views=self.view_list[t_start])
                    x_nxt_deg_flat, _ = self.generate_sparse_and_full_ct(x0_hat_flat, num_views=self.view_list[t_start - 1])
                    x_curr_deg_seq = x_curr_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                    x_nxt_deg_seq = x_nxt_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                    current_t = t_start - 1
                    x_deg_seq = x_deg_seq_in - x_curr_deg_seq + x_nxt_deg_seq
                    previous_direct_recon_seq = None

        for i in range(refine_budget):
            total_budget += 1
            step = torch.full((b,), current_t, dtype=torch.long, device=x_deg_seq.device)
            
            x_prev = x_deg_seq[:, 0]
            x_curr = x_deg_seq[:, 1]
            flow = self.fnet(x_curr, x_prev)
            
            in_prev = torch.cat([x_prev, torch.zeros_like(x_prev)], dim=1)
            pred_prev = self.denoise_fn(in_prev, step)
            warped_pred_prev = backward_warp(pred_prev, flow)
            
            in_curr = torch.cat([x_curr, warped_pred_prev], dim=1)
            pred_curr = self.denoise_fn(in_curr, step)
            
            x0_hat_seq = torch.stack([pred_prev, pred_curr], dim=1)
            x0_hat_flat = x0_hat_seq.view(b * 2, 1, x_prev.shape[2], x_prev.shape[3])

            x_curr_deg_flat, _ = self.generate_sparse_and_full_ct(x0_hat_flat, num_views=self.view_list[current_t])
            x_curr_deg_seq = x_curr_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
            
            if current_t > 0:
                x_nxt_deg_flat, _ = self.generate_sparse_and_full_ct(x0_hat_flat, num_views=self.view_list[current_t - 1])
                x_nxt_deg_seq = x_nxt_deg_flat.view(b, 2, 1, x_prev.shape[2], x_prev.shape[3])
                x_deg_seq = x_deg_seq - x_curr_deg_seq + x_nxt_deg_seq
            else:
                x_deg_seq = x0_hat_seq

            current_t = current_t - 1
            
        return x_deg_seq, direct_recon_seq