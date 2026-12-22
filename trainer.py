from __future__ import absolute_import, division, print_function

import json
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

try:
    from tensorboardX import SummaryWriter
except ImportError:
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        class SummaryWriter:
            def __init__(self, *args, **kwargs):
                pass

            def add_scalar(self, *args, **kwargs):
                pass

            def add_image(self, *args, **kwargs):
                pass

import datasets
import networks
from layers import (
    BackprojectDepth,
    Project3D,
    SSIM,
    compute_depth_errors,
    disp_to_depth,
    get_smooth_loss,
    transformation_from_parameters,
)
from losses_srg import (
    compute_interior_normal_loss,
    compute_pmcc_loss,
    compute_routing_entropy_loss,
    compute_sc_sfm_loss,
    get_pmcc_schedule,
)
from utils import load_checkpoint, normalize_image, readlines, sec_to_hm_str

try:
    from linear_warmup_cosine_annealing_warm_restarts_weight_decay import ChainedScheduler
except ImportError:
    class ChainedScheduler(optim.lr_scheduler.CosineAnnealingLR):
        def __init__(
            self,
            optimizer,
            T_0=21,
            T_mul=1,
            eta_min=5e-6,
            last_epoch=-1,
            max_lr=1e-4,
            warmup_steps=0,
            gamma=0.9,
        ):
            super().__init__(optimizer, T_max=max(1, T_0), eta_min=eta_min, last_epoch=last_epoch)


class Trainer:
    """Self-supervised monocular training pipeline for SRG-Depth."""

    def __init__(self, options):
        self.opt = options
        self.log_path = os.path.join(self.opt.log_dir, self.opt.model_name)

        assert self.opt.height % 32 == 0, "'height' must be a multiple of 32"
        assert self.opt.width % 32 == 0, "'width' must be a multiple of 32"

        self.models = {}
        self.models_pose = {}
        self.parameters_to_train = []
        self.parameters_to_train_pose = []

        use_cuda = (not self.opt.no_cuda) and torch.cuda.is_available()
        self.device = torch.device("cuda" if use_cuda else "cpu")
        if use_cuda:
            torch.backends.cudnn.benchmark = True

        self.num_scales = len(self.opt.scales)
        self.num_input_frames = len(self.opt.frame_ids)
        self.num_pose_frames = 2 if self.opt.pose_model_input == "pairs" else self.num_input_frames

        assert self.opt.frame_ids[0] == 0, "frame_ids must start with 0"

        self.use_pose_net = not (self.opt.use_stereo and self.opt.frame_ids == [0])
        if self.opt.use_stereo and "s" not in self.opt.frame_ids:
            self.opt.frame_ids.append("s")

        self.models["encoder"] = networks.LiteMono(
            model=self.opt.model,
            drop_path_rate=self.opt.drop_path,
            width=self.opt.width,
            height=self.opt.height,
        ).to(self.device)
        self.parameters_to_train += list(self.models["encoder"].parameters())

        self.models["depth"] = networks.DepthDecoder(
            self.models["encoder"].num_ch_enc,
            self.opt.scales,
            use_siru=self.opt.use_siru,
            use_aniso=self.opt.use_aniso,
            hard_infer=not self.opt.disable_siru_hard_infer,
        ).to(self.device)
        self.parameters_to_train += list(self.models["depth"].parameters())

        if self.use_pose_net:
            if self.opt.pose_model_type == "separate_resnet":
                self.models_pose["pose_encoder"] = networks.ResnetEncoder(
                    self.opt.num_layers,
                    self.opt.weights_init == "pretrained",
                    num_input_images=self.num_pose_frames,
                ).to(self.device)
                self.parameters_to_train_pose += list(
                    self.models_pose["pose_encoder"].parameters()
                )
                self.models_pose["pose"] = networks.PoseDecoder(
                    self.models_pose["pose_encoder"].num_ch_enc,
                    num_input_features=1,
                    num_frames_to_predict_for=2,
                ).to(self.device)
            elif self.opt.pose_model_type == "shared":
                self.models_pose["pose"] = networks.PoseDecoder(
                    self.models["encoder"].num_ch_enc, self.num_pose_frames
                ).to(self.device)
            self.parameters_to_train_pose += list(self.models_pose["pose"].parameters())

        if self.opt.predictive_mask:
            assert self.opt.disable_automasking, (
                "When using predictive_mask, disable automasking with --disable_automasking"
            )
            self.models["predictive_mask"] = networks.DepthDecoder(
                self.models["encoder"].num_ch_enc,
                self.opt.scales,
                num_output_channels=(len(self.opt.frame_ids) - 1),
            ).to(self.device)
            self.parameters_to_train += list(self.models["predictive_mask"].parameters())

        self.model_optimizer = optim.AdamW(
            self.parameters_to_train, self.opt.lr[0], weight_decay=self.opt.weight_decay
        )
        self.model_lr_scheduler = ChainedScheduler(
            self.model_optimizer,
            T_0=int(self.opt.lr[2]),
            T_mul=1,
            eta_min=self.opt.lr[1],
            last_epoch=-1,
            max_lr=self.opt.lr[0],
            warmup_steps=0,
            gamma=0.9,
        )

        if self.use_pose_net:
            self.model_pose_optimizer = optim.AdamW(
                self.parameters_to_train_pose, self.opt.lr[3], weight_decay=self.opt.weight_decay
            )
            self.model_pose_lr_scheduler = ChainedScheduler(
                self.model_pose_optimizer,
                T_0=int(self.opt.lr[5]),
                T_mul=1,
                eta_min=self.opt.lr[4],
                last_epoch=-1,
                max_lr=self.opt.lr[3],
                warmup_steps=0,
                gamma=0.9,
            )

        if self.opt.load_weights_folder is not None:
            self.load_model()
        if self.opt.mypretrain is not None:
            self.load_pretrain()

        print("Training model named:\n  ", self.opt.model_name)
        print("Models and logs are saved to:\n  ", self.log_path)
        print("Training device:\n  ", self.device)

        datasets_dict = {
            "kitti": datasets.KITTIRAWDataset,
            "kitti_odom": datasets.KITTIOdomDataset,
            "kitti_depth": datasets.KITTIDepthDataset,
        }
        self.dataset = datasets_dict[self.opt.dataset]

        fpath = os.path.join(os.path.dirname(__file__), "splits", self.opt.split, "{}_files.txt")
        train_filenames = readlines(fpath.format("train"))
        val_filenames = readlines(fpath.format("val"))
        img_ext = ".png" if self.opt.png else ".jpg"

        self.num_total_steps = len(train_filenames) // self.opt.batch_size * self.opt.num_epochs

        train_dataset = self.dataset(
            self.opt.data_path,
            train_filenames,
            self.opt.height,
            self.opt.width,
            self.opt.frame_ids,
            4,
            is_train=True,
            img_ext=img_ext,
        )
        if self.opt.skip_train_gt_depth:
            train_dataset.load_depth = False
        self.train_loader = DataLoader(
            train_dataset,
            self.opt.batch_size,
            shuffle=True,
            num_workers=self.opt.num_workers,
            pin_memory=use_cuda,
            drop_last=True,
            persistent_workers=(self.opt.num_workers > 0),
        )

        val_dataset = self.dataset(
            self.opt.data_path,
            val_filenames,
            self.opt.height,
            self.opt.width,
            self.opt.frame_ids,
            4,
            is_train=False,
            img_ext=img_ext,
        )
        if self.opt.skip_train_gt_depth:
            val_dataset.load_depth = False
        self.val_loader = DataLoader(
            val_dataset,
            self.opt.batch_size,
            shuffle=True,
            num_workers=self.opt.num_workers,
            pin_memory=False,
            drop_last=True,
            persistent_workers=(self.opt.num_workers > 0),
        )
        self.val_iter = iter(self.val_loader)

        self.writers = {
            mode: SummaryWriter(os.path.join(self.log_path, mode)) for mode in ["train", "val"]
        }

        if not self.opt.no_ssim:
            self.ssim = SSIM().to(self.device)

        self.backproject_depth = {}
        self.project_3d = {}
        for scale in self.opt.scales:
            h = self.opt.height // (2 ** scale)
            w = self.opt.width // (2 ** scale)
            self.backproject_depth[scale] = BackprojectDepth(self.opt.batch_size, h, w).to(self.device)
            self.project_3d[scale] = Project3D(self.opt.batch_size, h, w).to(self.device)

        self.depth_metric_names = [
            "de/abs_rel",
            "de/sq_rel",
            "de/rms",
            "de/log_rms",
            "da/a1",
            "da/a2",
            "da/a3",
        ]

        print("Using split:\n  ", self.opt.split)
        print(f"There are {len(train_dataset)} training items and {len(val_dataset)} validation items\n")

        self.epoch = 0
        self.step = 0
        self.start_time = time.time()
        self.save_opts()

    def set_train(self):
        for m in self.models.values():
            m.train()
        for m in self.models_pose.values():
            m.train()

    def set_eval(self):
        for m in self.models.values():
            m.eval()
        for m in self.models_pose.values():
            m.eval()

    def train(self):
        self.epoch = 0
        self.step = 0
        self.start_time = time.time()
        for self.epoch in range(self.opt.num_epochs):
            self.run_epoch()
            if (self.epoch + 1) % self.opt.save_frequency == 0 or (self.epoch + 1) == self.opt.num_epochs:
                self.save_model()

    def run_epoch(self):
        print(f"Training epoch {self.epoch}")
        self.set_train()

        for batch_idx, inputs in enumerate(self.train_loader):
            before_op_time = time.time()

            outputs, losses = self.process_batch(inputs)

            self.model_optimizer.zero_grad()
            if self.use_pose_net:
                self.model_pose_optimizer.zero_grad()
            losses["loss"].backward()
            self.model_optimizer.step()
            if self.use_pose_net:
                self.model_pose_optimizer.step()

            duration = time.time() - before_op_time

            early_phase = batch_idx % self.opt.log_frequency == 0 and self.step < 20000
            late_phase = self.step % 2000 == 0
            if early_phase or late_phase:
                self.log_time(batch_idx, duration, float(losses["loss"].detach().cpu()))
                if "depth_gt" in inputs:
                    self.compute_depth_losses(inputs, outputs, losses)
                self.log("train", inputs, outputs, losses)
                self.val()

            self.step += 1

        self.model_lr_scheduler.step()
        if self.use_pose_net:
            self.model_pose_lr_scheduler.step()

    def process_batch(self, inputs):
        for key, ipt in inputs.items():
            inputs[key] = ipt.to(self.device)

        if self.opt.pose_model_type == "shared":
            all_color_aug = torch.cat([inputs[("color_aug", i, 0)] for i in self.opt.frame_ids])
            all_features = self.models["encoder"](all_color_aug)
            all_features = [torch.split(f, self.opt.batch_size) for f in all_features]
            features = {k: [f[i] for f in all_features] for i, k in enumerate(self.opt.frame_ids)}
            outputs = self.models["depth"](features[0], inputs[("color", 0, 0)])
        else:
            features = self.models["encoder"](inputs[("color_aug", 0, 0)])
            outputs = self.models["depth"](features, inputs[("color", 0, 0)])

        if (self.opt.use_pmcc and self.epoch >= self.opt.pmcc_start_epoch) or (
            self.opt.sc_sfm_baseline and self.epoch >= self.opt.sc_sfm_start_epoch
        ):
            with torch.no_grad():
                for frame_id in self.opt.frame_ids[1:]:
                    if frame_id == "s":
                        continue
                    if self.opt.pose_model_type == "shared":
                        src_features = features[frame_id]
                    else:
                        src_features = self.models["encoder"](inputs[("color_aug", frame_id, 0)])
                    src_out = self.models["depth"](src_features, inputs[("color", frame_id, 0)])
                    src_disp = src_out[("disp", 0)]
                    if src_disp.shape[-2:] != (self.opt.height, self.opt.width):
                        src_disp = F.interpolate(
                            src_disp,
                            [self.opt.height, self.opt.width],
                            mode="bilinear",
                            align_corners=False,
                        )
                    _, src_depth = disp_to_depth(src_disp, self.opt.min_depth, self.opt.max_depth)
                    outputs[("depth_src", frame_id, 0)] = src_depth.detach()

        if self.opt.predictive_mask:
            outputs["predictive_mask"] = self.models["predictive_mask"](features)

        if self.use_pose_net:
            outputs.update(self.predict_poses(inputs, features))

        self.generate_images_pred(inputs, outputs)
        losses = self.compute_losses(inputs, outputs)
        return outputs, losses

    def predict_poses(self, inputs, features):
        outputs = {}
        if self.num_pose_frames == 2:
            if self.opt.pose_model_type == "shared":
                pose_feats = {f_i: features[f_i] for f_i in self.opt.frame_ids}
            else:
                pose_feats = {f_i: inputs[("color_aug", f_i, 0)] for f_i in self.opt.frame_ids}

            for f_i in self.opt.frame_ids[1:]:
                if f_i != "s":
                    pose_inputs = (
                        [pose_feats[f_i], pose_feats[0]]
                        if f_i < 0
                        else [pose_feats[0], pose_feats[f_i]]
                    )
                    if self.opt.pose_model_type == "separate_resnet":
                        pose_inputs = [self.models_pose["pose_encoder"](torch.cat(pose_inputs, 1))]

                    axisangle, translation = self.models_pose["pose"](pose_inputs)
                    outputs[("axisangle", 0, f_i)] = axisangle
                    outputs[("translation", 0, f_i)] = translation
                    outputs[("cam_T_cam", 0, f_i)] = transformation_from_parameters(
                        axisangle[:, 0], translation[:, 0], invert=(f_i < 0)
                    )
        else:
            if self.opt.pose_model_type == "separate_resnet":
                pose_inputs = torch.cat(
                    [inputs[("color_aug", i, 0)] for i in self.opt.frame_ids if i != "s"], 1
                )
                pose_inputs = [self.models_pose["pose_encoder"](pose_inputs)]
            else:
                pose_inputs = [features[i] for i in self.opt.frame_ids if i != "s"]

            axisangle, translation = self.models_pose["pose"](pose_inputs)
            for i, f_i in enumerate(self.opt.frame_ids[1:]):
                if f_i != "s":
                    outputs[("axisangle", 0, f_i)] = axisangle
                    outputs[("translation", 0, f_i)] = translation
                    outputs[("cam_T_cam", 0, f_i)] = transformation_from_parameters(
                        axisangle[:, i], translation[:, i]
                    )
        return outputs

    def val(self):
        self.set_eval()
        try:
            inputs = next(self.val_iter)
        except StopIteration:
            self.val_iter = iter(self.val_loader)
            inputs = next(self.val_iter)

        with torch.no_grad():
            outputs, losses = self.process_batch(inputs)
            if "depth_gt" in inputs:
                self.compute_depth_losses(inputs, outputs, losses)
            self.log("val", inputs, outputs, losses)
            del inputs, outputs, losses
        self.set_train()

    def generate_images_pred(self, inputs, outputs):
        for scale in self.opt.scales:
            disp = outputs[("disp", scale)]
            if self.opt.v1_multiscale:
                source_scale = scale
            else:
                disp = F.interpolate(
                    disp, [self.opt.height, self.opt.width], mode="bilinear", align_corners=False
                )
                source_scale = 0

            _, depth = disp_to_depth(disp, self.opt.min_depth, self.opt.max_depth)
            outputs[("depth", 0, scale)] = depth

            for frame_id in self.opt.frame_ids[1:]:
                T = inputs["stereo_T"] if frame_id == "s" else outputs[("cam_T_cam", 0, frame_id)]
                cam_points = self.backproject_depth[source_scale](
                    depth, inputs[("inv_K", source_scale)]
                )
                pix_coords = self.project_3d[source_scale](
                    cam_points, inputs[("K", source_scale)], T
                )
                outputs[("sample", frame_id, scale)] = pix_coords
                outputs[("color", frame_id, scale)] = F.grid_sample(
                    inputs[("color", frame_id, source_scale)],
                    pix_coords,
                    padding_mode="border",
                    align_corners=True,
                )
                if not self.opt.disable_automasking:
                    outputs[("color_identity", frame_id, scale)] = inputs[
                        ("color", frame_id, source_scale)
                    ]

    def compute_reprojection_loss(self, pred, target):
        l1_loss = torch.abs(target - pred).mean(1, True)
        if self.opt.no_ssim:
            return l1_loss
        ssim_loss = self.ssim(pred, target).mean(1, True)
        return 0.85 * ssim_loss + 0.15 * l1_loss

    def compute_losses(self, inputs, outputs):
        losses = {}
        total_loss = 0.0

        for scale in self.opt.scales:
            loss = 0.0
            reprojection_losses = []
            source_scale = scale if self.opt.v1_multiscale else 0

            disp = outputs[("disp", scale)]
            color = inputs[("color", 0, scale)]
            target = inputs[("color", 0, source_scale)]

            for frame_id in self.opt.frame_ids[1:]:
                pred = outputs[("color", frame_id, scale)]
                reprojection_losses.append(self.compute_reprojection_loss(pred, target))
            reprojection_losses = torch.cat(reprojection_losses, 1)

            if not self.opt.disable_automasking:
                identity_reprojection_losses = []
                for frame_id in self.opt.frame_ids[1:]:
                    pred = inputs[("color", frame_id, source_scale)]
                    identity_reprojection_losses.append(self.compute_reprojection_loss(pred, target))
                identity_reprojection_losses = torch.cat(identity_reprojection_losses, 1)

                if self.opt.avg_reprojection:
                    identity_reprojection_loss = identity_reprojection_losses.mean(1, keepdim=True)
                else:
                    identity_reprojection_loss = identity_reprojection_losses
            elif self.opt.predictive_mask:
                mask = outputs["predictive_mask"][("disp", scale)]
                if not self.opt.v1_multiscale:
                    mask = F.interpolate(
                        mask, [self.opt.height, self.opt.width], mode="bilinear", align_corners=False
                    )
                reprojection_losses = reprojection_losses * mask
                loss += 0.2 * nn.BCELoss()(mask, torch.ones_like(mask)).mean()

            reprojection_loss = (
                reprojection_losses.mean(1, keepdim=True)
                if self.opt.avg_reprojection
                else reprojection_losses
            )

            if not self.opt.disable_automasking:
                identity_reprojection_loss = (
                    identity_reprojection_loss
                    + torch.randn(identity_reprojection_loss.shape, device=self.device) * 1e-5
                )
                combined = torch.cat((identity_reprojection_loss, reprojection_loss), dim=1)
            else:
                combined = reprojection_loss

            if combined.shape[1] == 1:
                to_optimise = combined
            else:
                to_optimise, idxs = torch.min(combined, dim=1)

            if not self.opt.disable_automasking:
                outputs[f"identity_selection/{scale}"] = (
                    idxs > identity_reprojection_loss.shape[1] - 1
                ).float()

            loss += to_optimise.mean()

            mean_disp = disp.mean(2, True).mean(3, True)
            norm_disp = disp / (mean_disp + 1e-7)
            smooth_loss = get_smooth_loss(norm_disp, color)

            loss += self.opt.disparity_smoothness * smooth_loss / (2 ** scale)
            total_loss += loss
            losses[f"loss/{scale}"] = loss

        total_loss /= self.num_scales

        if self.opt.use_siru and self.opt.route_ent_weight > 0:
            route_loss = 0.0
            route_terms = 0
            for scale in self.opt.scales:
                if ("routing_entropy", scale) in outputs:
                    route_loss += compute_routing_entropy_loss(
                        outputs[("routing_entropy", scale)],
                        outputs[("jump_indicator", scale)],
                    ) / (2 ** scale)
                    route_terms += 1
            if route_terms > 0:
                losses["loss/route"] = route_loss
                total_loss += self.opt.route_ent_weight * route_loss

        if (
            self.opt.use_edsr
            and self.opt.surface_reg_weight > 0
            and self.epoch >= self.opt.edsr_start_epoch
        ):
            jump_0 = None if self.opt.edsr_rgb_only else outputs.get(("jump_indicator", 0), None)
            edsr_loss = compute_interior_normal_loss(
                outputs[("depth", 0, 0)],
                inputs[("color", 0, 0)],
                inputs[("inv_K", 0)],
                jump_indicator=jump_0,
            )
            ramp = min(1.0, float(self.epoch - self.opt.edsr_start_epoch + 1) / 3.0)
            losses["loss/edsr"] = edsr_loss
            total_loss += (self.opt.surface_reg_weight * ramp) * edsr_loss

        if self.opt.use_pmcc:
            lambda_g, q_val = get_pmcc_schedule(
                self.epoch,
                start_epoch=self.opt.pmcc_start_epoch,
                lambda_max=self.opt.pmcc_weight,
                q_min=self.opt.pmcc_q_min,
                q_max=self.opt.pmcc_q_max,
            )
            if lambda_g > 0:
                pmcc_loss = 0.0
                pmcc_count = 0
                automask = outputs.get("identity_selection/0", None)
                jump_0_pmcc = outputs.get(("jump_indicator", 0), None)
                for frame_id in self.opt.frame_ids[1:]:
                    if frame_id == "s" or ("depth_src", frame_id, 0) not in outputs:
                        continue
                    pmcc_loss += compute_pmcc_loss(
                        outputs[("depth", 0, 0)],
                        outputs[("depth_src", frame_id, 0)],
                        inputs[("K", 0)],
                        inputs[("inv_K", 0)],
                        outputs[("cam_T_cam", 0, frame_id)],
                        automask=automask,
                        q_ratio=q_val,
                        jump_indicator=jump_0_pmcc,
                        boundary_gated=self.opt.pmcc_boundary_gated,
                    )
                    pmcc_count += 1
                if pmcc_count > 0:
                    pmcc_loss = pmcc_loss / pmcc_count
                    losses["loss/pmcc"] = pmcc_loss
                    total_loss += lambda_g * pmcc_loss

        if self.opt.sc_sfm_baseline and self.epoch >= self.opt.sc_sfm_start_epoch:
            sc_loss = 0.0
            sc_count = 0
            for frame_id in self.opt.frame_ids[1:]:
                if frame_id == "s" or ("depth_src", frame_id, 0) not in outputs:
                    continue
                l_gc, _ = compute_sc_sfm_loss(
                    outputs[("depth", 0, 0)],
                    outputs[("depth_src", frame_id, 0)],
                    inputs[("K", 0)],
                    inputs[("inv_K", 0)],
                    outputs[("cam_T_cam", 0, frame_id)],
                )
                sc_loss += l_gc
                sc_count += 1
            if sc_count > 0:
                sc_loss = sc_loss / sc_count
                losses["loss/sc_gc"] = sc_loss
                total_loss += self.opt.sc_sfm_weight * sc_loss

        losses["loss"] = total_loss
        return losses

    def compute_depth_losses(self, inputs, outputs, losses):
        depth_pred = torch.clamp(
            F.interpolate(
                outputs[("depth", 0, 0)], [375, 1242], mode="bilinear", align_corners=False
            ),
            1e-3,
            80,
        ).detach()

        depth_gt = inputs["depth_gt"]
        mask = depth_gt > 0

        crop_mask = torch.zeros_like(mask)
        crop_mask[:, :, 153:371, 44:1197] = 1
        mask = mask * crop_mask

        depth_gt = depth_gt[mask]
        depth_pred = depth_pred[mask]
        depth_pred = depth_pred * (torch.median(depth_gt) / torch.median(depth_pred))
        depth_pred = torch.clamp(depth_pred, min=1e-3, max=80)

        depth_errors = compute_depth_errors(depth_gt, depth_pred)
        for i, metric in enumerate(self.depth_metric_names):
            losses[metric] = np.array(depth_errors[i].cpu())

    def log_time(self, batch_idx, duration, loss):
        samples_per_sec = self.opt.batch_size / max(duration, 1e-6)
        time_sofar = time.time() - self.start_time
        training_time_left = (
            (self.num_total_steps / self.step - 1.0) * time_sofar if self.step > 0 else 0
        )
        lr_d = self.model_optimizer.param_groups[0]["lr"]
        lr_p = self.model_pose_optimizer.param_groups[0]["lr"] if self.use_pose_net else 0.0
        print(
            f"epoch {self.epoch:>3} | lr {lr_d:.6f} | lr_p {lr_p:.6f} | batch {batch_idx:>6} | "
            f"examples/s: {samples_per_sec:5.1f} | loss: {loss:.5f} | "
            f"elapsed: {sec_to_hm_str(time_sofar)} | left: {sec_to_hm_str(training_time_left)}"
        )

    def log(self, mode, inputs, outputs, losses):
        writer = self.writers[mode]
        for l, v in losses.items():
            writer.add_scalar(f"{l}", v, self.step)

        for j in range(min(4, self.opt.batch_size)):
            for s in self.opt.scales:
                for frame_id in self.opt.frame_ids:
                    writer.add_image(
                        f"color_{frame_id}_{s}/{j}", inputs[("color", frame_id, s)][j].data, self.step
                    )
                    if s == 0 and frame_id != 0:
                        writer.add_image(
                            f"color_pred_{frame_id}_{s}/{j}",
                            outputs[("color", frame_id, s)][j].data,
                            self.step,
                        )
                writer.add_image(
                    f"disp_{s}/{j}", normalize_image(outputs[("disp", s)][j]), self.step
                )
                if self.opt.predictive_mask:
                    for f_idx, frame_id in enumerate(self.opt.frame_ids[1:]):
                        writer.add_image(
                            f"predictive_mask_{frame_id}_{s}/{j}",
                            outputs["predictive_mask"][("disp", s)][j, f_idx][None, ...],
                            self.step,
                        )
                elif not self.opt.disable_automasking:
                    writer.add_image(
                        f"automask_{s}/{j}",
                        outputs[f"identity_selection/{s}"][j][None, ...],
                        self.step,
                    )

    def save_opts(self):
        models_dir = os.path.join(self.log_path, "models")
        os.makedirs(models_dir, exist_ok=True)
        with open(os.path.join(models_dir, "opt.json"), "w") as f:
            json.dump(self.opt.__dict__.copy(), f, indent=2)

    def save_model(self):
        save_folder = os.path.join(self.log_path, "models", f"weights_{self.epoch}")
        os.makedirs(save_folder, exist_ok=True)

        for model_name, model in self.models.items():
            to_save = model.state_dict()
            if model_name == "encoder":
                to_save["height"] = self.opt.height
                to_save["width"] = self.opt.width
                to_save["use_stereo"] = self.opt.use_stereo
            torch.save(to_save, os.path.join(save_folder, f"{model_name}.pth"))

        for model_name, model in self.models_pose.items():
            torch.save(model.state_dict(), os.path.join(save_folder, f"{model_name}.pth"))

        torch.save(self.model_optimizer.state_dict(), os.path.join(save_folder, "adam.pth"))
        if self.use_pose_net:
            torch.save(
                self.model_pose_optimizer.state_dict(), os.path.join(save_folder, "adam_pose.pth")
            )

    def load_pretrain(self):
        path = os.path.expanduser(self.opt.mypretrain)
        ckpt = load_checkpoint(path, map_location=self.device)
        pretrained_dict = ckpt["model"] if "model" in ckpt else ckpt
        model_dict = self.models["encoder"].state_dict()
        pretrained_dict = {
            k: v for k, v in pretrained_dict.items() if (k in model_dict and not k.startswith("norm"))
        }
        model_dict.update(pretrained_dict)
        self.models["encoder"].load_state_dict(model_dict)
        print(f"Loaded pretrained encoder from {path}")

    def load_model(self):
        folder = os.path.expanduser(self.opt.load_weights_folder)
        assert os.path.isdir(folder), f"Cannot find folder {folder}"
        print(f"Loading model from {folder}")

        for n in self.opt.models_to_load:
            path = os.path.join(folder, f"{n}.pth")
            if not os.path.isfile(path):
                continue
            print(f"Loading {n} weights...")
            pretrained_dict = load_checkpoint(path, map_location=self.device)
            if n in self.models_pose:
                model_dict = self.models_pose[n].state_dict()
                model_dict.update({k: v for k, v in pretrained_dict.items() if k in model_dict})
                self.models_pose[n].load_state_dict(model_dict)
            elif n in self.models:
                model_dict = self.models[n].state_dict()
                model_dict.update({k: v for k, v in pretrained_dict.items() if k in model_dict})
                self.models[n].load_state_dict(model_dict)

        opt_path = os.path.join(folder, "adam.pth")
        opt_pose_path = os.path.join(folder, "adam_pose.pth")
        if os.path.isfile(opt_path):
            print("Loading Adam optimizer state...")
            self.model_optimizer.load_state_dict(load_checkpoint(opt_path, map_location=self.device))
            if self.use_pose_net and os.path.isfile(opt_pose_path):
                self.model_pose_optimizer.load_state_dict(
                    load_checkpoint(opt_pose_path, map_location=self.device)
                )
