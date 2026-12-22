from __future__ import absolute_import, division, print_function

import argparse
import glob
import os
import matplotlib as mpl
import matplotlib.cm as cm
import numpy as np
import PIL.Image as pil
from PIL import ImageFile
import torch
import torch.nn.functional as F
from torchvision import transforms

import networks
from layers import disp_to_depth
from losses_srg import backproject_to_3d
from utils import infer_decoder_flags, load_checkpoint

ImageFile.LOAD_TRUNCATED_IMAGES = True
_LANCZOS = getattr(pil, "Resampling", pil).LANCZOS


def parse_args():
    parser = argparse.ArgumentParser(
        description="Single-image or folder monocular depth inference for SRG-Depth."
    )
    parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="path to an input image or a directory of images",
    )
    parser.add_argument(
        "--weights_folder",
        type=str,
        required=True,
        help="path to a checkpoint directory containing encoder.pth and depth.pth",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="directory to write outputs (defaults to input image directory)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="lite-mono",
        choices=["lite-mono", "lite-mono-small", "lite-mono-tiny", "lite-mono-8m"],
        help="encoder backbone variant",
    )
    parser.add_argument(
        "--ext", type=str, default="png", help="image extension when --image_path is a folder"
    )
    parser.add_argument("--min_depth", type=float, default=0.1, help="minimum depth bound")
    parser.add_argument("--max_depth", type=float, default=100.0, help="maximum depth bound")
    parser.add_argument(
        "--disable_siru_hard_infer",
        action="store_true",
        help="use continuous temperature-controlled soft SIRU instead of hard jump snapping",
    )
    parser.add_argument("--save_npy", action="store_true", help="save raw scaled disparity .npy")
    parser.add_argument(
        "--save_ply",
        action="store_true",
        help="export unfiltered colored 3D point cloud (.ply) using standard KITTI intrinsics",
    )
    parser.add_argument("--no_cuda", action="store_true", help="run inference on CPU")
    return parser.parse_args()


def save_pointcloud_ply(path, depth_tensor, rgb_tensor):
    """Exports an unfiltered colored 3D point cloud in ASCII PLY format."""
    _, _, h, w = depth_tensor.shape
    K = np.array(
        [[0.58 * w, 0.0, 0.5 * w, 0.0], [0.0, 1.92 * h, 0.5 * h, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    inv_K = torch.from_numpy(np.linalg.pinv(K)).unsqueeze(0).to(depth_tensor.device)
    pts = backproject_to_3d(depth_tensor, inv_K)[0].permute(1, 2, 0).reshape(-1, 3).cpu().numpy()
    cols = (rgb_tensor[0].permute(1, 2, 0).reshape(-1, 3).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)

    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {pts.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(pts, cols):
            f.write(f"{x:.4f} {y:.4f} {z:.4f} {r} {g} {b}\n")


def predict(args):
    device = torch.device("cpu" if (args.no_cuda or not torch.cuda.is_available()) else "cuda")
    weights_dir = os.path.expanduser(args.weights_folder)
    assert os.path.isdir(weights_dir), f"Checkpoint folder not found: {weights_dir}"

    encoder_dict = load_checkpoint(os.path.join(weights_dir, "encoder.pth"), map_location=device)
    decoder_dict = load_checkpoint(os.path.join(weights_dir, "depth.pth"), map_location=device)

    feed_height = int(encoder_dict.get("height", 192))
    feed_width = int(encoder_dict.get("width", 640))

    opt_json_path = os.path.join(os.path.dirname(os.path.normpath(weights_dir)), "opt.json")
    use_siru, use_aniso, hard_infer = infer_decoder_flags(
        decoder_dict,
        opt_json_path=opt_json_path,
        disable_hard_infer=args.disable_siru_hard_infer,
    )

    encoder = networks.LiteMono(model=args.model, height=feed_height, width=feed_width)
    decoder = networks.DepthDecoder(
        encoder.num_ch_enc,
        scales=range(3),
        use_siru=use_siru,
        use_aniso=use_aniso,
        hard_infer=hard_infer,
    )
    encoder.load_state_dict(
        {k: v for k, v in encoder_dict.items() if k in encoder.state_dict()}, strict=True
    )
    decoder.load_state_dict(decoder_dict, strict=True)
    encoder.to(device).eval()
    decoder.to(device).eval()

    if os.path.isfile(args.image_path):
        paths = [args.image_path]
        default_out = os.path.dirname(os.path.abspath(args.image_path))
    elif os.path.isdir(args.image_path):
        paths = sorted(glob.glob(os.path.join(args.image_path, f"*.{args.ext}")))
        default_out = args.image_path
    else:
        raise FileNotFoundError(f"Input path not found: {args.image_path}")

    out_dir = args.output_dir if args.output_dir is not None else default_out
    os.makedirs(out_dir, exist_ok=True)

    print(
        f"-> Running inference on {len(paths)} image(s) at {feed_width}x{feed_height} "
        f"(device={device}, SIRU={use_siru}, Aniso={use_aniso}, HardInfer={hard_infer})"
    )

    to_tensor = transforms.ToTensor()
    with torch.no_grad():
        for idx, image_path in enumerate(paths):
            if image_path.endswith("_disp.png") or image_path.endswith("_disp.jpeg"):
                continue

            pil_img = pil.open(image_path).convert("RGB")
            orig_w, orig_h = pil_img.size
            resized = pil_img.resize((feed_width, feed_height), _LANCZOS)
            inp = to_tensor(resized).unsqueeze(0).to(device)

            outputs = decoder(encoder(inp), inp)
            disp = outputs[("disp", 0)]
            scaled_disp, depth = disp_to_depth(disp, args.min_depth, args.max_depth)

            disp_resized = F.interpolate(
                disp, (orig_h, orig_w), mode="bilinear", align_corners=False
            )
            disp_np = disp_resized.squeeze().cpu().numpy()
            vmax = np.percentile(disp_np, 95)
            normalizer = mpl.colors.Normalize(vmin=float(disp_np.min()), vmax=float(vmax))
            mapper = cm.ScalarMappable(norm=normalizer, cmap="magma")
            color_disp = (mapper.to_rgba(disp_np)[:, :, :3] * 255).astype(np.uint8)

            stem = os.path.splitext(os.path.basename(image_path))[0]
            out_img = os.path.join(out_dir, f"{stem}_disp.png")
            pil.fromarray(color_disp).save(out_img)

            saved = [out_img]
            if args.save_npy:
                out_npy = os.path.join(out_dir, f"{stem}_disp.npy")
                np.save(out_npy, scaled_disp.cpu().numpy())
                saved.append(out_npy)
            if args.save_ply:
                out_ply = os.path.join(out_dir, f"{stem}_pcd.ply")
                save_pointcloud_ply(out_ply, depth, inp)
                saved.append(out_ply)

            print(f"   [{idx + 1}/{len(paths)}] Saved: {', '.join(saved)}")

    print("-> Done!")


if __name__ == "__main__":
    predict(parse_args())
