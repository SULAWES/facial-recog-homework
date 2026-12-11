"""Frozen GeoAnon backend. Face-Adapter dependencies are imported only on the compute host."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from facial_recog.core.registry import ANONYMIZERS
from facial_recog.models.anonymizer.geoanon_geometry import (
    affine_chain,
    composite,
    expand,
    hull,
    replacement_masks,
    warp,
)
from facial_recog.preprocessing.face_geometry import EYE_CONTOURS, MOUTH_CONTOURS


def frozen(model):
    return model.eval().requires_grad_(False).cuda()


def tensor(rgb):
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].cuda().float() / 127.5 - 1


def crop_transforms(g):
    from data import datasets_faceswap as alignment

    x1, y1, x2, y2 = g.face_box
    half = 0.81 * max(x2 - x1, y2 - y1)
    center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    box = center + half * np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]])
    crop = alignment.transformation_from_points(box, alignment.mean_box_lm4p_512)
    pts5 = cv2.transform(g.five_points[None], crop)[0]
    aligned = alignment.get_affine_transform(pts5, alignment.mean_face_lm5p_256)
    if np.linalg.det(aligned[:, :2]) < 1e-5:
        raise ValueError("Invalid five-point alignment")
    return crop, aligned


class FaceGeometryEncoder:
    def __init__(self, assets):
        self.assets = Path(assets).resolve()
        self.ckpt = self.assets / "adapter"
        sys.path.insert(0, str(self.assets / "Face-Adapter"))
        from third_party.model_resnet_d3dfr import getd3dfr_res50

        checkpoint = self.ckpt / "third_party/d3dfr_res50_nofc.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        self.d3dfr = frozen(getd3dfr_res50(str(checkpoint)))

    def fit(self, rgb, geometry):
        crop, align = crop_transforms(geometry)
        crop_rgb = warp(rgb, crop, 512)
        aligned = tensor(warp(crop_rgb, align, 256))
        coeff = self.d3dfr(aligned)
        if coeff.shape != (1, 261) or not coeff.isfinite().all():
            raise ValueError("Invalid D3DFR coefficients")
        return crop, align, crop_rgb, aligned, coeff


class ProxyEncoder(FaceGeometryEncoder):
    def __init__(self, assets):
        super().__init__(assets)
        from face_adapter.model_to_token import ID2Token, Image2Token
        from third_party.insightface_backbone_conv import getarcface
        from transformers import CLIPImageProcessor, CLIPVisionModel

        file = self.ckpt / "third_party/insightface_glint360k.pth"
        if not file.is_file():
            raise FileNotFoundError(file)
        self.arcface = frozen(getarcface(str(file)))
        self.vision = frozen(CLIPVisionModel.from_pretrained(self.ckpt / "vision_encoder"))
        self.processor = CLIPImageProcessor()
        self.id_tokens = frozen(ID2Token(num_layers=3))
        self.appearance = frozen(Image2Token(num_layers=3))
        for model, name in [(self.id_tokens, "net_id2token"), (self.appearance, "net_image2token")]:
            model.load_state_dict(torch.load(self.ckpt / f"{name}.pth", map_location="cpu"))

    def encode(self, rgb, geometry):
        _, _, crop, aligned, coeff = self.fit(rgb, geometry)
        ident = self.arcface(
            F.interpolate(
                aligned, size=(128, 128), mode="bilinear", align_corners=False, antialias=True
            )
        )
        pixels = self.processor(images=Image.fromarray(crop), return_tensors="pt").pixel_values
        features = self.vision(pixels.cuda()).last_hidden_state
        return dict(
            shape=coeff[:, :80].cpu().numpy(),
            identity=self.id_tokens(ident).half().cpu().numpy(),
            appearance=self.appearance(features).half().cpu().numpy(),
        )


def prepare_target(encoder, parser, rgb, geometry):
    crop, align, crop_rgb, _, coeff = encoder.fit(rgb, geometry)
    parsing = parser(tensor(crop_rgb))[0]
    parsing = F.interpolate(parsing, (512, 512), mode="bilinear", align_corners=False)
    # Cache only expression, pose, translation and gaze from the source.
    allowed = torch.zeros_like(coeff)
    for region in [slice(80, 144), slice(224, 227), slice(254, 261)]:
        allowed[:, region] = coeff[:, region]
    return dict(
        crop=crop,
        align=align,
        coeff=allowed.cpu().numpy(),
        parsing=parsing.argmax(1)[0].byte().cpu().numpy(),
    )


@ANONYMIZERS.register("geoanon")
class GeoAnon:
    def __init__(self, config):
        from diffusers import (
            AutoencoderKL,
            ControlNetModel,
            EulerDiscreteScheduler,
            UNet2DConditionModel,
        )

        self.config = config
        assets = Path(config["asset_root"])
        sys.path.insert(0, str(assets / "Face-Adapter"))
        from geoanon_native_pipeline import StableDiffusionFaceAdapterPipeline, draw_pts70_batch
        from third_party.d3dfr.bfm import BFM

        ckpt = assets / "adapter"
        self.bfm = frozen(
            BFM(
                focal=1015 * 256 / 224,
                image_size=256,
                bfm_model_path=ckpt / "third_party/BFM_model_front.mat",
            )
        )
        self.draw = draw_pts70_batch
        opts = dict(torch_dtype=torch.float16, local_files_only=True)
        self.pipe = StableDiffusionFaceAdapterPipeline.from_pretrained(
            config["base_model"],
            controlnet=ControlNetModel.from_pretrained(ckpt / "controlnet", **opts),
            unet=UNet2DConditionModel.from_pretrained(ckpt / "pretrained_unet", **opts),
            vae=AutoencoderKL.from_pretrained(assets / "vae", **opts),
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
            **opts,
        ).to("cuda")
        self.pipe.scheduler = EulerDiscreteScheduler.from_config(self.pipe.scheduler.config)
        for m in self.pipe.components.values():
            if isinstance(m, torch.nn.Module):
                frozen(m)
        self.pipe.set_progress_bar_config(disable=True)
        self.empty = (
            torch.load(assets / "Face-Adapter/empty_prompt_embedding.pth", map_location="cpu")
            .reshape(1, 77, 768)
            .half()
            .cuda()
        )

    def render(self, rgb, canvas, geometry, cached, proxy, mode, seed):
        if mode not in {"null", "donor"}:
            raise ValueError("Invalid appearance mode")
        coeff = torch.from_numpy(cached["coeff"].copy()).cuda()
        coeff[:, :80] = torch.from_numpy(proxy["shape"]).cuda()
        crop, align = cached["crop"], cached["align"]
        landmarks = self.bfm.get_lm68(coeff)
        points = self.draw(landmarks, coeff[:, 257:], align[None], 512)[0]
        vertices = self.bfm.get_vertex(coeff)[0].cpu().numpy()
        vertices[:, 1] = 255 - vertices[:, 1]
        projected = hull(cv2.transform(vertices[None], cv2.invertAffineTransform(align))[0], 512)
        # Project pixel centers between the resized project canvas and the raw source image.
        sx, sy = geometry.source_size / geometry.canvas_size
        to_crop = affine_chain([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2]], crop)
        inner = warp(geometry.inner_face_mask, to_crop, 512, binary=True)
        protected = np.zeros_like(inner)
        for line in (sum(EYE_CONTOURS[:2], ()), sum(EYE_CONTOURS[2:], ()), sum(MOUTH_CONTOURS, ())):
            xy = cv2.transform(geometry.landmarks[None, list(line), :2], crop)[0]
            protected |= hull(xy, 512)
        core, alpha = replacement_masks(
            inner,
            projected,
            cached["parsing"],
            expand(protected, 5),
            self.config["dilation_px"],
            self.config["feather_px"],
        )
        condition = np.where(core[..., None], np.asarray(points), warp(rgb, crop, 512))
        donor = torch.from_numpy(proxy["identity"]).cuda()
        appearance = self.empty if mode == "null" else torch.from_numpy(proxy["appearance"]).cuda()
        result = self.pipe(
            prompt_embeds=donor,
            negative_prompt_embeds=self.empty,
            controlnet_prompt_embeds=appearance,
            controlnet_negative_prompt_embeds=self.empty,
            image=tensor(condition).half(),
            height=512,
            width=512,
            generator=torch.Generator("cpu").manual_seed(seed),
            num_inference_steps=self.config["steps"],
            guidance_scale=float(self.config["guidance_scale"]),
        ).images[0]
        final = composite(canvas, np.asarray(result), alpha, cv2.invertAffineTransform(to_crop))
        return final, condition, alpha
