from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from scripts.portrait_val.guided384 import POS, check_pair, render, to_crop


def test_pixel_centers_on_non_square_source():
    g = SimpleNamespace(source_size=np.array([480, 320]), canvas_size=np.array([256, 256]))
    crop = np.array([[1.2, -0.3, 7], [0.3, 1.2, 8]])
    xy = np.array([[[0.0, 0.0], [123.0, 114.0], [255.0, 255.0]]])
    expected = cv2.transform((xy + 0.5) * [480 / 256, 320 / 256] - 0.5, crop)
    np.testing.assert_allclose(cv2.transform(xy, to_crop(g, crop)), expected)


class FakePipeline:
    def prepare_latents(self, gen):
        return torch.randn(4, generator=gen)

    def __call__(self, **kwargs):
        self.prepare_latents(kwargs["generator"])


class Backend:
    empty = torch.zeros(1)
    pipe = FakePipeline()

    def render(self, proxy, mode, seed):
        self.pipe(
            prompt_embeds=torch.from_numpy(proxy["identity"]),
            negative_prompt_embeds=self.empty,
            controlnet_negative_prompt_embeds=self.empty,
            controlnet_prompt_embeds=self.empty
            if mode == "null"
            else torch.from_numpy(proxy["appearance"]),
            image=self.empty,
            generator=torch.Generator().manual_seed(seed),
            height=512,
            width=512,
            num_inference_steps=25,
            guidance_scale=5,
        )
        return (np.zeros(1),) * 3


def test_actual_latents_and_only_positive_differs():
    backend = Backend()
    p = dict(identity=np.ones(1), appearance=np.ones(1) * 3)
    left, right = [render(backend, (), p, 57, g)[-1] for g in (False, True)]
    check_pair(left, right)
    assert left[POS] != right[POS] and left["initial_noise"] == right["initial_noise"]
    for key in left:
        with pytest.raises(ValueError):
            check_pair(left, {**right, key: left[key] if key == POS else "changed"})
    with pytest.raises(ValueError):
        check_pair(left, render(backend, (), p, 58, True)[-1])
