"""One fixed-budget D+ renderer for both the 384-row and disjoint Val runs."""

import time

import numpy as np
import torch

from ..adapter import motion_mask
from ..direct_composite import FaceParser
from . import auxiliary, cache, fusion, motion, partners, render, rim, teachers, votes

BATCH = 8


def final_matte(sample, image, labels):
    fixed, _ = cache.mask((sample, image, labels))
    return rim.edges(sample, labels, fixed)


class Pipeline:
    def __init__(self, model, auxiliary_name):
        self.model, self.audit = render.restore(model)
        self.engine = render.ReplayRenderer()
        self.parser = FaceParser()
        self.teacher = teachers.Teachers()
        if motion.frozen_digest((*self.engine.frozen, self.teacher)) != self.audit["frozen"]:
            raise ValueError("Frozen training state mismatch")
        self.buffalo = auxiliary.Buffalo()
        self.vote = votes.load(auxiliary_name)
        self.references = partners.references()

    def candidates(self, sample, driver, crop, draw, detector, workers):
        """Render one batch. The uncorrected D input still uses the trained B2 compositor."""
        engine = self.engine
        n = len(draw)
        batch = cache.stack([sample] * n, ("box", "shape", "quad", "theta"))
        batch["proxy"] = torch.tensor(draw, device="cuda")
        batch.update({k: v.expand(n, *v.shape[1:]) for k, v in driver.items()})
        proxy = engine.proxy(batch["proxy"])
        base = motion.absolute(batch["exp"], proxy["exp"])
        draft = engine.decode(batch, proxy, base)
        meta = [rim.geometry(sample, im, crop, detector) for im in fusion.quantize(draft)]
        matrix = torch.from_numpy(np.stack([x[0] for x in meta])).cuda()
        layer = motion.project(draft, matrix)
        images = fusion.quantize(layer)
        labels, repairs = [], []
        for j, y in enumerate(images):
            z = self.parser(sample["src"], y)
            fix = []
            oval = sample["inner"] >= 128
            if not fusion.visible_face(z[0], oval).any():
                z[0, oval] = 1
                fix.append("source_oval")
            if (z[1] == 1).sum() < 64:
                matrix[j] = torch.as_tensor(crop, device=matrix.device)
                layer[j] = motion.project(draft[j : j + 1], matrix[j : j + 1])[0]
                images[j] = fusion.quantize(layer[j : j + 1])[0]
                z[1] = self.parser(sample["src"], images[j])[1]
                fix.append("crop")
                if not (z[1] == 1).any():
                    z[1, oval] = 1
                    fix.append("donor_support")
                meta[j][1].update(map_fallback=True, matrix=matrix[j].tolist(), scale=1, shift=0)
            repairs.append(fix)
            labels.append(z)
        jobs = [
            workers.submit(cache.mask, (sample, y, z)) for y, z in zip(images, labels, strict=True)
        ]
        fixed = [job.result()[0] for job in jobs]
        disabled, _ = rim.edges(sample, labels[0], fixed[0])
        feedback = fusion.compose(layer, cache.stack(fixed), "B2")
        initial = self.teacher(feedback, batch, identity=False)
        batch.update({"initial_" + k: v for k, v in initial.items()})
        delta = self.model(motion.condition(batch, proxy))
        relative = self.model.relative(delta)
        if (delta[:, ~motion_mask()] != 0).any() or relative.abs().max() > 1.000001:
            raise ValueError("Invalid learned drive")
        target = engine.decode(batch, proxy, base + delta)
        corrected = motion.project(target, matrix)
        # Unlike the differentiable D training path, reparse the corrected face.
        # Its hairline and jaw can differ visibly from the fixed first pass.
        jobs = []
        projected = fusion.quantize(corrected)
        for j, y in enumerate(projected):
            z = self.parser(sample["src"], y)
            z[0] = labels[j][0]
            if (z[1] == 1).sum() < 64:
                z[1] = labels[j][1]
                repairs[j].append("draft_labels")
            jobs.append(workers.submit(final_matte, sample, y, z))
        mattes, notes = zip(*(job.result() for job in jobs), strict=True)
        cfg = cache.stack(mattes)
        final = fusion.quantize(rim.blend(corrected, cfg))
        first = fusion.quantize(rim.blend(layer[:1], cache.stack([disabled])))[0]
        np.testing.assert_array_equal(disabled["alpha"], mattes[0]["alpha"])
        rms = relative.square().mean(1).sqrt().tolist()
        audit = [
            dict(proxy=p, **meta[j][1], **notes[j], repair=repairs[j], rms=rms[j])
            for j, p in enumerate(draw)
        ]
        for item in mattes[1:]:
            np.testing.assert_array_equal(item["alpha"], mattes[0]["alpha"])
        return final, first, mattes[0]["alpha"], audit, projected

    @torch.no_grad()
    def run(self, sample, row, detector, workers):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        crop, face = motion.source_crop(self.engine.lp, sample["src"], sample["points"])
        driver = self.engine.drive(fusion.pixels(torch.from_numpy(face[None]).cuda()))
        if "target" in row:
            np.testing.assert_array_equal(crop, row["crop"])
            np.testing.assert_array_equal(driver["exp"].cpu().numpy().ravel(), row["target"])
        batch = cache.stack([sample], ("src", "box", "quad", "theta"))
        driver.update(self.teacher(fusion.pixels(batch["src"]), batch, identity=False))
        poses = partners.partners(row["full_index"])
        pixels, traces, donors = [], [], []
        for j in range(0, len(poses), BATCH):
            images, frozen, alpha, audit, projected = self.candidates(
                sample, driver, crop, poses[j : j + BATCH], detector, workers
            )
            if not j:
                first, support = frozen, alpha
            else:
                np.testing.assert_array_equal(support, alpha)
            pixels.extend(images)
            traces.extend(audit)
            donors.extend(projected)
        torch.cuda.synchronize()
        render_time = time.perf_counter() - start
        render_mem = torch.cuda.max_memory_allocated()
        outside = support == 0
        for image in [first, *pixels]:
            if not np.array_equal(image[outside], sample["src"][outside]):
                raise ValueError("Candidate changed an outside pixel")
        partners.assess(pixels, donors, traces, sample, self, detector, workers)
        choice = partners.choose(traces, row["full_index"])
        torch.cuda.synchronize()
        meta = dict(
            choice=choice,
            proposals=traces,
            seconds=time.perf_counter() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
            render_seconds=render_time,
            render_peak=render_mem,
        )
        return pixels, first, support, meta
