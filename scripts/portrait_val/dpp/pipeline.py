"""Independent D++ inference, from one cached source canvas to quantized final RGB."""

import copy
import time

import cv2
import numpy as np
import torch

from facial_recog.datasets.transforms import align_five_points
from facial_recog.preprocessing.face_geometry import EYE_CONTOURS

from ..adapter import motion_mask
from ..anon import auxiliary, cache, fusion, motion, partners, propose, render, rim, teachers
from ..anon import contract as c
from ..direct_composite import FaceParser
from ..protocol import read
from . import bank, correction, fit, forecast, mesh, priors, rank, signals, targets

EYE_CONTROL = c.CKPT / "dpp_eyes"


def eye_regions(points):
    regions = []
    for lines in (EYE_CONTOURS[:2], EYE_CONTOURS[2:]):
        poly = cv2.convexHull(np.rint(points[np.concatenate(lines)]).astype(np.int32))
        mask = np.zeros((256, 256), np.uint8)
        cv2.fillConvexPoly(mask, poly, 1)
        regions.append(mask > 0)
    return regions


def eye_detail(eyes, matte):
    """Do not give a good eye score to skin-only filling of a visible eyelid region."""
    result = []
    for eye in eyes:
        weights = matte["alpha"][eye].astype(float) / 255.0
        detail = matte["mix"][eye].astype(float) / 255.0
        core = weights == 1
        result.append(dict(
            visible=int(core.sum()), filled=int((core & (detail == 0)).sum()),
            gap=float((weights * (1 - detail)).sum() / max(1, len(weights))),
        ))
    return result


def seam(source, final, alpha):
    """Colour change across the common feather band, in 16-level units."""
    band = (alpha > 0) & (alpha < 255)
    if not band.any():
        return 0.0
    return float(np.abs(final[band].astype(float) - source[band]).mean() / 16.0)


def chips(images, five):
    return [align_five_points(x, five, 112) for x in images]


def standardized(value, reference):
    return (value - reference[0]) / reference[1]


def subset(data, ix):
    return {k: v[ix] for k, v in data.items()}


class Pipeline:
    def __init__(self, model, learned=False, refined=False):
        self.model, self.audit = fit.restore(model)
        self.engine = render.ReplayRenderer()
        self.parser = FaceParser()
        self.teacher = teachers.Teachers()
        self.net = mesh.load().cuda()
        if fit.frozen(self.engine, self.teacher, self.net) != self.audit["frozen"]:
            raise ValueError("Frozen training model drift")
        self.buffalo = auxiliary.Buffalo()
        self.vote = targets.vote_model()
        self.glint = bank.glint_model()
        self.bank = bank.load()
        self.references = partners.references()
        self.classes = targets.class_order()
        self.response = correction.load(model, EYE_CONTROL.name) if refined else None
        if refined:
            if read(EYE_CONTROL / "complete.json")["variant"] != "eyes_035":
                raise ValueError("Only the validated partial eye correction is eligible")
            np.testing.assert_array_equal(self.response["scale"], self.model.local_scale.cpu())
        self.predictor = None
        if learned:
            self.predictor, results = forecast.load()
            if not all(results[key]["eligible"] for key in forecast.OUTPUT):
                raise ValueError("Insufficient internal evidence for Scout")
        for key, field in (("canonical", "kp"), ("motion", "exp")):
            actual = self.engine.proxies[field].flatten(1).cpu().numpy()
            np.testing.assert_array_equal(self.bank[key], actual)

    def predict_prior(self, sample, rgb, theta, driver, query):
        if self.predictor is None:
            raise ValueError("Uninitialized Scout predictor")
        action = targets.local(self.net, rgb, theta)["action"]
        src = priors.descriptors(
            sample["shape"][None], driver["rotation"].cpu().numpy(), driver["exp"].cpu().numpy(),
            action.cpu().numpy(), driver["au"].cpu().numpy(), driver["vit7"].cpu().numpy(),
        )
        affinity = priors.affinities(query[None, :2], self.bank["identity"][:, :2])
        return forecast.predict(self.predictor, src[0], affinity[0])

    def driver(self, sample, mode, workers):
        """No proxy or historical candidate is read from the source record."""
        src = sample["src"]
        crop, face = motion.source_crop(self.engine.lp, src, sample["points"])
        small = None
        if mode in rank.STAGED:
            small = workers.submit(self.buffalo, src, sample["five"])
        driver = self.engine.drive(fusion.pixels(torch.from_numpy(face[None]).cuda()))
        b = cache.stack([sample], ("src", "box", "quad", "theta"))
        rgb = fusion.pixels(b["src"])
        driver.update(self.teacher(rgb, b, identity=mode in rank.STAGED))
        vote = targets.posterior(self.vote, [src], [sample["box"]])
        driver["vote"] = vote
        driver.update(targets.compare(driver["logits"], vote, self.classes))
        glint = bank.glint(self.glint, chips([src], sample["five"]))[0]
        pre, risk = [], []
        if small is not None:
            query = np.stack((small.result(), driver["id"][0].cpu().numpy(), glint))
            pre, risk = bank.shortlist(self.bank, query, 8)
            if mode == "scout":
                pred = self.predict_prior(sample, rgb, b["theta"], driver, query)
                risk = rank.blend_prior(risk, pred)
                pre = rank.ordered(self.bank, risk)
            risk = risk.tolist()
        return dict(
            crop=crop, batch=driver, face=rgb, eyes=eye_regions(sample["points"]),
            glint=glint, shortlist=pre, prior=risk,
        )

    def drafts(self, src, driver, draw, detector, workers, fast):
        """Freeze alignment and B2 feedback for every attempted proxy."""
        n = len(draw)
        b = cache.stack([src] * n, ("box", "shape", "quad", "theta"))
        b["proxy"] = torch.tensor(draw, device="cuda")
        b.update({k: v.expand(n, *v.shape[1:]) for k, v in driver["batch"].items()})
        p = self.engine.proxy(b["proxy"])
        base = motion.absolute(b["exp"], p["exp"])
        raw = self.engine.decode(b, p, base)
        crop = driver["crop"]
        geom = [rim.geometry(src, im, crop, detector) for im in fusion.quantize(raw)]
        matrix = torch.from_numpy(np.stack([t[0] for t in geom])).cuda()
        layer = motion.project(raw, matrix)
        projected = fusion.quantize(layer)
        labels, traces, jobs = [], [], []
        for j, y in enumerate(projected):
            pair = self.parser(src["src"], y)
            repair = []
            oval = src["inner"] >= 128
            if not fusion.visible_face(pair[0], oval).any():
                pair[0, oval] = 1
                repair.append("source_oval")
            if (pair[1] == 1).sum() < 64:
                matrix[j] = torch.as_tensor(crop, device=matrix.device)
                layer[j] = motion.project(raw[j : j + 1], matrix[j : j + 1])[0]
                y = fusion.quantize(layer[j : j + 1])[0]
                pair[1] = self.parser(src["src"], y)[1]
                repair.append("crop")
                if not (pair[1] == 1).any():
                    pair[1, oval] = 1
                    repair.append("donor_support")
                geom[j][1].update(map_fallback=True, matrix=matrix[j].tolist(), scale=1, shift=0)
            labels.append(pair)
            traces.append(dict(proxy=draw[j], **geom[j][1], repair=repair))
            jobs.append(workers.submit(cache.mask, (src, y, pair)))
        fixed = [job.result()[0] for job in jobs]
        if "action" not in driver:
            source_alpha = torch.from_numpy(fixed[0]["alpha"][None]).cuda()
            driver["action"] = targets.local(self.net, driver["face"], b["theta"][:1], source_alpha)
        b.update({k: v.expand(n, *v.shape[1:]) for k, v in driver["action"].items()})
        feedback = fusion.compose(layer, cache.stack(fixed), "B2")
        first = self.teacher(feedback, b, identity=fast)
        b.update({"initial_" + k: v for k, v in first.items()})
        images = fusion.quantize(feedback)
        draft = targets.local(self.net, fusion.pixels(torch.from_numpy(images).cuda()), b["theta"])
        b.update({"draft_" + k: v for k, v in draft.items()})
        trace = self.screen(src, driver, images, fixed, b, traces) if fast else []
        return b, matrix, labels, traces, trace

    def screen(self, src, driver, images, fixed, b, traces):
        """Cheap risk and expression feedback for the frozen drafts only."""
        mu, std, _, _ = self.references
        cas = (b["initial_id"] * b["id"]).sum(1).cpu().numpy()
        arc = bank.glint(self.glint, chips(images, src["five"])) @ driver["glint"]
        z = standardized(arc, self.bank["references"])
        vote = targets.posterior(self.vote, images, [src["box"]] * len(images))
        vj = auxiliary.js(
            b["initial_logits"].softmax(1).cpu().numpy(), b["vit7"].cpu().numpy()
        )
        pj = auxiliary.js(vote.cpu().numpy(), b["vote"].cpu().numpy())
        au = (b["initial_au"] - b["au"]).abs().mean(1).tolist()
        local, _ = signals.local_error(
            b["draft_action"], b["action"], b["visible"], self.model.local_scale
        )
        records = []
        for j, item in enumerate(traces):
            alpha, mix = fixed[j]["alpha"], fixed[j]["mix"]
            eye = eye_detail(driver["eyes"], fixed[j])
            measure = dict(
                glint_z=float(z[j]), casia_z=float((cas[j] - mu[1]) / std[1]),
                vote_js=float(max(0, pj[j])), vit_js=float(max(0, vj[j])), au=au[j],
                local=float(local[j]), presence=float(b["draft_presence"][j]),
                gap=float(1 - mix[alpha > 0].mean() / 255), eye_gap=max(e["gap"] for e in eye),
                fallback=bool(item["repair"] or item["map_fallback"]),
            )
            row = dict(proxy=item["proxy"], measure=measure)
            records.append(dict(**row, cost=rank.draft_cost(row)))
        return records

    def adapt(self, src, driver, pack, slots, workers, delta=None):
        data, matrices, labels, traces, _ = pack
        b = subset(data, slots)
        p = self.engine.proxy(b["proxy"])
        if delta is None:
            delta = self.model.residual(b, p)
        relative = self.model.relative(delta)
        if (delta[:, ~motion_mask()] != 0).any() or relative.abs().max() > 1.000001:
            raise ValueError("Invalid learned drive")
        base = motion.absolute(b["exp"], p["exp"])
        target = self.engine.decode(b, p, base + delta)
        corrected = motion.project(target, matrices[slots])
        projected = fusion.quantize(corrected)
        jobs = []
        for y, k in zip(projected, slots, strict=True):
            z = self.parser(src["src"], y)
            z[0] = labels[k][0]
            if (z[1] == 1).sum() < 64:
                z[1] = labels[k][1]
                traces[k]["repair"].append("draft_labels")
            jobs.append(workers.submit(propose.final_matte, src, y, z))
        mattes, notes = zip(*(job.result() for job in jobs), strict=True)
        final = fusion.quantize(rim.blend(corrected, cache.stack(mattes)))
        rms = relative.square().mean(1).sqrt().tolist()
        records = []
        for j, k in enumerate(slots):
            mask = mattes[j]["alpha"]
            if not np.array_equal(mask, mattes[0]["alpha"]):
                raise ValueError("Inconsistent mask")
            eye = eye_detail(driver["eyes"], mattes[j])
            records.append(dict(
                **traces[k], **notes[j], rms=rms[j], eyes=eye,
                seam=seam(src["src"], final[j], mask),
            ))
        return list(final), list(projected), [m["mix"] for m in mattes], mattes[0]["alpha"], records

    def redecode(self, src, driver, cache_entry, slot, rgb, workers):
        """Measure the rounded winner. Keep its identity, transform and first pass fixed."""
        pack, delta = cache_entry
        data, matrix, labels, traces, _ = pack
        theta = data["theta"][slot : slot + 1]
        current = fusion.pixels(torch.from_numpy(rgb[None]).cuda())
        actual = targets.local(self.net, current, theta)["action"]
        src_actions = driver["action"]
        new_delta = correction.refine(
            self.response, self.model, delta[slot : slot + 1],
            actual, src_actions["action"], src_actions["visible"],
        )
        # A parser fallback in this pass must not modify an existing candidate's trace.
        extra = (data, matrix, labels, copy.deepcopy(traces), [])
        return self.adapt(src, driver, extra, [slot], workers, new_delta)

    def assess(self, src, driver, images, projected, trace, detector, workers):
        # Preserve D+'s independent scoring pass on rounded final pixels, including
        # the second alignment computed on donor-only projections.
        partners.assess(images, projected, trace, src, self, detector, workers)
        z = bank.glint(self.glint, chips(images, src["five"])) @ driver["glint"]
        arc = standardized(z, self.bank["references"])
        vote = targets.posterior(self.vote, images, [src["box"]] * len(images))
        probs = torch.cat([driver["batch"]["vote"], vote]).cpu().numpy().astype(float)
        soft = rank.vote_error(probs)
        theta = torch.from_numpy(src["theta"]).cuda().expand(len(images), -1, -1)
        y = fusion.pixels(torch.from_numpy(np.stack(images)).cuda())
        final = targets.local(self.net, y, theta)
        local, region = signals.local_error(
            final["action"], driver["action"]["action"].expand_as(final["action"]),
            driver["action"]["visible"], self.model.local_scale,
        )
        for j, t in enumerate(trace):
            t["local"] = dict(
                g=float(driver["batch"]["g"][0]), soft_js=float(soft[j]),
                error=float(local[j]), regions={k: float(v[j]) for k, v in region.items()},
                glint=float(z[j]), glint_z=float(arc[j]), presence=float(final["presence"][j]),
                seam=t["seam"], eye_gap=max(v["gap"] for v in t["eyes"]),
            )
            t["scores"] = rank.independent_cost(t)

    @torch.no_grad()
    def run(self, src, index, mode, detector, workers):
        """Warm-model latency includes preselection, every retry and the final check."""
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        if mode == "refined" and self.response is None:
            raise ValueError("Unvalidated refinement")
        driver = self.driver(src, mode, workers)
        fast = mode in rank.STAGED
        poses = driver["shortlist"] if fast else partners.partners(index)
        size = 4 if fast else 8
        pixels, layers, masks, proposals, drafts = [], [], [], [], []
        stored = []
        alpha = None
        for i in range(0, len(poses), size):
            pack = self.drafts(src, driver, poses[i : i + size], detector, workers, fast)
            drafts.extend(pack[-1])
            slots = rank.finalists(pack[-1], 2) if fast else list(range(size))
            learned = None
            if mode == "refined":
                learned = self.model.residual(pack[0], self.engine.proxy(pack[0]["proxy"]))
                stored.append((pack, learned))
            images, projected, mixes, support, records = self.adapt(
                src, driver, pack, slots, workers, learned
            )
            if alpha is None:
                alpha = support
            if not np.array_equal(alpha, support):
                raise ValueError("Unexpected change of active area")
            pixels.extend(images)
            layers.extend(projected)
            masks.extend(mixes)
            proposals.extend(records)
            if fast:
                self.assess(src, driver, images, projected, records, detector, workers)
                if not rank.extend(records[rank.best(records, "Balanced")]):
                    break
        if not fast:
            self.assess(src, driver, pixels, layers, proposals, detector, workers)
        outside = alpha == 0
        for image in pixels:
            if not np.array_equal(image[outside], src["src"][outside]):
                raise ValueError("Outside-support edit")
        # Same is a retrospective control, bound separately at publication.
        choices = (
            {rank.STAGED[mode][0]: rank.best(proposals, "Balanced")} if fast
            else {k: rank.best(proposals, k) for k in rank.STANDARD[1:]}
        )
        torch.cuda.synchronize()
        metadata = dict(
            mode=mode, shortlist=driver["shortlist"], prior=driver["prior"],
            drafts=drafts, proposals=proposals, expanded=fast and len(drafts) > size,
            choices=choices, peak_bytes=torch.cuda.max_memory_allocated(),
            seconds=time.perf_counter() - start, attempted=len(drafts) if fast else len(proposals),
            adapted=len(proposals),
        )
        if mode == "refined":
            metadata["standard"] = {k: metadata[k] for k in ("seconds", "peak_bytes")}
            winner = choices["Balanced"]
            if rank.retry(proposals[winner]):
                batch, j = divmod(winner, size)
                images, projected, mixes, support, records = self.redecode(
                    src, driver, stored[batch], j, pixels[winner], workers
                )
                if (not np.array_equal(alpha, support)
                        or not np.array_equal(images[0][outside], src["src"][outside])):
                    raise ValueError("Refinement changed support or background")
                self.assess(src, driver, images, projected, records, detector, workers)
                pixels.extend(images)
                layers.extend(projected)
                masks.extend(mixes)
                proposals.extend(records)
            choices["Refined"] = rank.corrected(proposals, winner)
            torch.cuda.synchronize()
            metadata.update(
                seconds=time.perf_counter() - start, peak_bytes=torch.cuda.max_memory_allocated(),
                adapted=len(proposals),
            )
        return pixels, layers, masks, alpha, metadata
