"""
Find a person's joints in 3D in every frame of a video, for `bake.py`.

    python3 scripts/video_reference/pose.py CLIP.mp4 JOINTS.npz --model nlf_l_multi_0.3.2.torchscript \
        --person X Y SIDE [--check sheet.jpg]

`--person` is the square around the person in the first frame: its middle and its side (pixels).
From then on the person is followed. Each frame is looked at from three sides of upright, with the
picture turned so that the trunk stands: models are at their worst on somebody upside down, and how
far the three answers are apart says how far to trust them. The camera may turn: what it did is read
from the background.

Needs torch 2.8 (TorchScript is gone from the newest versions), torchvision, opencv and numpy. Runs
on the processor, at about 1.2 seconds per frame on four cores. Model: NLF by Istvan Sarandi and
Gerard Pons-Moll, whose weights are for noncommercial research use. See
.agents/skills/video-to-motion-reference/SKILL.md for where to get it and what to look out for.
"""

import argparse, time
import cv2, numpy as np
import torch, torchvision  # noqa: F401  (the model uses torchvision's operators)

# The 24 joints of the model's body, then the points `landmarks` picks. (`bake.py` has their names.)
NECK, L_WRIST = 12, 20
TURNS = (-30, 0, 30)
UNSURE = 0.22


def landmarks(c):
    """Nose, ears, heels and big toes, from the model's own points in its rest pose (+X left, +Y up, +Z ahead)."""
    v, j = c[:-24], c[-24:]
    head = v[(v[:, 1] > j[15, 1] - 0.02) & (v[:, 0].abs() < 0.12)]
    middle = head[head[:, 0].abs() < 0.03]
    out = [middle[middle[:, 2].argmax()], head[head[:, 0].argmax()], head[head[:, 0].argmin()]]
    for ankle in (7, 8):
        f = v[(v[:, 1] < j[ankle, 1]) & ((v[:, 0] - j[ankle, 0]).abs() < 0.08)]
        out.append(f[f[:, 2].argmin()])
    for foot in (10, 11):
        f = v[(v[:, 1] < j[foot, 1] + 0.03) & ((v[:, 0] - j[foot, 0]).abs() < 0.08)]
        out.append(f[f[:, 2].argmax()])
    return torch.stack(out)


class Model:
    def __init__(self, path):
        m = torch.jit.load(path, map_location="cpu").eval()
        # (Half precision gives nonsense on a processor, and the file's own person finder needs a graphics card.)
        self.net = m.crop_model.float()
        self.size = self.net.input_resolution
        c = m.cano_all["smpl"].float()
        points = torch.cat([c[-24:], landmarks(c)])
        self.rest = points.numpy()
        with torch.inference_mode():
            self.weights = {k: v.float() for k, v in self.net.get_weights_for_canonical_points(points).items()}

    def cut(self, image, K, box, turn):
        """The square `box`, seen by a camera that looks at its middle and is turned by `turn` degrees."""
        x, y, side = box
        z = np.linalg.inv(K) @ [x, y, 1.0]
        z /= np.linalg.norm(z)
        right = np.cross([0, 1, 0], z)
        right /= np.linalg.norm(right)
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.stack([right, np.cross(z, right), z])
        k, half = self.size / side, self.size / 2
        K2 = np.array([[K[0, 0] * k, 0, half], [0, K[1, 1] * k, half], [0, 0, 1.0]])
        if k < 0.6:
            image = cv2.GaussianBlur(image, (0, 0), 0.45 / k)
        return cv2.warpPerspective(image, K2 @ R @ np.linalg.inv(K), (self.size, self.size)), K2, R

    def joints(self, image, K, box, turns):
        """Joints (mm, camera axes) and how unsure the model is, for each turn."""
        cuts, Ks, Rs = zip(*[self.cut(image, K, box, a) for a in turns])
        x = torch.from_numpy(np.stack(cuts).astype(np.float32) / 255).permute(0, 3, 1, 2)
        with torch.inference_mode():
            p, unsure = self.net.predict_multi_same_weights(
                x, torch.from_numpy(np.stack(Ks).astype(np.float32)), self.weights, torch.zeros(len(turns), dtype=torch.bool)
            )
        return np.stack([a @ R for a, R in zip(p.numpy().astype(float), Rs)]), unsure.numpy()


def agree(p, unsure):
    """One answer out of several: the surer and the closer to the others, the more it counts."""
    off = np.linalg.norm(p - np.median(p, 0), axis=-1)
    w = np.exp(-((off / 80) ** 2)) / np.maximum(unsure, 0.02) ** 2 + 1e-9
    return (p * w[..., None]).sum(0) / w.sum(0)[:, None]


def project(K, p):
    q = p @ K.T
    return q[:, :2] / q[:, 2:]


def follow(model, frames, K, box, log=print):
    box, turn, speed = np.array(box, float), 0.0, np.zeros(2)
    out = dict(joints=[], raw=[], unc=[], boxes=[])
    for i, image in enumerate(frames):
        p, u = model.joints(image, K, box, [turn + a for a in TURNS])
        if u.mean() > UNSURE:
            # The trunk may have turned further than expected: look from all sides.
            p2, u2 = model.joints(image, K, box, [turn + a for a in range(60, 301, 60)])
            p, u = np.concatenate([p, p2]), np.concatenate([u, u2])
        best = np.argsort(u.mean(1))[:3]
        p, u = p[best], u[best]
        joints = agree(p, u)
        for k, v in zip(out, (joints, p, u, box.copy())):
            out[k].append(v)
        at = project(K, joints)
        low, high = at.min(0), at.max(0)
        middle, side = (low + high) / 2, 1.35 * (high - low).max()
        speed = 0.5 * speed + 0.5 * (middle - box[:2]) if i else speed
        box = np.array([*(middle + speed), max(side, 0.6 * box[2] + 0.4 * side)])
        trunk = at[NECK] - at[0]
        if np.linalg.norm(trunk) > 0.03 * box[2]:
            turn = -np.degrees(np.arctan2(trunk[0], -trunk[1]))
        if i % 20 == 0:
            log(f"frame {i} of {len(frames)}: unsure {u.mean():.2f}, trunk {-turn:.0f} deg", flush=True)
    return {k: np.array(v) for k, v in out.items()}


def camera(frames, K, boxes):
    """How the camera is turned in each frame, as axes of the first one, from what stands still behind the person."""
    out, last = [np.eye(3)], None
    for i in range(1, len(frames)):
        a, b = (cv2.cvtColor(frames[k], cv2.COLOR_RGB2GRAY) for k in (i - 1, i))
        mask = np.full(a.shape, 255, np.uint8)
        x, y, s = boxes[i - 1]
        cv2.rectangle(mask, (int(x - 0.45 * s), int(y - 0.5 * s)), (int(x + 0.45 * s), int(y + 0.5 * s)), 0, -1)
        p = cv2.goodFeaturesToTrack(a, 800, 0.01, 8, mask=mask)
        R = np.eye(3)
        if p is not None and len(p) >= 30:
            q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, winSize=(31, 31), maxLevel=4)
            ok = ok.ravel() == 1
            H, _ = cv2.findHomography(p[ok], q[ok], cv2.RANSAC, 1.5)
            if H is not None:
                M = np.linalg.inv(K) @ H @ K
                U, _, V = np.linalg.svd(M / np.cbrt(np.linalg.det(M)))
                R = U @ V
        out.append(out[-1] @ R.T)
    return np.array(out)


def read(path):
    video, frames, times = cv2.VideoCapture(path), [], []
    while True:
        t = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
        ok, f = video.read()
        if not ok:
            break
        frames.append(f[:, :, ::-1].copy())
        times.append(t)
    if len(frames) < 10:
        raise SystemExit(f"{path}: can't read it as a video")
    times = np.array(times)
    if (np.diff(times) <= 0).any():
        times = np.arange(len(frames)) / video.get(cv2.CAP_PROP_FPS)
    return frames, times - times[0]


def sheet(path, frames, d, count=18):
    """Sixteen or so moments with the joints drawn on: the left side green, the right side red."""
    bones = [(0, 12), (12, 15), (15, 24)] + [(a + s, b + s) for s in (0, 1) for a, b in ((1, 4), (4, 7), (7, 10), (16, 18), (18, 20), (20, 22))]
    cells = []
    for i in np.linspace(0, len(frames) - 1, count).astype(int):
        im, at = frames[i].copy(), project(d["K"], d["joints"][i])
        x, y, s = d["boxes"][i]
        for a, b in bones:
            col = (255, 220, 60) if a in (0, 12, 15) else (60, 220, 60) if (a in (1, 4, 7, 16, 18, 20)) else (240, 60, 60)
            cv2.line(im, tuple(int(v) for v in at[a]), tuple(int(v) for v in at[b]), col, max(2, int(s / 130)), cv2.LINE_AA)
        M = np.float32([[300 / s, 0, 150 - x * 300 / s], [0, 300 / s, 150 - y * 300 / s]])
        cell = cv2.warpAffine(im, M, (300, 300), flags=cv2.INTER_AREA)
        cv2.putText(cell, f"{d['times'][i]:.2f} s", (6, 20), 0, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cells.append(cell)
    rows = [np.hstack(cells[k : k + 6]) for k in range(0, count, 6)]
    cv2.imwrite(path, np.vstack(rows)[:, :, ::-1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("out")
    p.add_argument("--model", required=True)
    p.add_argument("--person", type=float, nargs=3, metavar=("X", "Y", "SIDE"), required=True)
    p.add_argument("--cut", type=float, nargs=2, default=(0, 1e9), help="part of the clip to use (s)")
    p.add_argument("--fov", type=float, default=55, help="how wide the camera sees along the picture's longer side (deg)")
    p.add_argument("--check", help="write a picture with the joints drawn on the frames")
    args = p.parse_args()
    frames, times = read(args.video)
    keep = [i for i, t in enumerate(times) if args.cut[0] <= t <= args.cut[1]]
    frames, times = [frames[i] for i in keep], times[keep] - times[keep[0]]
    h, w = frames[0].shape[:2]
    f = max(h, w) / 2 / np.tan(np.radians(args.fov / 2))
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    start, model = time.time(), Model(args.model)
    d = follow(model, frames, K, args.person)
    d.update(times=times, K=K, rest=model.rest, camera=camera(frames, K, d["boxes"]))
    np.savez_compressed(args.out, **d)
    if args.check:
        sheet(args.check, frames, d)
    turned = np.degrees(np.arccos(np.clip((np.trace(d["camera"][-1]) - 1) / 2, -1, 1)))
    print(f"{len(frames)} frames in {time.time() - start:.0f} s; unsure {d['unc'].mean():.2f}, at worst {d['unc'].mean((1, 2)).max():.2f}; the camera turned {turned:.0f} deg")


if __name__ == "__main__":
    main()
