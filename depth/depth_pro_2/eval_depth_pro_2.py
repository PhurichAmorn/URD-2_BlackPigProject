"""Eval Depth Pro v1 / v2 camera-to-target distance vs filename ground truth, EXIF focal only.
usage: python eval_depth.py v1|v2-s|v2-l [native]
prints CSV: model,device,image,camera,gt,pred,f_px,sec_median
"""
import sys, time
import numpy as np, torch
from PIL import Image

R = "/Users/phurich/Documents/CMKL/Fall_2025/URD2/"
# (path, gt_m, thumbnail divisor, box in upright thumbnail coords x0,y0,x1,y1)
TESTS = [
    ("images/height0.698m.jpg", 0.698, 8, (170, 260, 200, 320)),  # real pig back
    ("images/height0.838m.jpg", 0.838, 8, (130, 230, 190, 300)),  # real pig back
    ("images/pigDemo0.75m.jpg", 0.75, 8, (170, 215, 210, 260)),   # plush pig
    ("images/pigDemo1.43m.jpg", 1.43, 8, (182, 176, 208, 210)),   # plush pig
    ("images/mouse0.64m.jpg", 0.64, 8, (162, 270, 190, 312)),     # mouse
    ("images/0.758cm.jpg", 0.758, 8, (205, 162, 245, 205)),       # bottle
    ("images/0.906cm.jpg", 0.906, 8, (140, 198, 178, 238)),       # bottle
    ("images/mouse0.64mstraight.jpg", 0.64, 12, (116, 150, 134, 183)),          # Xiaomi mouse
    ("images/keyboard60cm.png", 0.60, 12, (150, 188, 310, 235)),                # iPhone 16 keyboard
    ("images/mouse30cm-verticle.jpeg", 0.30, 12, (130, 225, 190, 345)),         # iPhone 16 mouse
    ("depth-models/depth-pro/ml-depth-pro/data/mouse60cm-horizon.jpeg", 0.60, 12, (197, 108, 252, 140)),  # iPhone 16 mouse
]

which = sys.argv[1]
native = "native" in sys.argv
dev = torch.device("cpu" if "cpu" in sys.argv else "mps")
sync = torch.mps.synchronize if dev.type == "mps" else (lambda: None)
if which == "v1":
    import depth_pro as dp
    cfg = dp.depth_pro.DEFAULT_MONODEPTH_CONFIG_DICT
    cfg.checkpoint_uri = R + "depth-models/depth-pro/checkpoints/depth_pro.pt"
    model, transform = dp.create_model_and_transforms(config=cfg, device=dev)
else:
    import depth_pro_2 as dp
    model, transform = dp.create_model_and_transforms("depthpro2-" + which.split("-")[1], device=dev)
model.eval()
runs = 1 if "cpu" in sys.argv else 3

for path, gt, div, box in TESTS:
    exif = Image.open(R + path).getexif()
    cam = f"{exif.get(271)} {exif.get(272)}"
    r = dp.load_rgb(R + path)  # v1: (img, icc, f_px); v2: (img, f_px). Both apply EXIF orientation.
    image, f = r[0], r[-1]
    assert f is not None, f"no EXIF focal in {path}"
    h, w = image.shape[:2]
    if which != "v1" and not native:  # v1 resizes to 1536 internally; match it
        k = 1536 / max(h, w)
        image = np.array(Image.fromarray(image).resize((round(w * k), round(h * k)), Image.LANCZOS))
        f *= k
    x = transform(image).to(dev)
    ft = torch.tensor(float(f), device=dev)
    with torch.no_grad():
        model.infer(x, f_px=ft); sync()  # warmup
        ts = []
        for _ in range(runs):
            t = time.perf_counter(); out = model.infer(x, f_px=ft); sync(); ts.append(time.perf_counter() - t)
    d = out["depth"].squeeze().float().cpu().numpy()
    sy, sx = d.shape[0] / (h / div), d.shape[1] / (w / div)
    x0, y0, x1, y1 = box
    pred = float(np.median(d[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)]))
    assert np.isfinite(pred), path
    tag = which + ("@native" if native else "")
    print(f"{tag},{dev.type},{path.rsplit('/',1)[1]},{cam},{gt},{pred:.4f},{f:.1f},{np.median(ts):.3f}", flush=True)
