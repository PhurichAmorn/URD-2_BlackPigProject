"""Accuracy + CPU time of exported ONNX depth models on the 11 labelled images (EXIF focal).
usage: python eval_onnx.py model.onnx [threads]
Mirrors what the app will do: resize to model input (portrait; landscape images rotated),
metric depth = f_px_scaled / (W_in * inv_depth), median inside target box.
"""
import sys, time, re, ast, statistics as st
import numpy as np, onnxruntime as ort
from PIL import Image
import depth_pro_2 as dp

R = "/Users/phurich/Documents/CMKL/Fall_2025/URD2/"
src = open(__file__.replace("eval_depth_pro_2_onnx.py", "eval_depth_pro_2.py")).read()
TESTS = ast.literal_eval(re.search(r"TESTS = (\[.*?\n\])", src, re.S).group(1))
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)

path = sys.argv[1]
so = ort.SessionOptions(); so.intra_op_num_threads = int(sys.argv[2]) if len(sys.argv) > 2 else 4
s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
_, _, H, W = s.get_inputs()[0].shape
errs, ts = [], []
for p, gt, div, box in TESTS:
    img, f = dp.load_rgb(R + p)
    h0, w0 = img.shape[:2]
    rot = w0 > h0
    if rot:  # model is portrait: rotate landscape 90°, rotate depth back after
        img = np.rot90(img, 1).copy()
    hi, wi = img.shape[:2]
    k = W / wi  # same aspect (4:3) so k == H / hi
    x = (np.asarray(Image.fromarray(img).resize((W, H), Image.BILINEAR), np.float32) / 255 - MEAN) / STD
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    t = time.perf_counter(); inv = s.run(None, {"input": x})[0][0, 0]; ts.append(time.perf_counter() - t)
    d = (f * k) / (W * inv)
    if rot:
        d = np.rot90(d, -1)
    sy, sx = d.shape[0] / (h0 / div), d.shape[1] / (w0 / div)
    x0, y0, x1, y1 = box
    pred = float(np.median(d[int(y0 * sy):max(int(y1 * sy), int(y0 * sy) + 1), int(x0 * sx):max(int(x1 * sx), int(x0 * sx) + 1)]))
    errs.append((p.rsplit("/", 1)[1], gt, pred))
ae = [abs(p - g) for _, g, p in errs]
pig = [abs(p - g) for n, g, p in errs if n.startswith("height")]
print(f"{path.split('/')[-1]:32s} MAE {st.mean(ae)*100:5.1f}cm  realpig {st.mean(pig)*100:5.1f}cm  <15cm {sum(a<.15 for a in ae)}/{len(ae)}  "
      f"bias {st.mean([p-g for _,g,p in errs])*100:+5.1f}cm  t {st.median(ts):.2f}s")
for n, g, p in errs:
    print(f"   {n:28s} gt {g:.3f} pred {p:.3f}")
