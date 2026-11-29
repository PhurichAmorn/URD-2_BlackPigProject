"""Export Depth Pro 2 for DooMoo (onnxruntime). Needs: pip install git+https://github.com/apple-aiml-research/ml-depth-pro-2 onnx onnxruntime onnxscript
Export Depth Pro 2 (image mode, no FOV head) to ONNX at a fixed portrait size.
usage: python export_depth_pro_2.py s|b H W  -> depthpro2-{s}_{H}x{W}.onnx
Output: focal-normalized inverse depth (1,1,H,W). Metric depth = f_px / (W * inv).
"""
import sys, time
import numpy as np, torch
import depth_pro_2 as dp

size, H, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
model, _ = dp.create_model_and_transforms(f"depthpro2-{size}", device="cpu", precision=torch.float32)
model.fov = None  # app always has EXIF focal


class Net(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):  # x: (1,3,H,W) ImageNet-normalized
        return self.m(x)


net = Net(model).eval()
x = torch.randn(1, 3, H, W)
out = f"depthpro2-{size}_{H}x{W}.onnx"
with torch.no_grad():
    ref = net(x)
    torch.onnx.export(net, (x,), out, input_names=["input"], output_names=["inverse_depth"],
                      opset_version=17, dynamo=False)

import onnxruntime as ort
so = ort.SessionOptions()
for threads in (4,):
    so.intra_op_num_threads = threads
    s = ort.InferenceSession(out, so, providers=["CPUExecutionProvider"])
    y = s.run(None, {"input": x.numpy()})[0]
    ts = []
    for _ in range(3):
        t = time.perf_counter(); s.run(None, {"input": x.numpy()}); ts.append(time.perf_counter() - t)
    print(out, "maxrel", float(np.abs(y - ref.numpy()).max() / np.abs(ref.numpy()).max()),
          f"cpu{threads}t {np.median(ts):.2f}s")
