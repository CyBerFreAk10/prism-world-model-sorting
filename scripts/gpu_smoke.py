"""Real GPU smoke test: conv2d forward+backward and a 4096x4096 matmul on CUDA, checked against CPU."""
import sys
import time

import torch

print(f"torch {torch.__version__}  built for CUDA {torch.version.cuda}  cudnn {torch.backends.cudnn.version()}")
assert torch.cuda.is_available(), "CUDA not available"
dev = torch.device("cuda")
print("device:", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
torch.manual_seed(0)
ok = True

# 1) conv2d + backward (exercises cuDNN), compared with CPU
x = torch.randn(8, 3, 224, 224)
conv = torch.nn.Conv2d(3, 64, 7, stride=2, padding=3)
for d in ("cpu", "cuda"):
    c = conv.to(d)
    xi = x.to(d).detach().clone().requires_grad_(True)
    c.zero_grad()
    y = torch.relu(c(xi)).mean()
    y.backward()
    if d == "cpu":
        ref = (y.item(), c.weight.grad.clone(), xi.grad.clone())
    else:
        torch.cuda.synchronize()
        e_w = (c.weight.grad.cpu() - ref[1]).abs().max().item()
        e_x = (xi.grad.cpu() - ref[2]).abs().max().item()
        print(f"conv2d fwd {y.item():.6f} vs cpu {ref[0]:.6f}; max |dW| diff {e_w:.2e}, max |dX| diff {e_x:.2e}")
        ok &= abs(y.item() - ref[0]) < 1e-4 and e_w < 1e-3 and e_x < 1e-5

# 2) 4096x4096 matmul (fp32 with TF32 disabled for exact comparison, then timing)
torch.backends.cuda.matmul.allow_tf32 = False
a, b = torch.randn(4096, 4096), torch.randn(4096, 4096)
ref = a[:256] @ b
ga, gb = a.to(dev), b.to(dev)
c = ga @ gb
torch.cuda.synchronize()
rel = ((c[:256].cpu() - ref).norm() / ref.norm()).item()
t = time.time()
for _ in range(10):
    c = ga @ gb
torch.cuda.synchronize()
dt = (time.time() - t) / 10
print(f"matmul 4096^2: rel err vs cpu {rel:.2e}, {dt*1000:.1f} ms/iter, {2*4096**3/dt/1e12:.2f} TFLOP/s fp32")
ok &= rel < 1e-5

# 3) small training step with AMP (what ACT training will use)
model = torch.nn.Sequential(torch.nn.Conv2d(3, 32, 3), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(1),
                            torch.nn.Flatten(), torch.nn.Linear(32, 6)).to(dev)
opt = torch.optim.AdamW(model.parameters(), 1e-3)
for _ in range(20):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(torch.randn(16, 3, 224, 224, device=dev)).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
torch.cuda.synchronize()
print(f"AMP bf16 train loop OK, loss {loss.item():.4f}; peak mem {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")
ok &= bool(torch.isfinite(loss))

print("GPU SMOKE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
