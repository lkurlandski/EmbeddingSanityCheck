"""
Profile a minimalistic training loop.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch
from torch import nn
from torch import Tensor
from torch.profiler import profile
from torch.profiler import ProfilerActivity
from tqdm import tqdm


parser = ArgumentParser()
parser.add_argument("outdir", type=Path, default=Path("./tmp"))
parser.add_argument("--tqdm", action="store_true")
parser.add_argument("--verbose", action="store_true")
args = parser.parse_args()

outdir = Path(args.outdir)
outdir.mkdir(exist_ok=True)


UNIFORM = False


V = 256      # vocabulary size
E = 8        # embedding dimension
B = 8        # batch size
M = 1024     # number of samples
T = 2**20    # sequence length
N = M // B   # number of iterations


if args.verbose:
    print(f"{V=}")
    print(f"{E=}")
    print(f"{B=}")
    print(f"{M=}")
    print(f"{T=}")
    print(f"{N=}")


if not torch.cuda.is_available():
    raise RuntimeError("cuda not available.")
device = torch.device("cuda")


dist: dict[str, int] = json.loads(Path("./distribution.json").read_text())
total = sum(dist.values())
_weight = [dist[str(i)] / total for i in range(256)] + [0.0 for _ in range(V - 256)]
weight = torch.tensor(_weight, dtype=torch.float64, device=device)


class ToyModel(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.embd = nn.Embedding(V, E)
        self.head = nn.Linear(E, 2)

    def forward(self, x: Tensor) -> Tensor:
        z: Tensor
        z = self.embd(x)
        z = z.mean(dim=1)
        z = self.head(z)
        return z


model = ToyModel().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters())


with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], acc_events=True) as prof:
    for i in tqdm(range(N), total=N, ascii=True, leave=False, disable=not args.tqdm):
        if UNIFORM:
            x = torch.randint(0, V, (B, T), dtype=torch.int64, device=device)
        else:
            x = torch.multinomial(weight, B * T, replacement=True).view(B, T).to(torch.int64)
        y = (torch.mean(x.float(), dim=1) > (V / 2)).to(torch.int64)
        z = model(x)
        loss: Tensor = loss_fn(z, y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        prof.step()


averages = prof.key_averages()

for event in averages:
    if event.key == "aten::embedding":
        event_forw = event
        break
else:
    raise RuntimeError("No events named 'aten::embedding'")

for event in averages:
    if event.key == "aten::embedding_backward":
        event_back = event
        break
else:
    raise RuntimeError("No events named 'aten::embedding_backward'")

# These are already in microseconds, so we can just round them.
data = {
    "forw-cpu": round(event_forw.cpu_time),
    "forw-gpu": round(event_forw.device_time),
    "back-cpu": round(event_back.cpu_time),
    "back-gpu": round(event_back.device_time),
}
datastr = json.dumps(data)
print(datastr)
(outdir / "report.json").write_text(datastr)

if args.verbose:
    tab = averages.table(sort_by="cuda_time_total", row_limit=10)
    print(f"Top Usage:\n{tab}")
tab = averages.table(sort_by="cuda_time_total", row_limit=-1)
(outdir / "table.txt").write_text(tab)
