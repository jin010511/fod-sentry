import resource
import torch
import torchvision
from torchvision.models.detection import ssdlite320_mobilenet_v3_large

torch.set_num_threads(3)
m = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=6)
m.train()
opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)
imgs = [torch.rand(3, 320, 320) for _ in range(8)]
targets = [{"boxes": torch.tensor([[10.0, 10.0, 80.0, 80.0]]), "labels": torch.tensor([1])} for _ in range(8)]
for i in range(5):
    loss = sum(l for l in m(imgs, targets).values())
    opt.zero_grad()
    loss.backward()
    opt.step()
    print(i, round(float(loss), 3), "peakRSS", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), "MB", flush=True)
