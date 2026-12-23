import os, numpy as np, torch

MODEL_ID = "kaiko-ai/midnight"


def orientations(x):
    """Identity, horizontal flip, vertical flip and transpose of a batch in NCHW layout."""
    return [x, x.flip(3), x.flip(2), x.transpose(2, 3)]


class Encoder:
    """Frozen Midnight-12k encoder; returns [CLS] concatenated with the mean patch token (3072-d)."""
    def __init__(self, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if os.environ.get("LHCNET_DEBUG"):          # tiny random network for quick tests
            torch.manual_seed(0)
            self.m = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 7, 4), torch.nn.ReLU(), torch.nn.AdaptiveAvgPool2d(2), torch.nn.Flatten())
            self.f = self.m
        else:
            from transformers import AutoModel
            self.m = AutoModel.from_pretrained(MODEL_ID)
            def f(x):
                h = self.m(pixel_values=x).last_hidden_state
                return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)
            self.f = f
        self.m.eval().to(self.dev)

    @torch.no_grad()
    def __call__(self, images, batch=32):
        """images: uint8 array N x 224 x 224 x 3 -> float16 array N x 4 x D."""
        out = None
        for i in range(0, len(images), batch):
            x = torch.from_numpy(np.array(images[i:i + batch])).to(self.dev)
            x = x.permute(0, 3, 1, 2).float().div(255).sub(0.5).div(0.5)
            with torch.autocast(self.dev, torch.float16, enabled=self.dev == "cuda"):
                v = torch.stack([self.f(z).float() for z in orientations(x)], 1).cpu().numpy()
            if out is None:
                out = np.zeros((len(images), 4, v.shape[-1]), "float16")
            out[i:i + len(v)] = v
        return out
