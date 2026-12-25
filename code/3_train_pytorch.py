"""Trains the classifiers on the features of CNN14 and the Audio Spectrogram Transformer (AST).

usage: python code/3_train_pytorch.py [--split disjoint|official]
Run with --help for the other options. Finished runs are skipped, so an interrupted job can be started again.
"""
import os
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import resample_poly
from torchlibrosa.stft import LogmelFilterBank, Spectrogram
from transformers import ASTFeatureExtractor, ASTModel

import common as C

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ON_GPU = DEVICE.type == "cuda"
CNN14_URL = "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
AST_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
AST_S = 10.24


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(c_out), nn.BatchNorm2d(c_out)

    def forward(self, x, pool):
        x = F.relu_(self.bn2(self.conv2(F.relu_(self.bn1(self.conv1(x))))))
        return F.avg_pool2d(x, kernel_size=pool)


class Cnn14(nn.Module):
    """CNN14 of Kong et al. (2020) without its output layer. It takes audio at 32 kHz and returns 2,048 values."""

    def __init__(self):
        super().__init__()
        self.spectrogram_extractor = Spectrogram(n_fft=1024, hop_length=320, win_length=1024, window="hann",
                                                 center=True, pad_mode="reflect", freeze_parameters=True)
        self.logmel_extractor = LogmelFilterBank(sr=32000, n_fft=1024, n_mels=64, fmin=50, fmax=14000, ref=1.0,
                                                 amin=1e-10, top_db=None, freeze_parameters=True)
        self.bn0 = nn.BatchNorm2d(64)
        channels = [1, 64, 128, 256, 512, 1024, 2048]
        for i in range(6):
            setattr(self, f"conv_block{i + 1}", ConvBlock(channels[i], channels[i + 1]))
        self.fc1 = nn.Linear(2048, 2048)

    def forward(self, wav):
        with torch.autocast(device_type=wav.device.type, enabled=False):
            x = self.logmel_extractor(self.spectrogram_extractor(wav.float()))
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i in range(6):
            x = getattr(self, f"conv_block{i + 1}")(x, (2, 2) if i < 5 else (1, 1))
        x = torch.mean(x, dim=3)
        return F.relu_(self.fc1(torch.max(x, dim=2)[0] + torch.mean(x, dim=2)))


def load_cnn14(folder):
    path = os.path.join(folder, "Cnn14_mAP=0.431.pth")
    if not os.path.exists(path):
        print("Downloading CNN14 (about 330 MB)", flush=True)
        urllib.request.urlretrieve(CNN14_URL, path + ".part")
        os.replace(path + ".part", path)
    model = Cnn14()
    weights = torch.load(path, map_location="cpu", weights_only=False)["model"]
    missing, _ = model.load_state_dict(weights, strict=False)
    missing = [k for k in missing if "extractor" not in k]
    if missing:
        raise RuntimeError(f"Weights missing from the CNN14 file: {missing}")
    return model


def load_ast():
    return ASTFeatureExtractor.from_pretrained(AST_NAME), ASTModel.from_pretrained(AST_NAME)


def make_extractor(folder):
    cnn14 = load_cnn14(folder).to(DEVICE).eval()
    to_input, ast = load_ast()
    ast = ast.to(DEVICE).eval()
    if ON_GPU:
        ast = ast.half()

    @torch.no_grad()
    def extract(segments):
        x = np.stack([C.fix_length(s, int(C.INPUT_S * C.SR)) for s in segments])
        x = torch.from_numpy(resample_poly(x, 2, 1, axis=-1).astype(np.float32)).to(DEVICE)
        with torch.autocast(device_type=DEVICE.type, enabled=ON_GPU):
            cnn14_features = cnn14(x).float().cpu().numpy()
        ast_features = []
        for i in range(0, len(segments), 32):
            batch = [C.fix_length(s, int(AST_S * C.SR)) for s in segments[i:i + 32]]
            v = to_input(batch, sampling_rate=C.SR, return_tensors="pt")["input_values"].to(DEVICE)
            o = ast(input_values=v.half() if ON_GPU else v)
            ast_features.append(torch.cat([o.pooler_output, o.last_hidden_state[:, 2:].mean(1)], 1).float().cpu().numpy())
        return {"cnn14": cnn14_features, "ast": np.concatenate(ast_features)}
    return extract


def build_classifier(size):
    return nn.Sequential(nn.Linear(size, 128), nn.ReLU(), nn.BatchNorm1d(128), nn.Dropout(0.4),
                         nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 4))


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.softmax(model(torch.from_numpy(x).float().to(DEVICE)), 1).cpu().numpy()


def train(x, y, x_val, y_val, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_classifier(x.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=C.LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=C.LR_PATIENCE, min_lr=1e-6)
    weights = torch.tensor(C.class_weights(y), dtype=torch.float32, device=DEVICE)
    x_t, y_t = torch.from_numpy(x).float().to(DEVICE), torch.from_numpy(y).long().to(DEVICE)
    xv_t, yv_t = torch.from_numpy(x_val).float().to(DEVICE), torch.from_numpy(y_val).long().to(DEVICE)
    best, best_weights, wait = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        order = torch.from_numpy(rng.permutation(len(y))).to(DEVICE)
        for i in range(0, len(order), C.BATCH):
            b = order[i:i + C.BATCH]
            if len(b) < 2:
                continue
            loss = F.cross_entropy(model(x_t[b]), y_t[b], weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            output = model(xv_t)
            schedule.step(F.cross_entropy(output, yv_t).item())
        score = C.icbhi_score(y_val, torch.softmax(output, 1).cpu().numpy())
        if score > best + 1e-4:
            best, wait = score, 0
            best_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= C.PATIENCE:
                break
    model.load_state_dict(best_weights)
    return model, best


def main():
    args = C.arguments(__doc__)
    study = C.Study(args)
    get, training = study.features(["cnn14", "ast"], make_extractor(args.out))
    for kind, seed in study.runs():
        path = study.prediction_file("pytorch", kind, seed)
        if os.path.exists(path):
            continue
        tr, va = study.index(kind, "train"), study.index(kind, "val")
        y, y_val = np.concatenate([study.y[tr]] * (1 + study.copies)), study.y[va]
        out, scores = {}, {}
        for m in ("cnn14", "ast"):
            model, scores[m] = train(training(m, tr), y, get(m, va), y_val, seed, 2 if args.quick else C.EPOCHS_CLASSIFIER)
            for name, index, running in study.prediction_sets():
                out[f"{m}|{name}"] = predict(model, get(m, index, running))
        np.savez_compressed(path, **out)
        print(f"trained on {kind}, seed {seed}, validation scores", {k: round(float(v), 3) for k, v in scores.items()}, flush=True)


if __name__ == "__main__":
    main()
