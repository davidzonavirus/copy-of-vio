import torch
import os
import json
import numpy as np

from torch import nn
import PIL
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import random
import cv2
from torchvision.transforms import v2
from torchvision.tv_tensors import Image, KeyPoints
from unet import UNet

PRINT_MESSAGE_INTERVAL = 250
EPOCH_MESSAGE_INTERVAL = 20
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
EPOCHS = 10000
IMAGE_SIZE = 80


class ConeDataset(Dataset):
    def __init__(self, folder):
        super().__init__()

        y_range = torch.arange(IMAGE_SIZE)
        x_range = torch.arange(IMAGE_SIZE)
        self.grid_y, self.grid_x = torch.meshgrid(y_range, x_range, indexing="ij")
        self.grid_x = self.grid_x.unsqueeze(0)
        self.grid_y = self.grid_y.unsqueeze(0)
        self.clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(4, 4))

        self.FILE_PATH = os.path.join("../data", folder)

        with open(os.path.join(self.FILE_PATH, "_annotations.coco.json")) as f:
            self.data = json.load(f)

        image_dict = {}
        # # Roboflow is goofy
        for kps in self.data["annotations"]:
            if "keypoints" not in kps:
                continue
            x = kps["keypoints"]
            pts = torch.tensor(
                [
                    [
                        x[0],
                        x[1],
                    ],
                    [
                        x[3],
                        x[4],
                    ],
                    [
                        x[6],
                        x[7],
                    ],
                    [
                        x[9],
                        x[10],
                    ],
                    [
                        x[12],
                        x[13],
                    ],
                    [
                        x[15],
                        x[16],
                    ],
                    [
                        x[18],
                        x[19],
                    ],
                    [
                        x[21],
                        x[22],
                    ],
                ]
            )
            pts = KeyPoints(pts, canvas_size=(IMAGE_SIZE, IMAGE_SIZE))
            image_dict[kps["image_id"]] = [None, pts]

        # Note: this for loop assumes the image ids are 0-indexed without gaps, which seems to be true
        for img in self.data["images"]:
            if img["id"] not in image_dict:
                continue

            img_path = os.path.join(self.FILE_PATH, img["file_name"])


            image_dict[img["id"]][0] = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        self.images = []
        self.keypoints = []

        rot = v2.Compose(
            [
                v2.RandomPerspective(distortion_scale=0.4, p=.7),
                v2.RandomRotation(degrees=(-60, 60), expand=True),
                v2.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            ]
        )

        for img, pts in image_dict.values():
            img = self.clahe.apply(img)
            self.images.append(torch.from_numpy(img[np.newaxis, :]).float() / 255)
            self.keypoints.append(self.heatmaps(pts))

            for i in range(0, 15):
                rot_img, unflat_kps = rot(torch.from_numpy(img[np.newaxis, :]), pts)
                self.images.append(rot_img.float() / 255)
                self.keypoints.append(self.heatmaps(unflat_kps))


            

    def heatmaps(self, keypoints, sigma=3):
        mu_x = keypoints[:, 0].reshape(-1, 1, 1)
        mu_y = keypoints[:, 1].reshape(-1, 1, 1)

        return torch.exp(-((self.grid_x - mu_x) ** 2 + (self.grid_y - mu_y) ** 2) / (2 * sigma**2))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):

        return self.images[idx], self.keypoints[idx]


def get_points(heatmap):
    argmax_indices = heatmap.view(8, -1).argmax(dim=1)
    y, x = torch.unravel_index(argmax_indices, (IMAGE_SIZE, IMAGE_SIZE))

    return y, x


writer = SummaryWriter(log_dir="runs/keypoints")


def train_epoch(dl, model, loss_fn, optimizer, device, epoch):
    model.train()
    total_loss = 0.0
    for i, (X, y) in enumerate(dl):
        X = X.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        fwd = model(X)

        l = loss_fn(fwd, y)
        l.backward()
        optimizer.step()

        ll = l.item()
        total_loss += ll
        if i % PRINT_MESSAGE_INTERVAL == 0:
            current = i * dl.batch_size + len(X)
            print(f"loss: {ll}  [{current:>5d}/{len(dl.dataset):>5d}]")
    if epoch % EPOCH_MESSAGE_INTERVAL == 0:
        avg_loss = total_loss / len(dl)
        writer.add_scalar("train/loss", avg_loss, epoch)
        print(f"Avg loss: {avg_loss}")


def test_epoch(dl, model, loss_fn, device, epoch):
    model.eval()

    num_batches = len(dl)
    test_loss = 0.0

    with torch.no_grad():
        for X, y in dl:
            X = X.to(device)
            y = y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()

    test_loss /= num_batches
    writer.add_scalar("test/loss", test_loss, epoch)
    print(f"Test Avg loss: {test_loss:>8f} \n")


def random_test(model, dataset, device, epoch):
    model.eval()
    idx = random.randint(0, len(dataset) - 1)
    img, true_kps = dataset[idx]
    y_true, x_true = get_points(true_kps)

    X = img.unsqueeze(0).to(device)
    with torch.no_grad():
        heatmaps = model(X).cpu().squeeze()
        y_pred, x_pred = get_points(heatmaps)

    np_img = cv2.cvtColor(img.cpu().numpy()[0], cv2.COLOR_GRAY2BGR)

    # np_img = (img.cpu().numpy()[0] * 255).astype(np.uint8)

    for x, y in zip(x_true, y_true):
        cv2.circle(
            np_img,
            (int(x.item()), int(y.item())),
            3,
            (0, 255, 0),
            -1,
        )

    for x, y in zip(x_pred, y_pred):
        cv2.circle(
            np_img,
            (int(x.item()), int(y.item())),
            3,
            (0, 0, 255),
            -1,
        )

    combined = np.max(heatmaps.numpy(), axis=0)
    norm = cv2.normalize(combined, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colors = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    display = cv2.resize(colors, (400, 400), interpolation=cv2.INTER_LINEAR)

    cv2.imshow("heatmap pred", display)
    cv2.waitKey(1)

    combined = np.max(true_kps.numpy(), axis=0)
    norm = cv2.normalize(combined, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colors = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    display = cv2.resize(colors, (400, 400), interpolation=cv2.INTER_LINEAR)

    cv2.imshow("heatmap true", display)
    cv2.waitKey(1)

    cv2.imwrite(f"test_out/epoch{epoch}.png", np_img)
    np_img = cv2.resize(np_img, (400, 400), interpolation=cv2.INTER_LINEAR)
    cv2.imshow("keypoints", np_img)
    cv2.waitKey(1)


SAVE_FILE_HEADER = os.path.join("../saves/run4", "test_run")
LOAD_FILE = None

train = ConeDataset("train")
train_dl = DataLoader(train, batch_size=BATCH_SIZE, shuffle=True)
test = ConeDataset("test")
test_dl = DataLoader(test, batch_size=BATCH_SIZE, shuffle=False)

device = torch.device("mps")
print(f"Device: {device}")


if __name__ == "__main__":
    from torchsummary import summary

    model = UNet(1, 8).to(device)

    print(summary(model, (1, 80, 80)))
    loss = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    if LOAD_FILE is not None:
        print(f"Loading from: {LOAD_FILE}")
        model.load_state_dict(torch.load(LOAD_FILE, map_location=device))

    epochs = EPOCHS
    for i in range(epochs):
        if i % EPOCH_MESSAGE_INTERVAL == 0:
            print(f"Epoch {i+1}/{epochs}")
        train_epoch(train_dl, model, loss, optimizer, device, i)
        test_epoch(test_dl, model, loss, device, i)
        random_test(model, test, device, i)

        if i % 10 == 0:
            save_path = SAVE_FILE_HEADER + f"_epoch_{i}.pth"
            torch.save(model.state_dict(), save_path)
            print(f"Saved model to {save_path}")

    writer.close()
