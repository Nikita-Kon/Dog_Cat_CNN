import torch
from torchvision import transforms
from PIL import Image
from main_model import CNN
import matplotlib.pyplot as plt
from pathlib import Path
import random

model = CNN()
model.load_state_dict(torch.load(r'model/best.pth', map_location='cpu', weights_only=True))
model.eval()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])
all_images = list(Path('data/test1').glob('*.jpg'))
image_paths = random.sample(all_images, 20)

# load all 10 into one batch tensor
imgs_pil    = [Image.open(p).convert('RGB') for p in image_paths]
batch       = torch.stack([transform(img) for img in imgs_pil])

with torch.no_grad():
    probs = torch.softmax(model(batch), dim=1)

fig, axes = plt.subplots(4, 5, figsize=(15, 6))
for i, ax in enumerate(axes.flat):
    label = 'cat' if probs[i, 0] > probs[i, 1] else 'dog'
    conf  = probs[i].max().item()

    ax.imshow(imgs_pil[i])
    ax.axis('off')
    ax.set_title(f'{label} {conf:.0%}', fontsize=10)

plt.tight_layout()
plt.show()



