import torch
from torchvision import transforms
from PIL import Image
from generator import Generator
import argparse
import os


def load_generator(checkpoint_path, device='cpu'):
    gen = Generator(style_dim=512).to(device)

    if not os.path.exists(checkpoint_path):
        print(f"Error: {checkpoint_path} not found.")
        return gen

    state_dict = torch.load(checkpoint_path, map_location=device)

    if 'generator' in state_dict:
        gen.load_state_dict(state_dict['generator'])
    else:
        gen.load_state_dict(state_dict)

    gen.eval()
    return gen


def process_image(img_path, device='cpu'):
    img = Image.open(img_path).convert("RGB")
    orig_size = img.size

    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
    ])

    x = transform(img).unsqueeze(0).to(device)
    return x, orig_size


def save_image(tensor, output_path, orig_size):
    tensor = (tensor.squeeze(0) + 1) / 2
    tensor = torch.clamp(tensor, 0, 1)

    img = transforms.ToPILImage()(tensor.cpu())

    img = img.resize(orig_size, Image.LANCZOS)
    img.save(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", required=True)
    parser.add_argument("-w", "--weights", required=True)
    parser.add_argument("--intensity", "-intensity", type=float, default=1.0)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading Generator on {device}...")

    gen = load_generator(args.weights, device)

    x, orig_size = process_image(args.input, device)

    print(f"Processing with intensity: {args.intensity}")

    with torch.no_grad():
        out = gen(x, intensity=args.intensity)

    save_image(out, args.output, orig_size)

    print(f"Saved beautified image to {args.output}")

