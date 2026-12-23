
import torch
from diffusers import AutoencoderKL
from PIL import Image
from torchvision import transforms


class WorldForgeVAE:
    def __init__(self, model_id="stabilityai/sd-vae-ft-mse"):
        self.device = torch.device("cpu")

        print("Loading pretrained VAE...")

        self.vae = AutoencoderKL.from_pretrained(
            model_id
        ).to(self.device)

        self.vae.eval()

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5] * 3, [0.5] * 3)
        ])

        print("Pretrained VAE loaded successfully.")

    @torch.no_grad()
    def encode_image(self, image_path):
        image = Image.open(image_path).convert("RGB")

        image_tensor = self.transform(image)
        image_tensor = image_tensor.unsqueeze(0).to(self.device)

        latent_distribution = self.vae.encode(
            image_tensor
        ).latent_dist

        latent = latent_distribution.mode()

        latent = latent * self.vae.config.scaling_factor

        return latent.cpu()

    @torch.no_grad()
    def decode_latent(self, latent):
        latent = latent.to(self.device)

        latent = latent / self.vae.config.scaling_factor

        decoded = self.vae.decode(latent).sample

        decoded = (decoded / 2 + 0.5).clamp(0, 1)

        return decoded.cpu()


if __name__ == "__main__":
    vae = WorldForgeVAE()

    image_path = "data/frames/episode_000_frame_00.png"

    latent = vae.encode_image(image_path)

    print("VAE TEST SUCCESS")
    print("Input image: 64 x 64")
    print("Latent shape:", tuple(latent.shape))

    reconstructed = vae.decode_latent(latent)

    print("Reconstructed shape:", tuple(reconstructed.shape))
