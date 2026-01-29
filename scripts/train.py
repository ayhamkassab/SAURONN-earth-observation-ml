import torch
from sauronn.models.transformer import EOTransformer
from sauronn.ssl.masked_pretraining import MaskedPretrainer
from sauronn.diffusion.ddpm import DiffusionModel




def main():
    encoder = EOTransformer(
        input_dim=16,
        embed_dim=64,
        num_heads=4,
        num_layers=2
    )

    ssl_model = MaskedPretrainer(encoder)
    diffusion = DiffusionModel(encoder)

    x = torch.randn(8, 10, 16)
    z, mask = ssl_model(x)

    loss = diffusion(x, torch.randint(0, 1000, (8,)))
    loss.backward()

    print("SAURONN training step complete.")



if __name__ == "__main__":
    main()




