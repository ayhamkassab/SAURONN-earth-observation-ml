import torch



class DiffusionAssimilation:

    #Replaces classical EnKF with diffusion-based inference.


    def __init__(self, diffusion_model):
        self.diffusion_model = diffusion_model

    def assimilate(self, observations):
        samples = []
        for _ in range(10):  # ensemble size
            sample = self.diffusion_model.sample(observations.shape)
            samples.append(sample)

        return torch.stack(samples)




