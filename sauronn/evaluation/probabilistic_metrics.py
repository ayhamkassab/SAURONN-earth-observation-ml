import torch


def ensemble_mean(ensemble):
    return ensemble.mean(dim=0)


def ensemble_std(ensemble):
    return ensemble.std(dim=0)


def crps(ensemble, truth):



    mean = ensemble_mean(ensemble)
    return torch.mean(torch.abs(mean - truth))



