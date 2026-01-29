import xarray as xr
import torch
from torch.utils.data import Dataset


class NetCDFDataset(Dataset):
    
    #Generic NetCDF loader for EO & meteorological data.
    


    def __init__(self, path, variables, transform=None):
        self.ds = xr.open_dataset(path)
        self.variables = variables
        self.transform = transform


    def __len__(self):
        return self.ds.dims[list(self.ds.dims.keys())[0]]





    def __getitem__(self, idx):
        sample = []
        for var in self.variables:
            data = self.ds[var].isel(time=idx).values
            sample.append(torch.tensor(data, dtype=torch.float32))

        x = torch.stack(sample)

        if self.transform:
            x = self.transform(x)

        return x
