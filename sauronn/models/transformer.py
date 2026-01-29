import torch
import torch.nn as nn




class EOTransformer(nn.Module):
    def __init__(self, input_dim, embed_dim, num_heads, num_layers):
        super().__init__()
        self.embedding = nn.Linear(input_dim, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)




    def forward(self, x):
        # x: (B, T, D)
        x = self.embedding(x)
        return self.encoder(x)





