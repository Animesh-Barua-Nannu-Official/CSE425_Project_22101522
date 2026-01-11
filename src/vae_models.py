import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np

class BasicVAE(nn.Module):
    """Basic VAE for Easy Task"""
    
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[128, 64]):
        super(BasicVAE, self).__init__()
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, h_dim))
            encoder_layers.append(nn.ReLU())
            prev_dim = h_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)
        
        # Decoder
        decoder_layers = []
        decoder_hidden = hidden_dims[::-1]
        prev_dim = latent_dim
        for h_dim in decoder_hidden:
            decoder_layers.append(nn.Linear(prev_dim, h_dim))
            decoder_layers.append(nn.ReLU())
            prev_dim = h_dim
        
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        decoder_layers.append(nn.Sigmoid())  # Assuming normalized inputs [0,1]
        
        self.decoder = nn.Sequential(*decoder_layers)
        
    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x.view(x.size(0), -1))
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar
    
    def loss_function(self, recon_x, x, mu, logvar):
        # Reconstruction loss
        BCE = F.mse_loss(recon_x, x.view(x.size(0), -1), reduction='sum')
        
        # KL divergence
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        return BCE + KLD, BCE, KLD

class ConvVAE(nn.Module):
    """Convolutional VAE for Medium Task (spectrogram input).

    Accepts an `input_shape` tuple (C, H, W) so the encoder/decoder sizes
    are computed dynamically to match the dataset.
    """

    def __init__(self, input_shape=(1, 60, 128), latent_dim=64):
        super(ConvVAE, self).__init__()

        input_channels = input_shape[0]

        # Build encoder convs (without flatten)
        encoder_conv = [
            nn.Conv2d(input_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        ]

        # Determine conv output shape by running a dummy tensor
        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            conv_net = nn.Sequential(*encoder_conv)
            conv_out = conv_net(dummy)
            self._conv_output_shape = tuple(conv_out.shape[1:])  # (C, H, W)
            self.encoder_output_dim = int(conv_out.numel() / conv_out.shape[0])

        # Final encoder (conv + flatten)
        encoder_conv.append(nn.Flatten())
        self.encoder = nn.Sequential(*encoder_conv)

        self.fc_mu = nn.Linear(self.encoder_output_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.encoder_output_dim, latent_dim)

        # Decoder
        self.decoder_input = nn.Linear(latent_dim, self.encoder_output_dim)

        self.decoder = nn.Sequential(
            nn.Unflatten(1, self._conv_output_shape),

            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.ConvTranspose2d(32, input_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid()
        )
    
    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        h = self.decoder_input(z)
        recon = self.decoder(h)
        return recon
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar

class BetaVAE(nn.Module):
    """Beta-VAE for Hard Task (disentangled representations)"""
    
    def __init__(self, input_dim, latent_dim=32, beta=4.0):
        super(BetaVAE, self).__init__()
        self.beta = beta
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
        )
        
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, input_dim),
            nn.Sigmoid()
        )
    
    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x.view(x.size(0), -1))
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar
    
    def loss_function(self, recon_x, x, mu, logvar):
        # Reconstruction loss (MSE instead of BCE for numerical stability)
        BCE = F.mse_loss(recon_x, x.view(x.size(0), -1), reduction='sum')
        
        # KL divergence with beta factor
        KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        
        return BCE + self.beta * KLD, BCE, KLD

class MultiModalVAE(nn.Module):
    """Multi-modal VAE for hybrid features (audio + lyrics)"""
    
    def __init__(self, audio_dim, lyrics_dim, latent_dim=64):
        super(MultiModalVAE, self).__init__()
        
        # Audio encoder
        self.audio_encoder = nn.Sequential(
            nn.Linear(audio_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        
        # Lyrics encoder (using pre-trained embeddings)
        self.lyrics_encoder = nn.Sequential(
            nn.Linear(lyrics_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        
        # Combined encoder
        combined_dim = 128 + 64  # Audio + lyrics features
        self.combined_encoder = nn.Sequential(
            nn.Linear(combined_dim, 128),
            nn.ReLU(),
        )
        
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)
        
        # Decoder for audio only (or can be extended for both)
        self.audio_decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, audio_dim),
            nn.Sigmoid()
        )
    
    def encode(self, audio_features, lyrics_features):
        audio_enc = self.audio_encoder(audio_features)
        lyrics_enc = self.lyrics_encoder(lyrics_features)
        combined = torch.cat([audio_enc, lyrics_enc], dim=1)
        h = self.combined_encoder(combined)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode_audio(self, z):
        return self.audio_decoder(z)
    
    def forward(self, audio_features, lyrics_features):
        mu, logvar = self.encode(audio_features, lyrics_features)
        z = self.reparameterize(mu, logvar)
        recon_audio = self.decode_audio(z)
        return recon_audio, mu, logvar