"""DDAE-C: Diffusion Denoising Autoencoder with Contrastive Learning."""

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from .model import DiffusionDenoiser, DiffusionScheduler, ContrastiveEncoder, DDAE
from .utils import evaluate_anomaly_detection


class DDAE_C(DDAE):
    """
    Diffusion Denoising Autoencoder with Contrastive Learning (DDAE-C).
    Extends DDAE with a contrastive learning objective to improve representations
    and anomaly detection performance (Eq. 7-8 in the KDD 2025 paper).
    """
    def __init__(
            self, input_dim, hidden_dim=None, activation='lrelu',
            emb_dim=32, emb_hidden=None,
            num_timesteps=100, beta_start=1e-4, beta_end=0.02, scheduler='linear',
            time_emb_dim=4, time_emb_type='sinusoidal',
            epochs=100, batch_size=64, learning_rate=1e-3,
            contrastive_weight=1.0, margin_base=10.0,
            device=None, eval_epochs=None, seed=111, score_batch_size=8192,
    ):
        super().__init__(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            activation=activation,
            num_timesteps=num_timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
            scheduler=scheduler,
            time_emb_dim=time_emb_dim,
            time_emb_type=time_emb_type,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            device=device,
            eval_epochs=eval_epochs,
            seed=seed,
            score_batch_size=score_batch_size,
        )
        
        self.contrastive_weight = contrastive_weight
        self.margin_base = margin_base
        
        self.encoder = ContrastiveEncoder(
            input_dim=input_dim,
            hidden_dims=emb_hidden,
            output_dim=emb_dim,
            activation=activation
        ).to(self.device)
    
    def contrastive_loss(self, emb_x0, emb_xt, t):
        distances = nn.functional.pairwise_distance(emb_x0, emb_xt)
        margin = t.float() / self.T * self.margin_base + 1.0
        loss = torch.mean(torch.pow(torch.clamp(margin - distances, min=0.0), 2))
        return loss
    
    def fit(self, x_train, x_test=None, y_train=None, y_test=None):
        all_params = list(self.denoiser.parameters()) + list(self.encoder.parameters())
        optimizer = Adam(all_params, lr=self.learning_rate)
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        dataloader = DataLoader(x_train, batch_size=self.batch_size, shuffle=True, generator=generator)
        
        for epoch in range(self.epochs):
            self.denoiser.train()
            self.encoder.train()
            total_recon_loss = 0
            total_contrastive_loss = 0
            
            for x_0 in dataloader:
                x_0 = x_0.to(self.device)
                batch_size = x_0.size(0)
                t = torch.randint(1, self.T, (batch_size,), device=self.device).long()
                x_t, _ = self.scheduler.q_sample(x_0, t)
                x_0_hat = self.denoiser(x_t, t.float())
                recon_loss = nn.MSELoss()(x_0_hat, x_0)
                emb_x0 = self.encoder(x_0)
                emb_xt = self.encoder(x_t)
                contrastive_loss = self.contrastive_loss(emb_x0, emb_xt, t)
                loss = recon_loss + self.contrastive_weight * contrastive_loss
                total_recon_loss += recon_loss.item()
                total_contrastive_loss += contrastive_loss.item()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            avg_recon = total_recon_loss / len(dataloader)
            avg_contrastive = total_contrastive_loss / len(dataloader)
            
            if x_test is not None and y_test is not None and (epoch + 1) % self.eval_epochs == 0:
                anomaly_scores = self.predict(x_test)
                metrics = evaluate_anomaly_detection(anomaly_scores, y_test)
                print(f"Epoch {epoch+1}/{self.epochs}, Recon: {avg_recon:.4f}, Contrast: {avg_contrastive:.4f} | "
                      f"PR-AUC: {metrics['PR-AUC']:.4f}, ROC-AUC: {metrics['ROC-AUC']:.4f}")
    
    def predict(self, x, y=None, noise_seed=None, num_noise_samples=1):
        self.denoiser.eval()
        self.encoder.eval()
        batch_size = self.score_batch_size
        num_samples = x.size(0)
        anomaly_scores = torch.zeros(num_samples)
        
        if noise_seed is not None:
            torch.manual_seed(noise_seed)
        
        with torch.no_grad():
            for _ in range(num_noise_samples):
                for t in range(1, self.T):
                    alpha_bar_t = self.scheduler.alpha_bar[t]
                    noise = torch.randn(num_samples, self.input_dim, device=self.device)
                    for i in range(0, num_samples, batch_size):
                        j = min(i + batch_size, num_samples)
                        x_batch = x[i:j].to(self.device)
                        x_t = torch.sqrt(alpha_bar_t) * x_batch + torch.sqrt(1 - alpha_bar_t) * noise[i:j]
                        t_tensor = torch.full((j - i,), t, dtype=torch.int64, device=self.device)
                        x_0_hat = self.denoiser(x_t, t_tensor)
                        anomaly_scores[i:j] += torch.norm(x_batch - x_0_hat, dim=1)
            
            emb_x = self.encoder(x.to(self.device))
            emb_norm = torch.norm(emb_x, dim=1)
            combined_scores = anomaly_scores + 0.5 * emb_norm
        
        return combined_scores.numpy()
