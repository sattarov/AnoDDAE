import math

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from .utils import evaluate_anomaly_detection


class DiffusionDenoiser(nn.Module):
    def __init__(self, input_dim, hidden_dims=None, time_emb_dim=16, activation='lrelu', time_emb_type='sinusoidal'):
        super().__init__()
        # Timestep embedding: learnable or sinusoidal
        if time_emb_type == 'learnable':
            self.timestep_embedding = nn.Linear(1, time_emb_dim)
        elif time_emb_type == 'sinusoidal':
            self.timestep_embedding = self.sine_cosine_transform_timesteps
        else:
            raise ValueError(f"Invalid time_embedding: {time_emb_type}")

        # Network architecture
        self.time_emb_dim = time_emb_dim
        self.time_emb_type = time_emb_type

        # Main network
        layers = []

        # case when timestep embedding are not used
        if time_emb_dim > 0:
            prev_dim = input_dim + time_emb_dim
        else:
            prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if activation == 'relu':
                layers.append(nn.ReLU())
            elif activation == 'sigmoid':
                layers.append(nn.Sigmoid())
            elif activation == 'tanh':
                layers.append(nn.Tanh())
            elif activation == 'lrelu':
                layers.append(nn.LeakyReLU())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, input_dim))  # Predict noise
        self.network = nn.Sequential(*layers)

    def forward(self, x, t):
        # Embed t
        if self.time_emb_type == 'learnable':
            t = t.unsqueeze(1)  # Ensure t has shape (batch_size, 1)
        t_embedded = self.timestep_embedding(t)  # Shape: (batch_size, embed_dim)

        # Concatenate x and embedded t
        if self.time_emb_dim > 0:
            x = torch.cat([x, t_embedded], dim=1)  # Shape: (batch_size, input_dim + embed_dim)

        # Pass through the network
        return self.network(x)  # Predict noise

    # define sinusodial time step embedding
    def sine_cosine_transform_timesteps(self, timesteps, max_period=10000):

        # dimension of output
        dim_out = self.time_emb_dim

        # half output dimension
        half_dim_out = dim_out // 2

        # determine tensor of frequencies
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half_dim_out, dtype=torch.float32) / half_dim_out)

        # push to compute device
        freqs = freqs.to(device=timesteps.device)

        # create timestep vs. frequency grid
        args = timesteps[:, None].float() * freqs[None]

        # creating the time embedding
        time_embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

        # case: odd output dimension
        if dim_out % 2:
            # append additional dimension
            time_embedding = torch.cat([time_embedding, torch.zeros_like(time_embedding[:, :1])], dim=-1)

        # return timestep embedding
        return time_embedding

# Forward Diffusion Scheduler
class DiffusionScheduler:
    """
    A class to handle the forward diffusion process in a diffusion model.
    This class initializes the noise schedule and provides methods to sample from the forward diffusion process.
    """
    def __init__(self, num_timesteps, device, beta_start=1e-4, beta_end=0.02, scheduler='linear'):
        self.num_timesteps = num_timesteps
        self.device = device
        self.beta_start = beta_start
        self.beta_end = beta_end

        # initialize beta and alpha values
        self.beta = self.init_scheduler(scheduler=scheduler).to(device)
        # self.beta = torch.linspace(beta_start, beta_end, num_timesteps).to(device)
        self.alpha = 1.0 - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)

    def q_sample(self, x_0, t):
        """Forward diffusion process: Sample x_t given x_0."""
        noise = torch.randn_like(x_0)
        alpha_bar_t = self.alpha_bar[t].view(-1, 1)
        return torch.sqrt(alpha_bar_t) * x_0 + torch.sqrt(1 - alpha_bar_t) * noise, noise

    def init_scheduler(self, scheduler):
        """
        Initialize the scheduler.

        Parameters:
            scheduler (str): Name of the scheduler.

        Returns:
            callable: Scheduler function.
        """
        if scheduler == 'linear':
            return self.linear_noise_schedule(timesteps=self.num_timesteps, beta_start=self.beta_start, beta_end=self.beta_end)
        elif scheduler == 'quadratic':
            return self.quadratic_noise_schedule(timesteps=self.num_timesteps, beta_start=self.beta_start, beta_end=self.beta_end)
        elif scheduler == 'cosine':
            return self.cosine_noise_schedule(timesteps=self.num_timesteps)
        elif scheduler == 'sigmoid':
            return self.sigmoid_noise_schedule(timesteps=self.num_timesteps, beta_start=self.beta_start, beta_end=self.beta_end)
        elif scheduler == 'exponential':
            return self.exponential_noise_schedule(timesteps=self.num_timesteps, beta_start=self.beta_start, beta_end=self.beta_end)
        else:
            raise ValueError(f"Invalid scheduler: {scheduler}")

    def linear_noise_schedule(self, timesteps, beta_start=0.0001, beta_end=0.02):
        """
        Generates a linear noise schedule.

        Parameters:
            timesteps (int): Total number of timesteps.
            beta_start (float): Initial beta value.
            beta_end (float): Final beta value.

        Returns:
            np.ndarray: Array of beta values for each timestep.
        """
        return torch.linspace(beta_start, beta_end, timesteps)

    def quadratic_noise_schedule(self, timesteps, beta_start=0.0001, beta_end=0.02):
        """
        Generates a quadratic noise schedule.

        Parameters:
            timesteps (int): Total number of timesteps.
            beta_start (float): Initial beta value.
            beta_end (float): Final beta value.

        Returns:
            np.ndarray: Array of beta values for each timestep.
        """
        return torch.linspace(beta_start**0.5, beta_end**0.5, timesteps) ** 2

    def cosine_noise_schedule(self, timesteps, s=0.008):
        """
        Generates a cosine noise schedule.

        NOTE: every schedule in this class must return *betas*, because
        ``__init__`` derives ``alpha = 1 - beta`` and ``alpha_bar = cumprod(alpha)``.
        The cosine schedule (Nichol & Dhariwal, 2021) is defined directly on
        ``alpha_bar``, so we invert it: ``beta_t = 1 - alpha_bar_t / alpha_bar_{t-1}``.

        The previous implementation returned ``alpha_bar`` here, which made
        ``alpha = 1 - alpha_bar`` and ``alpha_bar = cumprod(alpha)`` collapse to ~0.
        That degenerated the denoiser into predicting the mean, so cosine scoring
        silently reduced to distance-to-centroid.

        Parameters:
            timesteps (int): Total number of timesteps.
            s (float): Small offset to prevent division by zero.

        Returns:
            torch.Tensor: Beta values of shape (timesteps,), all in (0, 1).
        """
        steps = torch.arange(timesteps + 1, dtype=torch.float32)
        def f(t):
            return torch.cos((t / timesteps + s) / (1 + s) * torch.pi / 2) ** 2
        alphas_cumprod = f(steps) / f(torch.zeros(1))
        betas = 1.0 - alphas_cumprod[1:] / alphas_cumprod[:-1]
        return betas.clamp(min=1e-5, max=0.999)

    def sigmoid_noise_schedule(self, timesteps, beta_start=0.0001, beta_end=0.02):
        """
        Generates a sigmoid noise schedule.

        Parameters:
            timesteps (int): Total number of timesteps.
            beta_start (float): Initial beta value.
            beta_end (float): Final beta value.

        Returns:
            np.ndarray: Array of beta values for each timestep.
        """
        betas = torch.linspace(-6, 6, timesteps)
        # betas = 1 / (1 + np.exp(-betas))
        betas = torch.sigmoid(betas) * (beta_end - beta_start) + beta_start
        return betas

    def exponential_noise_schedule(self, timesteps, beta_start=0.0001, beta_end=0.02):
        """
        Generates an exponential noise schedule.

        Parameters:
            timesteps (int): Total number of timesteps.
            beta_start (float): Initial beta value.
            beta_end (float): Final beta value.

        Returns:
            np.ndarray: Array of beta values for each timestep.
        """
        return torch.logspace(torch.log10(torch.tensor(beta_start)),
                                torch.log10(torch.tensor(beta_end)),
                                timesteps)

class DDAE:
    """
    Easy wrapper for diffusion denoising autoencoder.
    Combines DiffusionDenoiser (network) and DiffusionScheduler (noise injection).
    Provides fit and predict methods.
    """
    def __init__(
            self,
            # Denoiser parameters
            input_dim,
            hidden_dim=None,
            activation='lrelu',
            # Diffusion parameters
            num_timesteps=100,
            beta_start=1e-4,
            beta_end=0.02,
            scheduler='linear',
            # Time embedding parameters
            time_emb_dim=4,
            time_emb_type='sinusoidal',
            # training parameters
            epochs=100,
            batch_size=64,
            learning_rate=1e-3,
            device=None,
            eval_epochs=None,
            seed=111,
            score_batch_size=8192,
        ):
        self.input_dim = input_dim
        self.T = num_timesteps
        self.device = device if device else torch.device("cpu")
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.eval_epochs = eval_epochs if eval_epochs is not None else epochs
        self.seed = seed
        self.score_batch_size = score_batch_size

        # Seed the global RNG before building the network so that weight
        # initialisation is identical for a given seed across instances.
        torch.manual_seed(seed)

        # Denoiser network
        self.denoiser = DiffusionDenoiser(
            input_dim=input_dim,
            hidden_dims=hidden_dim if hidden_dim is not None else [64, 64],
            time_emb_dim=time_emb_dim,
            time_emb_type=time_emb_type,
            activation=activation
        ).to(self.device)

        # Diffusion scheduler
        self.scheduler = DiffusionScheduler(
            num_timesteps=num_timesteps,
            device=self.device,
            beta_start=beta_start,
            beta_end=beta_end,
            scheduler=scheduler
        )

    def fit(self, x_train, x_test=None, y_train=None, y_test=None):
        """
        Fit the diffusion denoising autoencoder to the training data.

        Args:
            x_train (torch.Tensor): Training data tensor of shape (num_samples, input_dim).
            x_test (torch.Tensor, optional): Held-out data used for periodic evaluation.
            y_train (torch.Tensor, optional): Unused; the method is unsupervised.
            y_test (torch.Tensor, optional): Labels for ``x_test``, used only for logging.
        """
        optimizer = Adam(self.denoiser.parameters(), lr=self.learning_rate)
        # A seeded generator keeps DataLoader shuffling reproducible across runs.
        generator = torch.Generator()
        generator.manual_seed(self.seed)
        dataloader = DataLoader(
            x_train, batch_size=self.batch_size, shuffle=True, generator=generator
        )

        for epoch in range(self.epochs):
            self.denoiser.train()
            total_loss = 0
            for x_0 in dataloader:
                x_0 = x_0.to(self.device)
                batch_size = x_0.size(0)
                # Training visits t in [1, T-1]; predict() must score over the same range.
                t = torch.randint(1, self.T, (batch_size,), device=self.device).long()
                # Forward diffusion process: sample x_t from x_0.
                x_t, _ = self.scheduler.q_sample(x_0, t)
                # The denoiser reconstructs x_0 from the noised input.
                x_0_hat = self.denoiser(x_t, t.float())
                # Reconstruction objective: MSE between the reconstruction and x_0.
                loss = nn.MSELoss()(x_0_hat, x_0)
                total_loss += loss.item()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            loss = total_loss / len(dataloader)

            if x_test is not None and y_test is not None and (epoch + 1) % self.eval_epochs == 0:
                anomaly_scores = self.predict(x_test)
                metrics = evaluate_anomaly_detection(anomaly_scores, y_test)
                print(
                    f"Epoch {epoch+1}/{self.epochs}, Loss: {loss:.4f} | "
                    f"PR-AUC: {metrics['PR-AUC']:.4f}, ROC-AUC: {metrics['ROC-AUC']:.4f}"
                )

    def predict(self, x, y=None, noise_seed=None, num_noise_samples=1):
        """
        Compute anomaly scores as the accumulated reconstruction error across timesteps.

        Args:
            x (torch.Tensor): Data to score, shape (num_samples, input_dim).
            y: Unused. Accepted for backwards compatibility; ignored.
            noise_seed (int, optional): Seed for the diffusion noise. Passing a fixed seed
                makes scores deterministic and comparable across runs.
            num_noise_samples (int, optional): Number of independent noise draws to average
                over. Averaging reduces score variance from the random noise injection.

        Returns:
            numpy.ndarray: Anomaly scores of shape (num_samples,).
        """
        self.denoiser.eval()
        batch_size = self.score_batch_size
        num_samples = x.size(0)
        anomaly_scores = torch.zeros(num_samples)

        if noise_seed is not None:
            # Re-seed right before scoring so the noise stream does not depend on
            # how much randomness training consumed beforehand.
            torch.manual_seed(noise_seed)

        with torch.no_grad():
            for _ in range(num_noise_samples):
                for t in range(1, self.T):  # matches the t sampled during training
                    # Draw the full noise matrix once, so scores do not depend on
                    # how score_batch_size splits the data.
                    alpha_bar_t = self.scheduler.alpha_bar[t]
                    noise = torch.randn(num_samples, self.input_dim, device=self.device)
                    for i in range(0, num_samples, batch_size):
                        j = min(i + batch_size, num_samples)
                        x_batch = x[i:j].to(self.device)
                        x_t = torch.sqrt(alpha_bar_t) * x_batch + torch.sqrt(1 - alpha_bar_t) * noise[i:j]
                        t_tensor = torch.full((j - i,), t, dtype=torch.int64, device=self.device)
                        x_0_hat = self.denoiser(x_t, t_tensor)
                        anomaly_scores[i:j] += torch.norm(x_batch - x_0_hat, dim=1)

        return anomaly_scores.numpy()
        return anomaly_scores.numpy()


class ContrastiveEncoder(nn.Module):
    """Encoder network for contrastive learning in DDAE-C variant."""
    def __init__(self, input_dim, hidden_dims=None, output_dim=32, activation='lrelu'):
        super().__init__()
        hidden_dims = hidden_dims if hidden_dims is not None else [64, 64]
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if activation == 'relu':
                layers.append(nn.ReLU())
            elif activation == 'sigmoid':
                layers.append(nn.Sigmoid())
            elif activation == 'tanh':
                layers.append(nn.Tanh())
            elif activation == 'lrelu':
                layers.append(nn.LeakyReLU())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.encoder = nn.Sequential(*layers)

    def forward(self, x):
        return self.encoder(x)

