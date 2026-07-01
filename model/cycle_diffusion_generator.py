import numpy as np
import torch
from config.config import image_size
from utils.diffusion_utils import extract
from model.cycle_diffusion import CycleDiffusionModel

class CycleDiffusionGenerator(torch.nn.Module):
    def __init__(
        self,
        cycle_model: CycleDiffusionModel,
        denoising_steps=1000,
        eta=0.1,
        refining_steps=100,
        refine_iterations=1,
        es_steps=500,
    ):
        super().__init__()
        
        # Unified model components
        self.config_dict = cycle_model.config_dict
        self.alpha_t_bars = cycle_model.alpha_t_bars
        self.signal_rates = cycle_model.signal_rates
        self.noise_rates = cycle_model.noise_rates
        self.device = cycle_model.device
        
        self.encoder_unet = cycle_model.models["cast_ddim"]
        self.generator_unet = cycle_model.models["nocast_ddim"]
        
        self.encoder_unet.eval()
        self.generator_unet.eval()

        self.eta = eta
        self.max_timestep = self.config_dict["train_timesteps"]
        self.denoising_steps = denoising_steps
        self.refine_steps = refining_steps
        self.refine_iterations = refine_iterations
        self.es_steps = es_steps # Encoding noise length z = (x0 + es1 + es2...es[es_steps])
        
        self.latent_dim = (
            image_size**2
            * self.config_dict["in_channels"]
            * self.es_steps
        )

    def generate(self, z):
        if self.max_timestep % self.denoising_steps == 0:
            seq_inv = range(0, self.max_timestep, self.max_timestep // self.denoising_steps)
            assert len(seq_inv) == self.denoising_steps
        else:
            seq_inv = np.linspace(0, 1, self.denoising_steps) * self.max_timestep
        seq_inv = [int(s) for s in list(seq_inv)][:self.es_steps]
        seq_inv_next = ([-1] + list(seq_inv[:-1]))[:self.es_steps]

        batch_size = z.shape[0]
        eps_list = z.view(
            batch_size,
            self.es_steps,
            self.config_dict["in_channels"],
            image_size,
            image_size,
        )
        x_T = eps_list[:, 0]
        eps_list = eps_list[:, 1:]
        x = x_T

        print("Es/Denoising")
        for it, (i, j) in enumerate(zip(reversed(seq_inv), reversed(seq_inv_next))):
            t = (torch.ones(batch_size) * i).to(self.device)
            t_next = (torch.ones(batch_size) * j).to(self.device)

            if it < self.es_steps - 1:
                eps = eps_list[:, it]
                x = self.denoising_step_with_eps(x, eps, t, t_next)
            else:
                x = self.denoising_step(x, t, t_next, self.eta)

        if self.refine_steps > 0:
            print("Refining")
            for r in range(self.refine_iterations):
                refine_eta = 1
                t = ((torch.ones(batch_size) * self.refine_steps) - 1).to(self.device)
                xt = self.sample_xT(x, self.signal_rates, self.noise_rates, t)
                x = xt
                assert self.refine_steps < self.denoising_steps
                seq_inv_refine = seq_inv[:self.refine_steps]
                seq_inv_next_refine = seq_inv_next[:self.refine_steps]
                for i, j in zip(reversed(seq_inv_refine), reversed(seq_inv_next_refine)):
                    t = (torch.ones(batch_size) * i).to(self.device)
                    t_next = (torch.ones(batch_size) * j).to(self.device)
                    x = self.denoising_step(x, t, t_next, refine_eta)

        return x

    def denoising_step_with_eps(self, xt, eps, t, next_t):
        et = self.generator_unet(xt, t)

        at = extract(self.alpha_t_bars, t, xt.shape)
        if next_t.sum() == -next_t.shape[0]:  # if t_next is -1
            next_at = torch.ones_like(at)
        else:
            next_at = extract(self.alpha_t_bars, next_t, xt.shape)

        x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()  # predicted x0_t
        xt_next = self.calc_xt(x0_t, et, at, next_at, self.eta, eps)

        return xt_next

    def denoising_step(self, xt, t, next_t, eta):
        et = self.generator_unet(xt, t)

        at = extract(self.alpha_t_bars, t, xt.shape)
        if next_t.sum() == -next_t.shape[0]:  # if t_next is -1
            next_at = torch.ones_like(at)
        else:
            next_at = extract(self.alpha_t_bars, next_t, xt.shape)

        x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()  # predicted x0_t
        xt_next = self.calc_xt(x0_t, et, at, next_at, eta, torch.randn_like(x0_t))

        return xt_next
    
    def sample_xT(self, x0, signal_rates, noise_rates, T):
        noise = torch.randn_like(x0)
        return extract(signal_rates, T, x0.shape) * x0 + extract(noise_rates, T, x0.shape) * noise # xT


    def encode(self, image):
        print("Encoding")
        if (self.max_timestep) % self.denoising_steps == 0:
            seq_inv = range(0, self.max_timestep, (self.max_timestep) // self.denoising_steps)
            assert len(seq_inv) == self.denoising_steps
        else:
            seq_inv = np.linspace(0, 1, self.denoising_steps) * self.max_timestep
        seq_inv = [int(s) for s in seq_inv][:self.es_steps]
        seq_inv_next = ([-1] + list(seq_inv[:-1]))[:self.es_steps]

        with torch.no_grad():
            #DPM-Encoder
            x0 = image
            batch_size = x0.shape[0]
            max_timestep = (torch.ones(batch_size) * (self.es_steps - 1)).to(self.device)
            xT = self.sample_xT(x0, self.signal_rates, self.noise_rates, max_timestep)
            z_list = [xT]
            xt = xT

            for it, (i, j) in enumerate(zip(reversed(seq_inv), reversed(seq_inv_next))):
                t = (torch.ones(batch_size) * i).to(self.device)
                t_next = (torch.ones(batch_size) * j).to(self.device)

                if it < self.es_steps - 1:
                    xt_next = self.sample_xt_next(x0, xt, t, t_next)
                    eps = self.compute_eps(xt, xt_next, t, t_next)
                    xt = xt_next
                    z_list.append(eps)
                else:
                    break

            z = torch.stack(z_list, dim=1).view(batch_size, -1)
            assert z.shape[1] == self.latent_dim

        return z

    def compute_eps(self, xt, xt_next, t, next_t):
        et = self.encoder_unet(xt, t)
        if et.shape != xt.shape:
            et, _ = torch.split(et, et.shape[1] // 2, dim=1)
        assert (not next_t.sum() == -next_t.shape[0])  # t_next should never be -1
        assert not t.sum() == 0  # t should never be 0

        at = extract(self.alpha_t_bars, t, xt.shape)
        next_at = extract(self.alpha_t_bars, next_t, xt.shape)
        
        x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt() # predicted x0_t
        sigma_t = self.calc_sigma_t(at, next_at, self.eta)
        correction_term = self.calc_correction_term(next_at, sigma_t, et)
        eps = (xt_next - next_at.sqrt() * x0_t - correction_term) / sigma_t
        return eps

    def sample_xt_next(self, x0, xt, t, next_t):
        assert (not next_t.sum() == -next_t.shape[0])  # t_next should never be -1
        assert not t.sum() == 0  # t should never be 0

        at = extract(self.alpha_t_bars, t, xt.shape)
        next_at = extract(self.alpha_t_bars, next_t, xt.shape)
        et = (xt - at.sqrt() * x0) / (1 - at).sqrt() # posterior et given x0 and xt
        return self.calc_xt(x0, et, at, next_at, self.eta, torch.randn_like(x0))

    def calc_sigma_t(self, at, next_at, eta):
        return eta * ((1 - at/next_at) * (1 - next_at)/(1 - at)).sqrt()

    def calc_correction_term(self, next_at, sigma_t, et):
        return (((1 - next_at) - sigma_t**2).sqrt()) * et

    def calc_xt(self, x0, et, at, next_at, eta, noise):
        sigma_t = self.calc_sigma_t(at, next_at, eta)
        correction_term = self.calc_correction_term(next_at, sigma_t, et)
        return next_at.sqrt() * x0 + correction_term + sigma_t * noise

    def forward(self, source_img):
        with torch.no_grad():
            z = self.encode(source_img)
            return self.generate(z)
