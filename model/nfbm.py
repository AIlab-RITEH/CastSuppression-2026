from model.base import CommonModel
from torch import optim, nn, Tensor
from config.config import device, default_nfbm_config_path
from utils.define_networks import define_NFBM_flow, define_NFBM_sample_predictor
from model.neural_diffusion.flow import Flow
from model.neural_diffusion.sample_predictor import SamplePredictor
from typing import Callable, Optional
from tqdm import tqdm
import torch
from torchdiffeq import odeint

class NFBM(CommonModel):

    def __init__(
            self, 
            config_json_path: str = default_nfbm_config_path,
            train: bool = True, 
            device: str = device
    ) -> None:
        super().__init__(config_json_path, train, device)
        self._define_networks()

        if self.train:
            self.flow_optimizer = self._define_optimizer(self.models["flow"], self.config_dict["flow_optimizer"])
            self.sample_predictor_optimizer = self._define_optimizer(self.models["sample_predictor"], self.config_dict["sample_predictor_optimizer"])

    def _sde_single(self, z: Tensor, t: Tensor, x1: Tensor) -> tuple[Tensor, Tensor]:
        """
        Definition of the reverse SDE drift and volatility for single prediction mode.

        Args:
          z: Current latent. 
          t: Time tensor broadcastable to z shape. 
          x1: Conditioning endpoint (cast image). 

        Returns:
          drift, g(t) 
        """
        score, _ = self.models["flow"].inverse(z, t, self.models["sample_predictor"](z, t, x1, self.is_diff_unet), x1)

        return score, self.models["flow"].volatility_func(t)

    def _sde_dual(self, z: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        """
        Definition of the reverse SDE drift and volatility for dual prediction mode.

        Args:
          z: Current latent. 
          t: Time tensor broadcastable to z shape.

        Returns:
          drift, g(t) 
        """
        pred_x0, pred_x1 = self.models["sample_predictor"](z, t, self.is_diff_unet)
        score, _ = self.models["flow"].inverse(z, t, pred_x0, pred_x1)

        return score, self.models["flow"].volatility_func(t)

    @torch.no_grad()
    def solve_sde(self, z: Tensor, x1: Optional[Tensor], ts: float, tf: float, n_steps: int, show_pbar: bool=False):
        """
        Stochastic reverse sampling of z via Euler–Maruyama on the selected reverse SDE. 

        Args:
          z: Initial latent (e.g., standard normal at t=1). 
          x1: Known cast endpoint if single prediction mode; else none. 
          ts, tf: Start/end times, typically ts=1 -> tf=0 for generation. 
          n_steps: Discrete steps. 
          show_pbar: If True, display progress. 

        Returns:
          z: Generated image 
          (t_steps, path): Where path stacks intermediate z for visualization. 
        """
        B, _, H, W = z.shape

        t_steps = torch.linspace(ts, tf, n_steps + 1)
        dt = (tf - ts) / n_steps
        dt_2 = abs(dt) ** 0.5

        path = [z]
        pbar = tqdm if show_pbar else (lambda a: a)
        for t in pbar(t_steps[:-1]):
            t = t.expand(B, 1, H, W)
            t = t.to(self.device)

            if self.config_dict["sample_predictor_predicts_only_nocast"]:
                f, g = self._sde_single(z, t, x1)
            else:
                f, g = self._sde_dual(z, t)

            w = torch.randn_like(z)
            z = z + f * dt + g * w * dt_2

            path.append(z)

        return z, (t_steps, torch.stack(path))
    
    def _ode_single(self, z: Tensor, t: Tensor, x1: Tensor) -> tuple[Tensor, Tensor]:
        """
        Deterministic reverse ODE drift for single prediction mode. 

        Args:
          z: Current latent. 
          t: Time tensor broadcastable to z shape.
          x1: Conditioning endpoint. 

        Returns:
          drift f(z,t) used by the ODE solver. 
        """
        _, dz, _ = self.models["flow"].fwd_marginal_distr.inverse(z, t, self.models["sample_predictor"](z, t, x1, self.is_diff_unet), x1)

        return dz

    def _ode_dual(self, z: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
        """
        Deterministic reverse ODE drift for dual prediction mode. 

        Args:
          z: Current latent. 
          t: Time tensor broadcastable to z shape.

        Returns:
          drift f(z,t) for ODE sampling. 
        """
        pred_x0, pred_x1 = self.models["sample_predictor"](z, t, self.is_diff_unet)
        _, dz, _ = self.models["flow"].fwd_marginal_distr.inverse(z, t, pred_x0, pred_x1)

        return dz
    
    @torch.no_grad()
    def solve_ode(self, z: Tensor, x1: Optional[Tensor], ts: float, tf: float, n_steps: int, method="dopri5"):
        """
        Deterministic reverse sampling by integrating the ODE. 

        Integrates:
          dz = f(z,t) dt, using torchdiffeq. Equivalent to setting g_phi(t)=0 in the SDE. 

        Args:
          z: Initial latent (e.g., standard normal at t=1). 
          x1: Known cast endpoint if single prediction mode; else none. 
          ts, tf: Start/end times, typically ts=1 -> tf=0 for generation. 
          n_steps: Discrete steps. 
          method: ODE solver method, e.g., "dopri5".

        Returns:
          z: Generated image 
          (t_steps, path): Where path stacks intermediate z for visualization. 
        """
        B, _, H, W = z.shape
        device = self.device

        t_steps = torch.linspace(ts, tf, n_steps + 1, device=device)

        # Wrapper for ODE function (dz/dt)
        def ode_function(t, z):
            # Expand t to match shape as needed for single/dual function
            t_expand = t.expand(B, 1, H, W)

            if self.config_dict["sample_predictor_predicts_only_nocast"]:
                f = self._ode_single(z, t_expand, x1)  # Only use drift, ignore volatility
            else:
                f = self._ode_dual(z, t_expand)
            return f 

        z0 = z

        path = odeint(ode_function, z0, t_steps, method=method)

        z_final = path[-1]
        return z_final, (t_steps, path)

    def _define_networks(self) -> None:
        flow: Flow = define_NFBM_flow(self.config_dict, self.device)        
        sample_predictor: SamplePredictor  = define_NFBM_sample_predictor(self.config_dict, self.device)

        self.is_diff_unet = self.config_dict["sample_predictor_architecture_type"] == "diffusion_unet"
        self.models["flow"] = flow
        self.models["sample_predictor"] = sample_predictor

    def _define_optimizer(self, model: nn.Module, optimizer: str) -> optim.Optimizer:
        if optimizer == "adamw":
            return optim.AdamW(
                list(model.parameters()),
                lr=self.config_dict["learning_rate"],
                betas=(self.config_dict["optimizer_beta"], 0.999),
            )
        elif optimizer == "adam":
            return optim.Adam(
                list(model.parameters()),
                lr=self.config_dict["learning_rate"],
                betas=(self.config_dict["optimizer_beta"], 0.999),
            )
        elif optimizer == "none":
            return None
        else:
            raise NotImplementedError(
                f"{optimizer} not implemented. Try adamw, adam or none if no flow optimizer."
            )
        
    def update_lr(self, current_epoch) -> None:
        if self.config_dict["use_lr_scheduler"]:
            if self.flow_optimizer is not None:
                self.lr_scheduler.reduce_lr_by_step(current_epoch, self.flow_optimizer)
            self.lr_scheduler.reduce_lr_by_step(current_epoch, self.sample_predictor_optimizer)

    def process_batch(self, batch):
        (cast_image_batch, nocast_image_batch) = batch
        self.cast_image_batch = cast_image_batch.to(self.device)
        self.nocast_image_batch = nocast_image_batch.to(self.device)
    
    def forward(self):
        """
        One training forward pass computing f_drift, r_drift, g^2, and loss.

        Steps:
          1) Sample t ~ U(0,1) and broadcast spatially. 
          2) Evaluate forward marginal transform to obtain z and conditional forward drift components.
          3) Predict data (x0[, x1]) from (z,t) and compute reverse drift via transform inverse. 
          4) Calculate g^2 and loss per NFDM objective. 
        """

        B, _, H, W = self.cast_image_batch.shape
        t = torch.rand(B, 1, 1, 1, device=self.device)
        t = t.expand(-1, -1, H, W)
        self.f_drift, z = self.models["flow"](t, self.nocast_image_batch, self.cast_image_batch)
        if self.config_dict["sample_predictor_predicts_only_nocast"]:
            pred_nocast = self.models["sample_predictor"](z, t, self.cast_image_batch, self.is_diff_unet)
            self.r_drift, _ = self.models["flow"].inverse(z, t, pred_nocast, self.cast_image_batch)
        else:
            pred_nocast, pred_cast = self.models["sample_predictor"](z, t, self.is_diff_unet)
            self.r_drift, _ = self.models["flow"].inverse(z, t, pred_nocast, pred_cast)
                                        
        self.g2 = self.models["flow"].volatility_func(t)**2
        
        self.calculate_losses()
    
    def optimize_parameters(self) -> None:
        self.forward()

        if self.flow_optimizer is not None:
            self.flow_optimizer.zero_grad()
        self.sample_predictor_optimizer.zero_grad()
        self.loss.backward()
        if self.flow_optimizer is not None:
            self.flow_optimizer.step()
        self.sample_predictor_optimizer.step()
    
    def calculate_losses(self) -> None:     
        loss = (1/(2 * self.g2)) * (self.f_drift - self.r_drift) ** 2
        self.loss = loss.sum(dim=1).mean()

        if self.config_dict["use_curvature_loss"]:
            lcrv = (self.r_drift ** 2).sum(dim=1).mean()
            self.loss = self.loss + self.config_dict["lambda_crv"] * lcrv

    def get_losses(self) -> dict:
        loss = {}
        loss["NFBM_loss"] = self.loss.detach().item()
        return loss


         