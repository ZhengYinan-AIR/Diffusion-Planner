import json
import torch

from diffusion_planner.utils.normalizer import StateNormalizer, ObservationNormalizer


class Config:

    def __init__(
            self,
            args_file,
            guidance_fn=None,
            guidance_scale: float = 0.5,
            guidance_type=None,
            diffusion_steps: int = 10,
    ):
        with open(args_file, 'r') as f:
            args_dict = json.load(f)

        for key, value in args_dict.items():
            setattr(self, key, value)
        self.state_normalizer = StateNormalizer(self.state_normalizer['mean'], self.state_normalizer['std'])
        self.observation_normalizer = ObservationNormalizer({
            k: {
                'mean': torch.as_tensor(v['mean']),
                'std': torch.as_tensor(v['std'])
            } for k, v in self.observation_normalizer.items()
        })

        self.guidance_fn = guidance_fn
        self.guidance_scale = guidance_scale
        self.guidance_type = guidance_type
        self.diffusion_steps = diffusion_steps
