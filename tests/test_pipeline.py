"""Tests for the HSIGene diffusers pipeline."""

import sys
import os
import unittest
from unittest.mock import MagicMock, patch

import torch
import numpy as np

# Ensure project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from diffusers import DDIMScheduler, DiffusionPipeline

from pipelines.pipeline_hsigene import HSIGenePipeline, HSIGeneOutput


class TestHSIGenePipelineStructure(unittest.TestCase):
    """Verify pipeline class structure and inheritance."""

    def test_inherits_from_diffusion_pipeline(self):
        self.assertTrue(issubclass(HSIGenePipeline, DiffusionPipeline))

    def test_output_dataclass_fields(self):
        out = HSIGeneOutput()
        self.assertIsNone(out.images)
        self.assertIsNone(out.latents)

    def test_output_dataclass_with_values(self):
        images = np.zeros((1, 256, 256, 48))
        latents = torch.zeros(1, 4, 64, 64)
        out = HSIGeneOutput(images=images, latents=latents)
        np.testing.assert_array_equal(out.images, images)
        self.assertTrue(torch.equal(out.latents, latents))


class TestSchedulerConfig(unittest.TestCase):
    """Verify the default scheduler matches the original LDM schedule."""

    def setUp(self):
        self.scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            prediction_type="epsilon",
            timestep_spacing="leading",
        )

    def test_num_train_timesteps(self):
        self.assertEqual(self.scheduler.config.num_train_timesteps, 1000)

    def test_beta_schedule_values(self):
        betas = self.scheduler.betas
        self.assertEqual(len(betas), 1000)
        self.assertAlmostEqual(betas[0].item(), 0.0001, places=6)
        self.assertAlmostEqual(betas[-1].item(), 0.02, places=4)

    def test_set_timesteps_leading(self):
        self.scheduler.set_timesteps(50)
        ts = self.scheduler.timesteps.cpu().numpy()
        # Should be [980, 960, ..., 20, 0] - 50 values
        self.assertEqual(len(ts), 50)
        self.assertEqual(ts[0], 980)
        self.assertEqual(ts[-1], 0)
        step = ts[0] - ts[1]
        self.assertEqual(step, 20)

    def test_prediction_type(self):
        self.assertEqual(
            self.scheduler.config.prediction_type, "epsilon"
        )


class TestPipelineConstruction(unittest.TestCase):
    """Test pipeline construction with a mock model."""

    def _make_mock_model(self):
        model = MagicMock()
        # Parameters must be iterable for next(...)
        param = torch.nn.Parameter(torch.zeros(1))
        model.parameters.return_value = iter([param])
        return model

    def test_construct_pipeline(self):
        model = self._make_mock_model()
        scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            prediction_type="epsilon",
            timestep_spacing="leading",
        )
        pipe = HSIGenePipeline(crs_model=model, scheduler=scheduler)
        self.assertIs(pipe.crs_model, model)
        self.assertIs(pipe.scheduler, scheduler)

    def test_call_returns_output(self):
        """Smoke-test __call__ with a fully mocked model (CPU only)."""
        model = self._make_mock_model()
        # get_learned_conditioning returns a dummy tensor
        model.get_learned_conditioning.return_value = torch.zeros(1, 77, 768)
        # apply_model returns noise-shaped output
        model.apply_model.return_value = torch.zeros(1, 4, 64, 64)
        # decode_first_stage returns image-shaped output
        model.decode_first_stage.return_value = torch.zeros(1, 48, 256, 256)

        scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            prediction_type="epsilon",
            timestep_spacing="leading",
        )
        pipe = HSIGenePipeline(crs_model=model, scheduler=scheduler)
        result = pipe(
            prompt="",
            num_samples=1,
            height=256,
            width=256,
            num_inference_steps=2,  # Very few steps for speed
        )
        self.assertIsInstance(result, HSIGeneOutput)
        self.assertIsNotNone(result.images)
        self.assertEqual(result.images.shape, (1, 256, 256, 48))

    def test_call_latent_output(self):
        """Test that output_type='latent' returns latent tensors."""
        model = self._make_mock_model()
        model.get_learned_conditioning.return_value = torch.zeros(1, 77, 768)
        model.apply_model.return_value = torch.zeros(1, 4, 64, 64)

        scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            prediction_type="epsilon",
            timestep_spacing="leading",
        )
        pipe = HSIGenePipeline(crs_model=model, scheduler=scheduler)
        result = pipe(
            prompt="",
            num_samples=1,
            height=256,
            width=256,
            num_inference_steps=2,
            output_type="latent",
        )
        self.assertIsInstance(result, HSIGeneOutput)
        self.assertIsNotNone(result.latents)
        self.assertIsNone(result.images)
        self.assertEqual(result.latents.shape, (1, 4, 64, 64))

    def test_call_return_tuple(self):
        """Test that return_dict=False returns a plain tuple."""
        model = self._make_mock_model()
        model.get_learned_conditioning.return_value = torch.zeros(1, 77, 768)
        model.apply_model.return_value = torch.zeros(1, 4, 64, 64)
        model.decode_first_stage.return_value = torch.zeros(1, 48, 256, 256)

        scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            prediction_type="epsilon",
            timestep_spacing="leading",
        )
        pipe = HSIGenePipeline(crs_model=model, scheduler=scheduler)
        result = pipe(
            prompt="",
            num_samples=1,
            num_inference_steps=2,
            return_dict=False,
        )
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 1)

    def test_cfg_calls_apply_model_twice(self):
        """With guidance_scale > 1, apply_model should be called twice per step."""
        model = self._make_mock_model()
        model.get_learned_conditioning.return_value = torch.zeros(1, 77, 768)
        model.apply_model.return_value = torch.zeros(1, 4, 64, 64)
        model.decode_first_stage.return_value = torch.zeros(1, 48, 256, 256)

        scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            prediction_type="epsilon",
            timestep_spacing="leading",
        )
        pipe = HSIGenePipeline(crs_model=model, scheduler=scheduler)
        num_steps = 3
        pipe(
            prompt="test",
            num_samples=1,
            num_inference_steps=num_steps,
            guidance_scale=7.5,
        )
        # 2 get_learned_conditioning calls (prompt + negative)
        self.assertEqual(model.get_learned_conditioning.call_count, 2)
        # 2 apply_model calls per step (conditional + unconditional)
        self.assertEqual(model.apply_model.call_count, num_steps * 2)


if __name__ == "__main__":
    unittest.main()
