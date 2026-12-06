import cv2
import numpy as np
import torch

from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


class ViTGradCAM:
    """Grad-CAM for the timm ViT. Create ONCE (cache it) - it registers hooks on the model."""

    # ---- Settings you can tweak ----
    USE_GRADCAM_PLUS_PLUS = False   # True = Grad-CAM++ (often cleaner on ViTs)
    TARGET_BLOCK = -2               # try -1 if -2 looks worse
    BLUR_SIGMA = 1.5                # higher = smoother map
    # --------------------------------

    def __init__(self, predictor):
        self.predictor = predictor
        self.model = predictor.model
        self.device = predictor.device

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(True)

        target_layers = [self.model.blocks[self.TARGET_BLOCK].norm1]

        def reshape_transform(tensor):
            # Keep only the 196 patch tokens (drops CLS / extra tokens)
            result = tensor[:, -196:, :]
            result = result.reshape(tensor.size(0), 14, 14, tensor.size(2))
            return result.permute(0, 3, 1, 2)

        cam_class = GradCAMPlusPlus if self.USE_GRADCAM_PLUS_PLUS else GradCAM
        self.cam = cam_class(
            model=self.model,
            target_layers=target_layers,
            reshape_transform=reshape_transform,
        )

    def close(self):
        """Remove the hooks from the model."""
        try:
            self.cam.activations_and_grads.release()
        except Exception:
            pass

    # ------------------------------------------------------------------
    @staticmethod
    def _normalize(cam):
        cam = np.clip(cam, 0, None)
        cam = cam - cam.min()
        return (cam / (cam.max() + 1e-8)).astype(np.float32)

    def generate_cam(self, image):
        """
        Returns (rgb_img, cam_full, cam_masked):
          rgb_img    float32 224x224x3 in [0, 1]
          cam_full   attention over the whole image
          cam_masked attention restricted to the brain (background removed)
        """
        image = image.convert("RGB")
        input_tensor = self.predictor.transform(image).unsqueeze(0).to(self.device)

        with torch.enable_grad():
            input_tensor.requires_grad_(True)
            self.model.zero_grad()

            outputs = self.model(input_tensor)
            predicted_class = int(torch.argmax(outputs, dim=1).item())

            grayscale_cam = self.cam(
                input_tensor=input_tensor,
                targets=[ClassifierOutputTarget(predicted_class)],
            )[0]

        grayscale_cam = np.nan_to_num(
            grayscale_cam, nan=0.0, posinf=0.0, neginf=0.0
        ).astype(np.float32)

        # Fallback: if the CAM is empty, use input-gradient saliency
        if grayscale_cam.max() < 1e-8:
            x = input_tensor.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                out = self.model(x)
                out[0, predicted_class].backward()
            sal = x.grad.abs().max(dim=1)[0][0].cpu().numpy()
            grayscale_cam = cv2.GaussianBlur(sal.astype(np.float32), (0, 0), 3)

        # Smooth first (removes the 14x14 grid look), then upsample
        grayscale_cam = cv2.GaussianBlur(grayscale_cam, (0, 0), self.BLUR_SIGMA)
        grayscale_cam = cv2.resize(grayscale_cam, (224, 224), interpolation=cv2.INTER_CUBIC)

        gray = np.array(image.convert("L").resize((224, 224))).astype(np.float32) / 255.0
        mask = cv2.GaussianBlur((gray > 0.05).astype(np.float32), (0, 0), 3)

        cam_full = self._normalize(grayscale_cam)
        cam_masked = self._normalize(grayscale_cam * mask)
        rgb_img = np.array(image.resize((224, 224))).astype(np.float32) / 255.0
        return rgb_img, cam_full, cam_masked

    @staticmethod
    def colorize(cam):
        """Standalone JET heatmap as an RGB uint8 array."""
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        return cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    @staticmethod
    def blend(rgb_img, cam, opacity=0.5):
        """Overlay the heatmap on the MRI. opacity = heatmap strength (0-1)."""
        opacity = float(min(max(opacity, 0.05), 0.95))
        return show_cam_on_image(rgb_img, cam, use_rgb=True, image_weight=1.0 - opacity)

    def generate(self, image):
        """Backward-compatible: returns (heatmap, highlighted) using the brain-only CAM."""
        rgb_img, _, cam_masked = self.generate_cam(image)
        return self.colorize(cam_masked), self.blend(rgb_img, cam_masked, 0.5)
