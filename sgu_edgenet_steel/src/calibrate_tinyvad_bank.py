import cv2
import numpy as np
from pathlib import Path

INNOV_DIR = Path(__file__).resolve().parent.parent
ROOT = INNOV_DIR
MODELS_DIR = INNOV_DIR / "models"
SAMPLES_DIR = INNOV_DIR / "test_samples"

def extract_multiscale_wavelet_patches(bgr_img):
    """
    Multi-Scale Wavelet / Difference-of-Gaussians (DoG) + Scharr Patch Extractor
    Captures both hairline cracks (crazing/scratches) AND broad scale/patch anomalies (rolled-in_scale/patches).
    """
    resized = cv2.resize(bgr_img, (256, 256))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # Illumination normalization via broad Gaussian background division
    illum_bg = cv2.GaussianBlur(gray, (63, 63), 18.0) + 1e-4
    norm_gray = gray - illum_bg

    # Multi-scale Difference-of-Gaussians (Wavelet bandpass filters for scale & patches)
    g1 = cv2.GaussianBlur(gray, (3, 3), 0.8)
    g2 = cv2.GaussianBlur(gray, (9, 9), 2.5)
    g3 = cv2.GaussianBlur(gray, (21, 21), 6.0)
    dog_fine = np.abs(g1 - g2)
    dog_mid = np.abs(g2 - g3)

    # Directional Scharr gradients
    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    grad = np.sqrt(gx ** 2 + gy ** 2)

    b_norm = norm_gray.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3).reshape(16, 16, 256)
    b_dog1 = dog_fine.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3).reshape(16, 16, 256)
    b_dog2 = dog_mid.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3).reshape(16, 16, 256)
    b_grad = grad.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3).reshape(16, 16, 256)

    f0 = np.std(b_norm, axis=-1)
    f1 = np.percentile(np.abs(b_norm), 92, axis=-1)
    f2 = np.mean(b_dog1, axis=-1)
    f3 = np.mean(b_dog2, axis=-1)
    f4 = np.mean(b_grad, axis=-1)
    f5 = np.percentile(b_grad, 90, axis=-1)

    raw_feats = np.stack([f0, f1, f2, f3, f4, f5], axis=-1).astype(np.float32)
    return cv2.blur(raw_feats, (3, 3))

print("[1/2] Calibrating Multi-Scale Wavelet TinyVAD-PQD v2.1 Memory Bank on Clean Reference Steel...")
nominal_patches = []
np.random.seed(42)

for clean_p in sorted(SAMPLES_DIR.glob("no_defect*.jpg")):
    im = cv2.imread(str(clean_p))
    if im is not None:
        for jitter in range(25):
            noisy = np.clip(im.astype(np.float32) + np.random.normal(0, 2.2, im.shape), 70, 190).astype(np.uint8)
            nominal_patches.append(extract_multiscale_wavelet_patches(noisy))

nom_stack = np.stack(nominal_patches, axis=0)
padim_mu = np.mean(nom_stack, axis=0)
padim_var = np.var(nom_stack, axis=0) + 2e-4

flat_nom = nom_stack.reshape(-1, 6)
sample_pool = flat_nom[np.random.choice(len(flat_nom), size=min(800, len(flat_nom)), replace=False)]
coreset = [sample_pool[0]]
min_dists = np.linalg.norm(sample_pool - coreset[0], axis=-1)
for _ in range(63):
    next_idx = int(np.argmax(min_dists))
    coreset.append(sample_pool[next_idx])
    min_dists = np.minimum(min_dists, np.linalg.norm(sample_pool - sample_pool[next_idx], axis=-1))
coreset_bank = np.stack(coreset, axis=0).astype(np.float32)

bank_min = coreset_bank.min(axis=0)
bank_max = coreset_bank.max(axis=0) + 1e-6
coreset_qint8 = np.clip(((coreset_bank - bank_min) / (bank_max - bank_min)) * 255.0, 0, 255).astype(np.uint8)

np.savez_compressed(
    MODELS_DIR / "tinyvad_memory_bank.npz",
    padim_mu=padim_mu,
    padim_var=padim_var,
    coreset_qint8=coreset_qint8,
    bank_min=bank_min,
    bank_max=bank_max
)
print("[2/2] Multi-Scale Wavelet TinyVAD-PQD v2.1 Memory Bank Ready!")
