import os
import torch
import math
import argparse
import numpy as np
import torchvision
from tqdm import tqdm
from argparse import ArgumentParser
from PIL import Image as PILImage
import torch.nn.functional as F
import gc 

# --- IMPORT STANDARD GS ---
from scene import Scene
from scene.cameras import Camera
from gaussian_renderer import render
from arguments import ModelParams, PipelineParams
from scene.gaussian_model import GaussianModel

# ==========================================
# 1. MATEMATICA DI VISTA
# ==========================================
def create_look_at_view_matrix(camera_center, target, up):
    forward = target - camera_center
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        right = np.cross(forward, [0, 0, 1])
    right = right / np.linalg.norm(right)
    new_up = np.cross(right, forward)
    R = np.stack([right, new_up, -forward], axis=0)
    C2W = np.identity(4)
    C2W[:3, :3] = R.T
    C2W[:3, 3] = camera_center
    W2C = np.linalg.inv(C2W)
    return torch.tensor(W2C, dtype=torch.float32).cuda()

# ==========================================
# 2. TRUE SLIT-SCAN RENDERING
# ==========================================
def create_true_slitscan_safe(model_path, source_path, iteration, resolution=2048, scene_center_coords=None,
                              fov_y=120.0, sh_degree=0, output_path=None):
    FOV_Y, SH_DEGREE = fov_y, sh_degree
    parser = ArgumentParser(description="Config setup.")
    model_params_container = ModelParams(parser)
    
    class Args:
        def __init__(self, m_path, s_path):
            self.model_path = m_path
            self.source_path = s_path
            self.depths = "" 
            self.images = "images"
            self.resolution = -1
            self.white_background = False
            self.data_device = "cuda"
            self.eval = True
            self.train_test_exp = False
            self.sh_degree = 3 
            self.convert_SHs_python = False
            self.compute_cov3D_python = False
            self.debug = False
            self.antialiasing = False

    args = Args(model_path, source_path)
    dataset = model_params_container.extract(args)
    gaussians = GaussianModel(dataset.sh_degree) 
    
    print(f"Loading scene from iteration {iteration}...")
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

    # --- CONVERSIONE SH DEGREE ---
    if SH_DEGREE < dataset.sh_degree:
        print(f"Converting SH degree from {dataset.sh_degree} to {SH_DEGREE}...")
        num_coeffs = (SH_DEGREE + 1) ** 2
        with torch.no_grad():
            if SH_DEGREE == 0:
                N = gaussians._features_rest.shape[0]
                gaussians._features_rest = torch.nn.Parameter(torch.empty((N, 3, 0), device=gaussians._features_rest.device))
                # Monkey patch: sostituisci la property get_features solo per questa istanza
                import types
                class PatchedGaussians(gaussians.__class__):
                    @property
                    def get_features(self):
                        return self._features_dc
                gaussians.__class__ = PatchedGaussians
            else:
                gaussians._features_rest = torch.nn.Parameter(gaussians._features_rest[:, :, :num_coeffs-1])
            gaussians.active_sh_degree = SH_DEGREE
    # --- FINE CONVERSIONE SH DEGREE ---

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    if scene_center_coords:
        scene_center = torch.tensor(scene_center_coords, dtype=torch.float32, device="cuda")
    else:
        scene_center = torch.zeros(3, device="cuda")
        train_cams = scene.getTrainCameras()
        if train_cams:
            for cam in train_cams:
                scene_center += cam.camera_center
            scene_center /= len(train_cams)
        print(f"Center detected: {scene_center.cpu().numpy()}")

    # --- PARAMETRI OUTPUT ---
    out_width = resolution * 2  # 4096 per res 2048
    out_height = resolution     # 2048
    
    # Renderizziamo una striscia di 16 pixel per ogni colonna finale
    # Questo garantisce che il rasterizzatore (che lavora a tiles di 16x16) sia stabile.
    RENDER_WIDTH = 16 
    CENTER_COL = RENDER_WIDTH // 2
    
    # FoV Verticale (limite per cilindrica ~140-150 gradi)
    fov_y_rad = math.radians(FOV_Y) 
    
    # Calcolo FoV Orizzontale coerente per la striscia da 16px
    strip_aspect = RENDER_WIDTH / out_height
    fov_x_rad = 2 * math.atan(strip_aspect * math.tan(fov_y_rad / 2.0))
    
    pipeline_args = PipelineParams(parser).extract(args)
    
    # UP VECTOR: Usiamo [0, 1, 0] visto che le debug image erano dritte
    GLOBAL_UP = np.array([0, 1, 0], dtype=np.float32)
    center_np = scene_center.cpu().numpy()

    # Mappa finale su CPU (Cruciale!)
    final_map = torch.zeros((3, out_height, out_width), dtype=torch.float32)

    # Cartella output
    if output_path is None:
        output_path = os.path.join(dataset.model_path, "output_cylindrical")
    os.makedirs(output_path, exist_ok=True)
    temp_file = os.path.join(output_path, "true_slitscan_progress.png")

    print(f"Starting PIXEL-PERFECT True Slit-Scan...")
    print(f"Rendering {out_width} columns individually.")

    # Ciclo colonna per colonna
    for col_idx in tqdm(range(out_width), desc="Scanning Columns"):
        
        # Angolo esatto per questa singola colonna
        theta = (col_idx / out_width) * 2 * math.pi
        theta += math.pi 
        
        # Target
        x = math.sin(theta)
        z = math.cos(theta)
        target_vec = np.array([x, 0, z], dtype=np.float32)
        
        # W2C
        w2c_gpu = create_look_at_view_matrix(center_np, center_np + target_vec, GLOBAL_UP)
        R_cpu = w2c_gpu[:3, :3].T.cpu().numpy()
        T_cpu = w2c_gpu[:3, 3].cpu().numpy()
        
        dummy_pil = PILImage.new('RGB', (RENDER_WIDTH, out_height), (0, 0, 0))

        # Camera
        cam = Camera(
            colmap_id=col_idx, R=R_cpu, T=T_cpu, FoVx=fov_x_rad, FoVy=fov_y_rad, 
            image=dummy_pil, image_name=f"p_{col_idx}", uid=col_idx, 
            data_device="cuda", resolution=(RENDER_WIDTH, out_height),
            depth_params=None, invdepthmap=None
        )
        cam.image_width = RENDER_WIDTH
        cam.image_height = out_height

        # Rendering
        with torch.no_grad():
            render_result = render(cam, gaussians, pipeline_args, background)["render"]
            
            # Estraiamo SOLO il singolo pixel centrale (colonna di 1px)
            # Spostiamo subito su CPU
            single_column = render_result[:, :, CENTER_COL].cpu()
            
            # Inseriamo nella mappa finale
            final_map[:, :, col_idx] = single_column

        # --- PULIZIA MEMORIA ---
        del render_result
        del cam
        del w2c_gpu
        
        # Pulizia ogni 20 colonne
        if col_idx % 20 == 0:
            gc.collect()
            torch.cuda.empty_cache()
            
            # Salvataggio progressivo
            #if col_idx % 200 == 0:
            #    torchvision.utils.save_image(final_map, temp_file)

    # Salvataggio Finale
    output_file = os.path.join(output_path, f"env_map_slitscan_fov-{FOV_Y}_sh-{SH_DEGREE}.png")
    torchvision.utils.save_image(final_map, output_file)
    print(f"\nFinal Slit-Scan Map saved to: {output_file}")

if __name__ == "__main__":
    parser = ArgumentParser(description="Bake the background Gaussians into a cylindrical environment map "
                                        "with slit-scan rendering (paper, Sec. 3.4.1). Convert it to "
                                        "equirectangular with convert_cylindrical_to_equirect.py.")
    parser.add_argument("-m", "--model_path", required=True, help="First pass output folder (contains point_cloud/).")
    parser.add_argument("-s", "--source_path", required=True, help="First pass dataset folder (contains sparse/0).")
    parser.add_argument("--iteration", type=int, default=30000, help="Iteration of the model to load.")
    parser.add_argument("--resolution", type=int, default=4096, help="Map height; the width is twice this value (default 8192x4096).")
    parser.add_argument("--fov_y", type=float, default=120.0, help="Vertical field of view in degrees. Pass the same value to convert_cylindrical_to_equirect.py.")
    parser.add_argument("--sh_degree", type=int, default=0, help="Spherical harmonics degree used for baking (0 = view independent colors).")
    parser.add_argument("--scene_center", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                        help="Camera position; default: average of the training camera centers.")
    parser.add_argument("--output_path", default=None, help="Output folder (default: <model_path>/output_cylindrical).")
    args = parser.parse_args()

    create_true_slitscan_safe(args.model_path, args.source_path, args.iteration, resolution=args.resolution,
                              scene_center_coords=args.scene_center, fov_y=args.fov_y,
                              sh_degree=args.sh_degree, output_path=args.output_path)
