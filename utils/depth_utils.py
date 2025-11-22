
import torch
import torch.nn.functional as F
import pdb


def gradient_x(img):
    gx = img[:, :, :-1] - img[:, :, 1:]
    gx = F.pad(gx, (1, 0, 0, 0), mode='replicate')
    return gx

def gradient_y(img):
    gy = img[:, :-1, :] - img[:, 1:, :]
    gy = F.pad(gy, (0, 0, 1, 0), mode='replicate')
    return gy

def get_disparity_smoothness(disp, image):
    if image.dim() == 2:
        image = image.unsqueeze(0)
    
    disp = disp.unsqueeze(0)
    disp_gradient_x = gradient_x(disp)
    disp_gradient_y = gradient_y(disp)

    image_gradient_x = gradient_x(image)
    image_gradient_y = gradient_y(image)

    weight_x = torch.exp(-torch.mean(torch.abs(image_gradient_x), dim=1, keepdim=True))
    weight_y = torch.exp(-torch.mean(torch.abs(image_gradient_y), dim=1, keepdim=True))

    smoothness_x = torch.abs(disp_gradient_x) * weight_x
    smoothness_y = torch.abs(disp_gradient_y) * weight_y

    return torch.mean(smoothness_x + smoothness_y)


def metric_depth_to_z_value_depth(metric_depth_tensor, fov, image_size, principal_point=None):
    """
    Converts a tensor of metric depth values to z-value depth in camera space using FoV in PyTorch.

    Parameters:
    - metric_depth_tensor (torch.Tensor): A (H, W) tensor of metric depth values.
    - fov (tuple): The horizontal and vertical field of view (fov_x, fov_y) in degrees.
    - image_size (tuple): The size of the image as (H, W).
    - principal_point (tuple, optional): The (cx, cy) coordinates of the camera's principal point. 
      If None, assumed to be the center of the image.

    Returns:
    - z_value_depth_tensor (torch.Tensor): A (H, W) tensor of z-value depth in camera space.
    """
    H, W = image_size
    fov_x = fov_y = torch.tensor(fov).to(metric_depth_tensor.device) # Convert FoV from degrees to radians

    # Calculate focal lengths from FoV
    fx = W / (2 * torch.tan(fov_x / 2))
    fy = H / (2 * torch.tan(fov_y / 2))

    # If principal point is not provided, assume it's the center of the image
    if principal_point is None:
        cx, cy = W / 2, H / 2
    else:
        cx, cy = principal_point

    # Create a grid of (u, v) coordinates
    u_coords = torch.arange(W).to(metric_depth_tensor.device)
    v_coords = torch.arange(H).to(metric_depth_tensor.device)
    u_grid, v_grid = torch.meshgrid(u_coords, v_coords, indexing='xy')

    # Calculate the z-value depth for each pixel
    z_value_depth_tensor = metric_depth_tensor / torch.sqrt(
        ((u_grid - cx)**2 / fx**2) + ((v_grid - cy)**2 / fy**2) + 1
    )

    return z_value_depth_tensor