"""
Video and GIF recording for Hopper-v4 evaluations.

Record MP4 and GIF files from environment rollouts with optional
frame overlays showing step count, predicted return, uncertainty, and lambda.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import imageio.v3 as iio
    IMAGEIO_V3 = True
except ImportError:
    import imageio as iio
    IMAGEIO_V3 = False

from PIL import Image, ImageDraw, ImageFont


@dataclass
class FrameOverlay:
    """Configuration for text overlay on frames.
    
    Attributes:
        show_step: Show current step number.
        show_return: Show cumulative return.
        show_predicted_return: Show predicted return from planner.
        show_uncertainty: Show uncertainty/disagreement.
        show_lambda: Show lambda value.
        font_size: Font size for text.
        position: Text position ('top-left', 'top-right', 'bottom-left', 'bottom-right').
    """
    show_step: bool = True
    show_return: bool = True
    show_predicted_return: bool = False
    show_uncertainty: bool = False
    show_lambda: bool = False
    font_size: int = 12
    position: str = "top-left"


def add_text_overlay(
    frame: np.ndarray,
    overlay: FrameOverlay,
    step: int = 0,
    cumulative_return: float = 0.0,
    predicted_return: float = 0.0,
    uncertainty: float = 0.0,
    lambda_val: float = 0.0,
) -> np.ndarray:
    """
    Add text overlay to a frame.
    
    Args:
        frame: RGB frame as numpy array (H, W, 3).
        overlay: Overlay configuration.
        step: Current step number.
        cumulative_return: Cumulative return so far.
        predicted_return: Predicted return from planner.
        uncertainty: Uncertainty/disagreement value.
        lambda_val: Lambda uncertainty penalty value.
    
    Returns:
        Frame with text overlay.
    """
    # Convert to PIL for text rendering
    img = Image.fromarray(frame.astype(np.uint8))
    draw = ImageDraw.Draw(img)
    
    # Build text lines
    lines = []
    if overlay.show_step:
        lines.append(f"Step: {step}")
    if overlay.show_return:
        lines.append(f"Return: {cumulative_return:.1f}")
    if overlay.show_predicted_return:
        lines.append(f"Pred: {predicted_return:.1f}")
    if overlay.show_uncertainty:
        lines.append(f"Unc: {uncertainty:.4f}")
    if overlay.show_lambda:
        lines.append(f"λ: {lambda_val:.2f}")
    
    if not lines:
        return frame
    
    text = "\n".join(lines)
    
    # Try to use a monospace font, fall back to default
    try:
        font = ImageFont.truetype("DejaVuSansMono.ttf", overlay.font_size)
    except (OSError, IOError):
        try:
            font = ImageFont.truetype("Courier", overlay.font_size)
        except (OSError, IOError):
            font = ImageFont.load_default()
    
    # Calculate text size
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # Calculate position
    padding = 5
    if overlay.position == "top-left":
        x, y = padding, padding
    elif overlay.position == "top-right":
        x, y = frame.shape[1] - text_width - padding, padding
    elif overlay.position == "bottom-left":
        x, y = padding, frame.shape[0] - text_height - padding
    else:  # bottom-right
        x, y = frame.shape[1] - text_width - padding, frame.shape[0] - text_height - padding
    
    # Draw semi-transparent background
    bg_x0 = x - 2
    bg_y0 = y - 2
    bg_x1 = x + text_width + 2
    bg_y1 = y + text_height + 2
    draw.rectangle([bg_x0, bg_y0, bg_x1, bg_y1], fill=(0, 0, 0, 180))
    
    # Draw text
    draw.text((x, y), text, font=font, fill=(255, 255, 255))
    
    return np.array(img)


def record_episode(
    env,
    controller: Callable[[np.ndarray], np.ndarray],
    out_mp4: Optional[Union[str, Path]] = None,
    out_gif: Optional[Union[str, Path]] = None,
    max_steps: int = 1000,
    overlay: Optional[FrameOverlay] = None,
    controller_info_fn: Optional[Callable[[np.ndarray], Dict]] = None,
    fps: int = 30,
    gif_fps: int = 15,
) -> Dict:
    """
    Record an episode to MP4 and/or GIF.
    
    Args:
        env: Gymnasium environment with render_mode="rgb_array".
        controller: Function mapping observation -> action.
        out_mp4: Path for MP4 output (optional).
        out_gif: Path for GIF output (optional).
        max_steps: Maximum steps per episode.
        overlay: Frame overlay configuration.
        controller_info_fn: Optional function returning dict with
            'predicted_return', 'uncertainty' for overlays.
        fps: FPS for MP4.
        gif_fps: FPS for GIF.
    
    Returns:
        Dictionary with 'return', 'length', 'frames' count.
    """
    frames = []
    obs, info = env.reset()
    
    cumulative_return = 0.0
    step = 0
    done = False
    
    lambda_val = 0.0
    if hasattr(controller, 'lambda_uncertainty'):
        lambda_val = controller.lambda_uncertainty
    
    while not done and step < max_steps:
        # Render frame
        frame = env.render()
        
        # Get controller info for overlay
        predicted_return = 0.0
        uncertainty = 0.0
        if controller_info_fn is not None:
            try:
                info_dict = controller_info_fn(obs)
                predicted_return = info_dict.get('predicted_return', 0.0)
                uncertainty = info_dict.get('uncertainty', 0.0)
            except Exception:
                pass
        
        # Add overlay if configured
        if overlay is not None:
            frame = add_text_overlay(
                frame=frame,
                overlay=overlay,
                step=step,
                cumulative_return=cumulative_return,
                predicted_return=predicted_return,
                uncertainty=uncertainty,
                lambda_val=lambda_val,
            )
        
        frames.append(frame)
        
        # Step environment
        action = controller(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        cumulative_return += reward
        step += 1
    
    # Capture final frame
    frame = env.render()
    if overlay is not None:
        frame = add_text_overlay(
            frame=frame,
            overlay=overlay,
            step=step,
            cumulative_return=cumulative_return,
            predicted_return=0.0,
            uncertainty=0.0,
            lambda_val=lambda_val,
        )
    frames.append(frame)
    
    # Write MP4
    if out_mp4 is not None:
        out_mp4 = Path(out_mp4)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        
        if IMAGEIO_V3:
            iio.imwrite(str(out_mp4), frames, fps=fps, codec='libx264')
        else:
            with iio.get_writer(str(out_mp4), fps=fps, codec='libx264') as writer:
                for frame in frames:
                    writer.append_data(frame)
        
        print(f"Saved MP4: {out_mp4}")
    
    # Write GIF
    if out_gif is not None:
        out_gif = Path(out_gif)
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        
        # Subsample frames for GIF to reduce size
        step_size = max(1, fps // gif_fps)
        gif_frames = frames[::step_size]
        
        if IMAGEIO_V3:
            iio.imwrite(str(out_gif), gif_frames, duration=1000//gif_fps, loop=0)
        else:
            with iio.get_writer(str(out_gif), mode='I', duration=1.0/gif_fps) as writer:
                for frame in gif_frames:
                    writer.append_data(frame)
        
        print(f"Saved GIF: {out_gif}")
    
    return {
        "return": cumulative_return,
        "length": step,
        "num_frames": len(frames),
    }


def create_random_controller(action_dim: int, action_low: np.ndarray, action_high: np.ndarray):
    """Create a random action controller."""
    def controller(obs: np.ndarray) -> np.ndarray:
        return np.random.uniform(action_low, action_high)
    return controller


def create_mpc_controller(
    planner,
    lambda_uncertainty: float = 0.0,
):
    """
    Create an MPC controller wrapper.
    
    Args:
        planner: CEM-MPC planner instance.
        lambda_uncertainty: Uncertainty penalty coefficient.
    
    Returns:
        Controller function with lambda_uncertainty attribute.
    """
    # Update planner's lambda if supported
    if hasattr(planner, 'config') and hasattr(planner.config, 'lambda_uncertainty'):
        planner.config.lambda_uncertainty = lambda_uncertainty
    
    def controller(obs: np.ndarray) -> np.ndarray:
        # planner.plan() returns (action, info_dict)
        action, info = planner.plan(obs)
        return action
    
    controller.lambda_uncertainty = lambda_uncertainty
    return controller
