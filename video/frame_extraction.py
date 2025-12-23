"""
Frame extraction module for video processing.
Extracts top K frames from a video based on anomaly scores.
"""
import cv2
import torch
import clip
from PIL import Image
import numpy as np
from tqdm import tqdm
import os
import tempfile
from typing import List, Dict, Tuple
import base64
from io import BytesIO


class FrameExtractor:
    """Extracts frames from video using CLIP-based anomaly detection."""
    
    def __init__(self, device: str = None):
        """Initialize the frame extractor with CLIP model."""
        import sys
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        sys.stderr.write(f"Using device: {self.device}\n")
        sys.stderr.flush()
        
        # Load CLIP
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        
        # Define prompts
        self.anomaly_prompts = [
            "physical abuse of a person", "someone being beaten or abused",
            "child abuse", "domestic violence", "elder abuse",
            "police arresting someone", "handcuffing a suspect",
            "person being detained by police", "cops putting someone in handcuffs",
            "arson, someone setting fire intentionally",
            "person lighting a building on fire", "fire started deliberately",
            "arsonist with gasoline", "physical assault",
            "person attacking another violently", "beating someone up",
            "street assault", "aggressive physical attack",
            "burglary in progress", "burglar breaking into house",
            "someone climbing through window at night", "home invasion",
            "thief entering building", "explosion occurring", "bomb explosion",
            "large blast or detonation", "fireball and explosion",
            "explosive device going off", "people fighting violently",
            "street fight", "group brawl",
            "physical fight between multiple people",
            "punching and kicking in fight", "car crash", "traffic accident",
            "vehicle collision", "car accident on road",
            "wrecked cars after crash", "severe road accident",
            "armed robbery", "robbery in progress", "masked robber with gun",
            "holdup at store", "street mugging", "gun shooting",
            "person firing a gun", "active shooter", "gunfire in public",
            "someone shooting a firearm", "shoplifting in store",
            "person stealing from shop", "thief hiding items in bag",
            "stealing merchandise in retail store", "stealing a bag",
            "pickpocketing", "theft of property",
            "someone stealing a phone or wallet", "car being stolen",
            "vandalism in progress", "person smashing car windows",
            "spraying graffiti illegally", "destroying public property",
            "breaking windows intentionally"
        ]
        
        self.normal_prompts = [
            "normal daily scene", "peaceful street with people walking",
            "calm urban environment", "people shopping normally",
            "regular traffic with no accident", "ordinary surveillance footage",
            "crowd behaving normally", "safe and calm public area",
            "no crime or violence", "peaceful daily activity"
        ]
        
        # Encode prompts
        all_texts = self.anomaly_prompts + self.normal_prompts
        text_tokens = clip.tokenize(all_texts).to(self.device)
        
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        self.anomaly_features = text_features[:-len(self.normal_prompts)]
        self.normal_features = text_features[-len(self.normal_prompts):]
    
    def extract_frames(
        self,
        video_path: str,
        k: int = 2,
        sample_rate_sec: float = 0.5,
        smooth_window: int = 7,
        output_dir: str = None
    ) -> Dict:
        """
        Extract top K frames from video based on anomaly scores.
        
        Args:
            video_path: Path to input video file
            k: Number of top frames to extract
            sample_rate_sec: Sampling rate in seconds
            smooth_window: Smoothing window size
            output_dir: Directory to save frames (optional)
        
        Returns:
            Dictionary with extracted frames, scores, and metadata
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_skip = max(1, int(round(fps * sample_rate_sec)))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        scores = []
        timestamps = []
        saved_frames = []
        
        idx = 0
        pbar = tqdm(total=total_frames, desc="Processing frames")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if idx % frame_skip == 0:
                pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                img_input = self.preprocess(pil_img).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    img_feat = self.model.encode_image(img_input)
                    img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
                    
                    anomaly_sim = (img_feat @ self.anomaly_features.T).max().item()
                    normal_sim = (img_feat @ self.normal_features.T).max().item()
                    
                    score = anomaly_sim - normal_sim
                
                scores.append(score)
                timestamps.append(idx / fps)
                saved_frames.append(frame.copy())
            
            idx += 1
            pbar.update(1)
        
        pbar.close()
        cap.release()
        
        # Smooth scores
        kernel = np.ones(smooth_window) / smooth_window
        scores_smooth = np.convolve(scores, kernel, mode='same')
        
        # Get top K frames
        scored_frames = list(zip(scores_smooth, saved_frames, timestamps))
        scored_frames.sort(key=lambda x: x[0], reverse=True)
        top_k_frames = scored_frames[:k]
        
        # Convert frames to base64 for MCP
        frame_data = []
        for i, (score, frame, ts) in enumerate(top_k_frames):
            # Convert frame to PIL Image
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            # Convert to base64
            buffered = BytesIO()
            pil_img.save(buffered, format="PNG")
            img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
            
            frame_data.append({
                "index": i + 1,
                "score": float(score),
                "timestamp": float(ts),
                "image_base64": img_base64,
                "image_data_url": f"data:image/png;base64,{img_base64}"
            })
            
            # Save to disk if output_dir provided
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
                filename = os.path.join(
                    output_dir,
                    f"frame_{i+1:02d}_score_{score:+.3f}_at_{ts:.1f}s.jpg"
                )
                cv2.imwrite(filename, frame)
        
        return {
            "frames": frame_data,
            "total_frames_processed": len(saved_frames),
            "fps": float(fps),
            "video_path": video_path
        }

