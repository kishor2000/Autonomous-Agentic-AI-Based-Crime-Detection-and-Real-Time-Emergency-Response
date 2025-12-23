"""
Vision Language Model module for image description.
Uses Ollama to generate descriptions of images.
"""
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from PIL import Image
import base64
from io import BytesIO
from typing import List, Dict


class VLMProcessor:
    """Processes images using Vision Language Model via Ollama."""
    
    def __init__(self, model_name: str = "gemma3:27b", temperature: float = 0.7):
        """
        Initialize VLM processor.
        
        Args:
            model_name: Ollama model name (should support vision)
            temperature: Temperature for generation
        """
        self.model = ChatOllama(
            model=model_name,
            temperature=temperature,
        )
        self.model_name = model_name
    
    def describe_image(self, image_data_url: str, prompt: str = "Describe this image in detail.") -> str:
        """
        Generate description for a single image.
        
        Args:
            image_data_url: Base64 encoded image as data URL
            prompt: Prompt for the VLM
        
        Returns:
            Description text
        """
        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": image_data_url,
                },
            ]
        )
        
        response = self.model.invoke([message])
        return response.content
    
    def describe_frames(self, frames: List[Dict], prompt: str = None) -> List[Dict]:
        """
        Generate descriptions for multiple frames.
        
        Args:
            frames: List of frame dictionaries with 'image_data_url' key
            prompt: Optional custom prompt (default: detailed description)
        
        Returns:
            List of frame dictionaries with added 'description' field
        """
        import sys
        if prompt is None:
            prompt = "Describe this image in detail, focusing on any anomalies, suspicious activities, or notable events."
        
        results = []
        for i, frame in enumerate(frames):
            try:
                sys.stderr.write(f"Processing frame {i+1}/{len(frames)}...\n")
                sys.stderr.flush()
                description = self.describe_image(frame["image_data_url"], prompt)
                frame_with_desc = frame.copy()
                frame_with_desc["description"] = description
                results.append(frame_with_desc)
            except Exception as e:
                sys.stderr.write(f"Error describing frame {i+1}: {str(e)}\n")
                sys.stderr.flush()
                # Still add the frame but with error description
                frame_with_desc = frame.copy()
                frame_with_desc["description"] = f"Error: {str(e)}"
                results.append(frame_with_desc)
        
        return results

