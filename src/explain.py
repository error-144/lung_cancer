import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional, Union
import os
from tqdm import tqdm

from model import create_model, LungDiseaseModel
from preprocessing import get_data_loaders

class GradCAM:
    def __init__(self, model: LungDiseaseModel, target_layer: str = 'backbone'):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        if target_layer == 'backbone':
            target = model.backbone
        elif target_layer == 'cbam':
            target = model.cbam
        else:
            raise ValueError(f"Unsupported target layer: {target_layer}")
            
        target.register_forward_hook(self._save_activation)
        target.register_backward_hook(self._save_gradient)
    
    def _save_activation(self, module, input, output):
        if isinstance(output, tuple):
            self.activations = output[0].detach()
        else:
            self.activations = output.detach()
    
    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self,
                    input_image: torch.Tensor,
                    target_class: Optional[int] = None) -> np.ndarray:
        """
        Generate class activation map
        
        Args:
            input_image: Input image tensor (1, C, H, W)
            target_class: Target class index (if None, uses predicted class)
            
        Returns:
            numpy array: Class activation map
        """
        # Forward pass
        model_output = self.model(input_image)
        logits = model_output['logits']
        
        if target_class is None:
            target_class = logits.argmax(dim=1)
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass
        class_loss = logits[0, target_class]
        class_loss.backward()
        
        # Generate CAM
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        for i in range(self.activations.size(1)):
            self.activations[:, i, :, :] *= pooled_gradients[i]
        
        heatmap = torch.mean(self.activations, dim=1).squeeze()
        heatmap = F.relu(heatmap)
        heatmap = F.interpolate(
            heatmap.unsqueeze(0).unsqueeze(0),
            size=(224, 224),
            mode='bilinear',
            align_corners=False
        ).squeeze().cpu().numpy()
        
        # Normalize heatmap
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        
        return heatmap

class ModelExplainer:
    def __init__(self,
                 model: LungDiseaseModel,
                 data_loader: DataLoader,
                 device: str = 'cuda',
                 output_dir: str = 'explanation_results'):
        """
        Initialize the explainer
        
        Args:
            model: Trained model
            data_loader: DataLoader for explanation
            device: Device to run explanations on
            output_dir: Directory to save explanation results
        """
        self.model = model.to(device)
        self.data_loader = data_loader
        self.device = device
        self.output_dir = output_dir
        
        # Initialize Grad-CAM
        self.grad_cam = GradCAM(model)
        
        os.makedirs(output_dir, exist_ok=True)
        
    def _overlay_heatmap(self,
                        image: np.ndarray,
                        heatmap: np.ndarray,
                        alpha: float = 0.4) -> np.ndarray:
        """Overlay heatmap on image"""
        # Convert heatmap to RGB
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        # Convert to RGB if necessary
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # Overlay
        overlayed = cv2.addWeighted(image, 1-alpha, heatmap, alpha, 0)
        return overlayed
    
    def visualize_attention(self,
                          image: torch.Tensor,
                          save_path: Optional[str] = None) -> Dict[str, np.ndarray]:
        """
        Visualize CBAM attention maps
        
        Args:
            image: Input image tensor (1, C, H, W)
            save_path: Path to save visualization
            
        Returns:
            dict: Dictionary containing attention maps
        """
        self.model.eval()
        with torch.no_grad():
            # Get model outputs
            outputs = self.model(image)
            
            # Get attention maps
            cbam_features = outputs['attended_features']
            
            # Channel attention visualization
            channel_attention = torch.mean(cbam_features, dim=1).squeeze()
            channel_attention = F.interpolate(
                channel_attention.unsqueeze(0).unsqueeze(0),
                size=(224, 224),
                mode='bilinear',
                align_corners=False
            ).squeeze().cpu().numpy()
            
            # Spatial attention visualization
            spatial_attention = torch.mean(cbam_features, dim=1).squeeze()
            spatial_attention = F.interpolate(
                spatial_attention.unsqueeze(0).unsqueeze(0),
                size=(224, 224),
                mode='bilinear',
                align_corners=False
            ).squeeze().cpu().numpy()
            
            # Normalize attention maps
            channel_attention = (channel_attention - channel_attention.min()) / (
                channel_attention.max() - channel_attention.min() + 1e-8
            )
            spatial_attention = (spatial_attention - spatial_attention.min()) / (
                spatial_attention.max() - spatial_attention.min() + 1e-8
            )
            
            attention_maps = {
                'channel_attention': channel_attention,
                'spatial_attention': spatial_attention
            }
            
            if save_path:
                # Create visualization figure
                fig, axes = plt.subplots(1, 2, figsize=(12, 6))
                
                # Plot channel attention
                axes[0].imshow(channel_attention, cmap='jet')
                axes[0].set_title('Channel Attention')
                axes[0].axis('off')
                
                # Plot spatial attention
                axes[1].imshow(spatial_attention, cmap='jet')
                axes[1].set_title('Spatial Attention')
                axes[1].axis('off')
                
                plt.tight_layout()
                plt.savefig(save_path)
                plt.close()
            
            return attention_maps
    
    def analyze_prototypes(self,
                         image: torch.Tensor,
                         save_dir: Optional[str] = None) -> Dict[str, np.ndarray]:
        """
        Analyze prototype activations
        
        Args:
            image: Input image tensor (1, C, H, W)
            save_dir: Directory to save prototype visualizations
            
        Returns:
            dict: Dictionary containing prototype analysis results
        """
        self.model.eval()
        with torch.no_grad():
            # Get model outputs
            outputs = self.model(image)
            
            # Get prototype similarities
            similarities = outputs['prototype_similarities'].squeeze()
            
            # Get top k most similar prototypes
            k = min(3, similarities.size(1))
            top_k_values, top_k_indices = torch.topk(similarities, k=k, dim=1)
            
            results = {
                'similarities': similarities.cpu().numpy(),
                'top_k_values': top_k_values.cpu().numpy(),
                'top_k_indices': top_k_indices.cpu().numpy()
            }
            
            if save_dir:
                # Plot similarity heatmap
                plt.figure(figsize=(10, 6))
                plt.imshow(similarities.cpu().numpy(), cmap='viridis')
                plt.colorbar(label='Similarity')
                plt.xlabel('Prototype Index')
                plt.ylabel('Class')
                plt.title('Prototype Similarities')
                plt.savefig(os.path.join(save_dir, 'prototype_similarities.png'))
                plt.close()
            
            return results
    
    def explain_prediction(self,
                         image: torch.Tensor,
                         target_class: Optional[int] = None,
                         save_dir: Optional[str] = None) -> Dict[str, np.ndarray]:
        """
        Generate comprehensive explanation for a prediction
        
        Args:
            image: Input image tensor (1, C, H, W)
            target_class: Target class index
            save_dir: Directory to save explanations
            
        Returns:
            dict: Dictionary containing all explanation components
        """
        # Move image to device
        image = image.to(self.device)
        
        # Generate Grad-CAM
        cam = self.grad_cam.generate_cam(image, target_class)
        
        # Get attention maps
        attention_maps = self.visualize_attention(
            image,
            save_path=os.path.join(save_dir, 'attention_maps.png') if save_dir else None
        )
        
        # Analyze prototypes
        prototype_analysis = self.analyze_prototypes(
            image,
            save_dir=save_dir
        )
        
        # Get model prediction and uncertainty
        with torch.no_grad():
            outputs = self.model(image)
            prediction = outputs['logits'].argmax(dim=1).item()
            uncertainty = outputs['uncertainty'].item()
        
        # Combine all explanations
        explanations = {
            'grad_cam': cam,
            'attention_maps': attention_maps,
            'prototype_analysis': prototype_analysis,
            'prediction': prediction,
            'uncertainty': uncertainty
        }
        
        if save_dir:
            # Save Grad-CAM visualization
            original_img = image.squeeze().cpu().numpy().transpose(1, 2, 0)
            original_img = (original_img * 255).astype(np.uint8)
            
            cam_overlay = self._overlay_heatmap(original_img, cam)
            cv2.imwrite(
                os.path.join(save_dir, 'grad_cam.png'),
                cv2.cvtColor(cam_overlay, cv2.COLOR_RGB2BGR)
            )
            
            # Save explanation summary
            with open(os.path.join(save_dir, 'explanation.txt'), 'w') as f:
                f.write(f"Predicted class: {prediction}\n")
                f.write(f"Uncertainty: {uncertainty:.4f}\n")
                f.write("\nTop prototype similarities:\n")
                for class_idx in range(prototype_analysis['top_k_values'].shape[0]):
                    f.write(f"\nClass {class_idx}:\n")
                    for k in range(prototype_analysis['top_k_values'].shape[1]):
                        f.write(f"  Prototype {prototype_analysis['top_k_indices'][class_idx, k]}: "
                               f"{prototype_analysis['top_k_values'][class_idx, k]:.4f}\n")
        
        return explanations
    
    def batch_explain(self,
                     num_samples: int = 10,
                     save_dir: Optional[str] = None) -> List[Dict[str, np.ndarray]]:
        """
        Generate explanations for a batch of samples
        
        Args:
            num_samples: Number of samples to explain
            save_dir: Directory to save explanations
            
        Returns:
            list: List of explanation dictionaries
        """
        explanations = []
        
        for i, (images, labels) in enumerate(self.data_loader):
            if i >= num_samples:
                break
                
            # Create sample directory
            sample_dir = os.path.join(save_dir, f'sample_{i}') if save_dir else None
            if sample_dir:
                os.makedirs(sample_dir, exist_ok=True)
            
            # Generate explanations
            explanation = self.explain_prediction(
                images[0].unsqueeze(0),
                target_class=labels[0].item(),
                save_dir=sample_dir
            )
            
            explanations.append(explanation)
        
        return explanations

def main():
    # Configuration
    config = {
        'data_dir': '../data',
        'num_classes': 5,  # Update based on your dataset
        'num_prototypes': 10,
        'checkpoint_path': 'checkpoints/best.pth',
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'output_dir': 'explanation_results'
    }
    
    # Load data
    _, _, test_loader = get_data_loaders(
        data_dir=config['data_dir']
    )
    
    # Create and load model
    model = create_model(
        num_classes=config['num_classes'],
        num_prototypes=config['num_prototypes']
    )
    
    checkpoint = torch.load(config['checkpoint_path'])
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create explainer
    explainer = ModelExplainer(
        model=model,
        data_loader=test_loader,
        device=config['device'],
        output_dir=config['output_dir']
    )
    
    # Generate explanations for a batch of samples
    explanations = explainer.batch_explain(
        num_samples=5,
        save_dir=config['output_dir']
    )
    
    print(f"Generated explanations for {len(explanations)} samples")
    print(f"Results saved to: {config['output_dir']}")

if __name__ == "__main__":
    main()
