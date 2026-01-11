import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.manifold import TSNE
import umap
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class ClusterVisualizer:
    """Visualization tools for clustering results"""
    
    def __init__(self, figsize=(10, 8), style='seaborn-v0_8'):
        self.figsize = figsize
        plt.style.use(style)
        sns.set_palette("husl")
        
    def plot_latent_space(self, latent_features, labels=None, 
                         method='tsne', title="Latent Space Visualization"):
        """Visualize latent space with dimensionality reduction"""
        
        # Reduce dimensions
        if method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42, perplexity=30)
            reduced = reducer.fit_transform(latent_features)
        elif method == 'umap':
            reducer = umap.UMAP(n_components=2, random_state=42)
            reduced = reducer.fit_transform(latent_features)
        elif method == 'pca':
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=2, random_state=42)
            reduced = reducer.fit_transform(latent_features)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        if labels is not None:
            scatter = ax.scatter(reduced[:, 0], reduced[:, 1], 
                               c=labels, cmap='viridis', 
                               alpha=0.6, s=50)
            plt.colorbar(scatter, label='Cluster')
        else:
            ax.scatter(reduced[:, 0], reduced[:, 1], 
                      alpha=0.6, s=50)
        
        ax.set_xlabel(f'{method.upper()} Component 1')
        ax.set_ylabel(f'{method.upper()} Component 2')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        return fig, reduced
    
    def plot_cluster_distribution(self, labels, true_labels=None, 
                                 title="Cluster Distribution"):
        """Plot distribution of samples across clusters"""
        
        unique_labels, counts = np.unique(labels, return_counts=True)
        
        fig, axes = plt.subplots(1, 2 if true_labels is not None else 1, 
                                figsize=self.figsize)
        
        if true_labels is not None:
            ax1, ax2 = axes
        else:
            ax1 = axes
        
        # Plot cluster sizes
        bars = ax1.bar(range(len(unique_labels)), counts)
        ax1.set_xlabel('Cluster')
        ax1.set_ylabel('Number of Samples')
        ax1.set_title('Cluster Sizes')
        ax1.set_xticks(range(len(unique_labels)))
        ax1.set_xticklabels([f'Cluster {l}' for l in unique_labels])
        
        # Add count labels on bars
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{count}', ha='center', va='bottom')
        
        if true_labels is not None:
            # Plot cluster purity
            from src.evaluation import ClusterEvaluator
            evaluator = ClusterEvaluator(true_labels)
            contingency = np.zeros((len(unique_labels), 
                                   len(np.unique(true_labels))))
            
            for pred, true in zip(labels, true_labels):
                contingency[pred, true] += 1
            
            purity = np.max(contingency, axis=1) / np.sum(contingency, axis=1)
            
            ax2.bar(range(len(unique_labels)), purity)
            ax2.set_xlabel('Cluster')
            ax2.set_ylabel('Purity')
            ax2.set_title('Cluster Purity')
            ax2.set_ylim([0, 1])
            ax2.set_xticks(range(len(unique_labels)))
            ax2.set_xticklabels([f'Cluster {l}' for l in unique_labels])
        
        plt.suptitle(title)
        plt.tight_layout()
        
        return fig
    
    def plot_interactive_latent_space(self, latent_features, labels, filenames=None,
                                     title="Interactive Latent Space"):
        """Create interactive 3D plot of latent space"""
        
        # Reduce to 3D for interactive visualization
        reducer = umap.UMAP(n_components=3, random_state=42)
        reduced_3d = reducer.fit_transform(latent_features)
        
        if filenames is None:
            filenames = [f'Sample {i}' for i in range(len(labels))]
        
        fig = go.Figure(data=[go.Scatter3d(
            x=reduced_3d[:, 0],
            y=reduced_3d[:, 1],
            z=reduced_3d[:, 2],
            mode='markers',
            marker=dict(
                size=5,
                color=labels,
                colorscale='Viridis',
                opacity=0.8,
                colorbar=dict(title='Cluster')
            ),
            text=filenames,
            hovertemplate='<b>%{text}</b><br>' +
                         'X: %{x:.2f}<br>' +
                         'Y: %{y:.2f}<br>' +
                         'Z: %{z:.2f}<br>' +
                         'Cluster: %{marker.color}<extra></extra>'
        )])
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='UMAP 1',
                yaxis_title='UMAP 2',
                zaxis_title='UMAP 3'
            ),
            width=1000,
            height=800
        )
        
        return fig
    
    def plot_reconstruction_comparison(self, original, reconstructed, 
                                      n_examples=5, figsize=(15, 6)):
        """Plot original vs reconstructed samples"""
        
        fig, axes = plt.subplots(2, n_examples, figsize=figsize)
        
        for i in range(n_examples):
            # Plot original
            if original[i].ndim == 2:  # Spectrogram
                axes[0, i].imshow(original[i], aspect='auto', cmap='viridis')
                axes[0, i].set_title(f'Original {i+1}')
            else:  # Waveform
                axes[0, i].plot(original[i])
                axes[0, i].set_title(f'Original {i+1}')
            
            # Plot reconstruction
            if reconstructed[i].ndim == 2:
                axes[1, i].imshow(reconstructed[i], aspect='auto', cmap='viridis')
                axes[1, i].set_title(f'Reconstructed {i+1}')
            else:
                axes[1, i].plot(reconstructed[i])
                axes[1, i].set_title(f'Reconstructed {i+1}')
        
        plt.suptitle('Original vs Reconstructed Samples')
        plt.tight_layout()
        
        return fig

class TrainingVisualizer:
    """Visualize training progress and metrics"""
    
    @staticmethod
    def plot_training_history(train_losses, val_losses=None, 
                             bce_losses=None, kld_losses=None):
        """Plot training history"""
        
        fig, axes = plt.subplots(1, 3 if (bce_losses and kld_losses) else 1, 
                                figsize=(15, 5))
        
        if bce_losses and kld_losses:
            ax1, ax2, ax3 = axes
        else:
            ax1 = axes
        
        # Plot total loss
        epochs = range(1, len(train_losses) + 1)
        ax1.plot(epochs, train_losses, 'b-', label='Training Loss')
        if val_losses:
            ax1.plot(epochs, val_losses, 'r-', label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        if bce_losses and kld_losses:
            # Plot BCE loss
            ax2.plot(epochs, bce_losses, 'g-', label='BCE Loss')
            ax2.set_title('Reconstruction Loss (BCE)')
            ax2.set_xlabel('Epochs')
            ax2.set_ylabel('BCE Loss')
            ax2.grid(True, alpha=0.3)
            
            # Plot KLD loss
            ax3.plot(epochs, kld_losses, 'm-', label='KLD Loss')
            ax3.set_title('KL Divergence Loss')
            ax3.set_xlabel('Epochs')
            ax3.set_ylabel('KLD Loss')
            ax3.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig