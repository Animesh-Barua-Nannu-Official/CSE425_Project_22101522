import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import yaml
from tqdm import tqdm
import os
from datetime import datetime

from data_loader import HybridMusicDataset
from vae_models import BasicVAE, ConvVAE, BetaVAE, MultiModalVAE
from clustering import MusicClustering, HybridClustering
from evaluation import ClusterEvaluator, VAEEvaluator
from visualization import ClusterVisualizer, TrainingVisualizer
from utils import seed_everything, create_directories

class VAETrainer:
    """Main trainer for VAE models"""
    
    def __init__(self, config_path='config/params.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Set random seeds
        seed_everything(self.config['training']['seed'])
        
        # Setup device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Create directories
        self.exp_name = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.exp_dir = os.path.join('experiments', self.exp_name)
        create_directories(self.exp_dir, 
                          os.path.join(self.exp_dir, 'models'),
                          os.path.join(self.exp_dir, 'visualizations'),
                          os.path.join(self.exp_dir, 'results'))
        
        # Initialize TensorBoard
        self.writer = SummaryWriter(log_dir=os.path.join(self.exp_dir, 'logs'))
        
        # Load data
        self.load_data()
        
        # Initialize model
        self.model = self.initialize_model()
        
        # Initialize optimizer
        self.optimizer = optim.Adam(self.model.parameters(), 
                                   lr=self.config['training']['learning_rate'])
        
        # Training tracking
        self.train_losses = []
        self.val_losses = []
        self.bce_losses = []
        self.kld_losses = []
        
    def load_data(self):
        """Load and prepare datasets"""
        print("Loading dataset...")
        
        # Create dataset
        self.dataset = HybridMusicDataset(
            audio_dir=self.config['data']['audio_dir'],
            sr=self.config['data']['sample_rate'],
            duration=self.config['data']['duration'],
            max_files=self.config['data']['max_files'],
            feature_type=self.config['data']['feature_type']
        )
        
        # Split into train/val
        train_size = int(0.8 * len(self.dataset))
        val_size = len(self.dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            self.dataset, [train_size, val_size]
        )
        
        # Create dataloaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=4
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=False,
            num_workers=4
        )
        
        print(f"Dataset loaded: {len(self.dataset)} samples")
        print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
        
    def initialize_model(self):
        """Initialize VAE model based on config"""
        model_type = self.config['model']['type']
        
        if model_type == 'basic':
            # Get input dimension from a sample
            sample = self.dataset[0]['features']
            input_dim = sample.view(-1).shape[0]
            
            model = BasicVAE(
                input_dim=input_dim,
                latent_dim=self.config['model']['latent_dim'],
                hidden_dims=self.config['model']['hidden_dims']
            )
            
        elif model_type == 'conv':
            # Infer input shape from a dataset sample. Dataset `features` can be
            # 2D (freq, time) or 3D (channels, freq, time). Normalize to
            # (C, H, W) for ConvVAE.
            sample = self.dataset[0]['features']
            if sample.dim() == 2:
                input_shape = (1, int(sample.shape[0]), int(sample.shape[1]))
            elif sample.dim() == 3:
                input_shape = (int(sample.shape[0]), int(sample.shape[1]), int(sample.shape[2]))
            else:
                raise ValueError(f"Unsupported sample feature shape: {sample.shape}")

            model = ConvVAE(
                input_shape=input_shape,
                latent_dim=self.config['model']['latent_dim']
            )
            
        elif model_type == 'beta':
            sample = self.dataset[0]['features']
            input_dim = sample.view(-1).shape[0]
            
            model = BetaVAE(
                input_dim=input_dim,
                latent_dim=self.config['model']['latent_dim'],
                beta=self.config['model']['beta']
            )
            
        elif model_type == 'multimodal':
            # For multimodal, need lyrics dimension
            model = MultiModalVAE(
                audio_dim=self.config['model']['audio_dim'],
                lyrics_dim=self.config['model']['lyrics_dim'],
                latent_dim=self.config['model']['latent_dim']
            )
            
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        return model.to(self.device)
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        train_loss = 0
        train_bce = 0
        train_kld = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch_idx, batch in enumerate(pbar):
            features = batch['features']
            # Ensure features are 4D: (B, C, H, W). If dataset provides (B, H, W)
            # add a channel dim.
            if features.dim() == 3:
                features = features.unsqueeze(1)
            features = features.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            recon_batch, mu, logvar = self.model(features)
            
            # Calculate loss
            if hasattr(self.model, 'loss_function'):
                loss, bce, kld = self.model.loss_function(recon_batch, features, mu, logvar)
            else:
                # Match reconstruction spatial dims to input (for conv models)
                if recon_batch.shape != features.shape:
                    if recon_batch.dim() == 4 and features.dim() == 4:
                        # Interpolate recon to match spatial dims of features
                        target_size = features.shape[2:]
                        recon_batch = F.interpolate(recon_batch, size=target_size, mode='bilinear', align_corners=False)
                    # Now flatten both to (B, -1) for loss
                    recon_flat = recon_batch.view(recon_batch.size(0), -1)
                    target_flat = features.view(features.size(0), -1)
                    bce = F.mse_loss(recon_flat, target_flat, reduction='sum')
                else:
                    bce = F.mse_loss(recon_batch, features, reduction='sum')

                kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                loss = bce + kld
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Accumulate losses
            train_loss += loss.item()
            train_bce += bce.item()
            train_kld += kld.item()
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item()/len(features):.4f}',
                'BCE': f'{bce.item()/len(features):.4f}',
                'KLD': f'{kld.item()/len(features):.4f}'
            })
        
        # Average losses
        avg_loss = train_loss / len(self.train_loader.dataset)
        avg_bce = train_bce / len(self.train_loader.dataset)
        avg_kld = train_kld / len(self.train_loader.dataset)
        
        return avg_loss, avg_bce, avg_kld
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        val_loss = 0
        val_bce = 0
        val_kld = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                features = batch['features']
                if features.dim() == 3:
                    features = features.unsqueeze(1)
                features = features.to(self.device)
                
                recon_batch, mu, logvar = self.model(features)
                
                if hasattr(self.model, 'loss_function'):
                    loss, bce, kld = self.model.loss_function(recon_batch, features, mu, logvar)
                else:
                    if recon_batch.shape != features.shape:
                        if recon_batch.dim() == 4 and features.dim() == 4:
                            target_size = features.shape[2:]
                            recon_batch = F.interpolate(recon_batch, size=target_size, mode='bilinear', align_corners=False)
                        recon_flat = recon_batch.view(recon_batch.size(0), -1)
                        target_flat = features.view(features.size(0), -1)
                        bce = F.mse_loss(recon_flat, target_flat, reduction='sum')
                    else:
                        bce = F.mse_loss(recon_batch, features, reduction='sum')

                    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                    loss = bce + kld
                
                val_loss += loss.item()
                val_bce += bce.item()
                val_kld += kld.item()
        
        avg_loss = val_loss / len(self.val_loader.dataset)
        avg_bce = val_bce / len(self.val_loader.dataset)
        avg_kld = val_kld / len(self.val_loader.dataset)
        
        return avg_loss, avg_bce, avg_kld
    
    def train(self):
        """Main training loop"""
        print(f"\nStarting training for {self.config['training']['epochs']} epochs")
        print(f"Model: {self.config['model']['type']}")
        print(f"Latent dim: {self.config['model']['latent_dim']}")
        
        best_val_loss = float('inf')
        
        for epoch in range(1, self.config['training']['epochs'] + 1):
            # Train
            train_loss, train_bce, train_kld = self.train_epoch(epoch)
            self.train_losses.append(train_loss)
            self.bce_losses.append(train_bce)
            self.kld_losses.append(train_kld)
            
            # Validate
            val_loss, val_bce, val_kld = self.validate()
            self.val_losses.append(val_loss)
            
            # Log to TensorBoard
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('BCE/train', train_bce, epoch)
            self.writer.add_scalar('KLD/train', train_kld, epoch)
            
            # Print progress
            print(f"\nEpoch {epoch}/{self.config['training']['epochs']}:")
            print(f"  Train Loss: {train_loss:.4f} (BCE: {train_bce:.4f}, KLD: {train_kld:.4f})")
            print(f"  Val Loss: {val_loss:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_model('best_model.pth')
                print(f"  Saved best model with val loss: {val_loss:.4f}")
            
            # Save checkpoint
            if epoch % self.config['training']['save_interval'] == 0:
                self.save_model(f'model_epoch_{epoch}.pth')
        
        # Save final model
        self.save_model('final_model.pth')
        
        # Plot training history
        self.plot_training_history()
        
        print("\nTraining completed!")
    
    def extract_and_cluster(self):
        """Extract latent features and perform clustering"""
        print("\nExtracting latent features...")
        
        # Extract features
        latent_features, mus, logvars, filenames = VAEEvaluator.extract_latent_features(
            self.model, self.val_loader, self.device
        )
        
        print(f"Extracted {len(latent_features)} latent features")
        
        # Perform clustering
        clustering = MusicClustering(
            n_clusters=self.config['clustering']['n_clusters']
        )
        
        # Find optimal clusters
        print("\nFinding optimal number of clusters...")
        inertias, silhouette_scores = clustering.find_optimal_clusters(
            latent_features, 
            max_clusters=15
        )
        
        # Choose best k based on silhouette
        optimal_k = np.argmax(silhouette_scores) + 2  # +2 because range starts at 2
        print(f"Optimal number of clusters: {optimal_k}")
        
        # Perform clustering with optimal k
        labels = clustering.kmeans_cluster(latent_features, n_clusters=optimal_k)
        
        # Evaluate clustering
        print("\nEvaluating clustering...")
        evaluator = ClusterEvaluator()
        metrics = evaluator.calculate_all_metrics(latent_features, labels)
        
        print("\nClustering Metrics:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        # Visualize
        print("\nCreating visualizations...")
        visualizer = ClusterVisualizer()
        
        # Latent space visualization
        fig, reduced = visualizer.plot_latent_space(
            latent_features, labels, method='umap',
            title=f"VAE Latent Space - {self.config['model']['type']}"
        )
        fig.savefig(os.path.join(self.exp_dir, 'visualizations', 'latent_space.png'))
        
        # Cluster distribution
        fig2 = visualizer.plot_cluster_distribution(
            labels, title=f"Cluster Distribution - {self.config['model']['type']}"
        )
        fig2.savefig(os.path.join(self.exp_dir, 'visualizations', 'cluster_distribution.png'))
        
        # Interactive plot
        fig3 = visualizer.plot_interactive_latent_space(
            latent_features, labels, filenames,
            title=f"Interactive Latent Space - {self.config['model']['type']}"
        )
        fig3.write_html(os.path.join(self.exp_dir, 'visualizations', 'interactive_latent.html'))
        
        # Save results
        results = {
            'latent_features': latent_features,
            'labels': labels,
            'filenames': filenames,
            'metrics': metrics,
            'optimal_k': optimal_k
        }
        
        np.save(os.path.join(self.exp_dir, 'results', 'clustering_results.npy'), results)
        
        # Save metrics to CSV
        import pandas as pd
        metrics_df = pd.DataFrame([metrics])
        metrics_df.to_csv(os.path.join(self.exp_dir, 'results', 'metrics.csv'))
        
        return results
    
    def compare_with_baselines(self, latent_features):
        """Compare VAE clustering with baseline methods"""
        print("\nComparing with baseline methods...")
        
        # Prepare features for comparison
        sample_features = []
        for batch in self.val_loader:
            batch_features = batch['features'].numpy()
            features = batch_features.reshape(batch_features.shape[0], -1)
            sample_features.append(features)
        
        sample_features = np.vstack(sample_features)
        
        # Methods to compare
        methods = {
            'VAE': latent_features,
            'PCA': None,
            'Raw Features': sample_features
        }
        
        # Apply PCA
        from sklearn.decomposition import PCA
        pca = PCA(n_components=self.config['model']['latent_dim'])
        methods['PCA'] = pca.fit_transform(sample_features)
        
        # Perform clustering for each method
        all_labels = {}
        clustering = MusicClustering(
            n_clusters=self.config['clustering']['n_clusters']
        )
        
        for method_name, features in methods.items():
            if features is not None:
                labels = clustering.kmeans_cluster(features)
                all_labels[method_name] = labels
        
        # Evaluate and compare
        evaluator = ClusterEvaluator()
        comparison_df = evaluator.compare_methods(methods, all_labels)
        
        # Save comparison results
        comparison_df.to_csv(os.path.join(self.exp_dir, 'results', 'method_comparison.csv'))
        
        # Visualize comparison
        evaluator.visualize_metrics_comparison(
            comparison_df,
            save_path=os.path.join(self.exp_dir, 'visualizations', 'method_comparison.png')
        )
        
        return comparison_df
    
    def save_model(self, filename):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
        
        path = os.path.join(self.exp_dir, 'models', filename)
        torch.save(checkpoint, path)
    
    def plot_training_history(self):
        """Plot and save training history"""
        visualizer = TrainingVisualizer()
        fig = visualizer.plot_training_history(
            self.train_losses, self.val_losses,
            self.bce_losses, self.kld_losses
        )
        
        fig.savefig(os.path.join(self.exp_dir, 'visualizations', 'training_history.png'))
    
    def run_full_pipeline(self):
        """Run complete pipeline: train, extract, cluster, evaluate"""
        # Train VAE
        self.train()
        
        # Extract features and cluster
        results = self.extract_and_cluster()
        
        # Compare with baselines
        comparison = self.compare_with_baselines(results['latent_features'])
        
        print(f"\nExperiment completed! Results saved in: {self.exp_dir}")
        
        return results, comparison

def main():
    """Main function to run the pipeline"""
    import os
    # Change to project root directory
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(project_root)
    
    # Easy Task
    print("=" * 60)
    print("EASY TASK: Basic VAE + K-Means")
    print("=" * 60)
    
    easy_config = {
        'data': {'audio_dir': 'data/audio/', 'sample_rate': 22050, 'duration': 30, 'max_files': 1000, 'feature_type': 'mfcc'},
        'model': {'type': 'basic', 'latent_dim': 32, 'hidden_dims': [128, 64]},
        'training': {'epochs': 5, 'batch_size': 32, 'learning_rate': 1e-3, 'seed': 42, 'save_interval': 10},
        'clustering': {'n_clusters': 8, 'methods': ['kmeans']},
        'evaluation': {'metrics': ['silhouette', 'calinski_harabasz']}
    }
    
    # Save config
    import yaml
    with open('config/easy_task.yaml', 'w') as f:
        yaml.dump(easy_config, f)
    
    # Train easy task
    easy_trainer = VAETrainer('config/easy_task.yaml')
    easy_results = easy_trainer.run_full_pipeline()
    
    # Medium Task
    print("\n" + "=" * 60)
    print("MEDIUM TASK: ConvVAE + Multiple Clustering Methods")
    print("=" * 60)
    
    medium_config = {
        'data': {'audio_dir': 'data/audio/', 'sample_rate': 22050, 'duration': 30, 'max_files': 1000, 'feature_type': 'mfcc'},
        'model': {'type': 'conv', 'latent_dim': 64},
        'training': {'epochs': 5, 'batch_size': 16, 'learning_rate': 1e-4, 'seed': 42, 'save_interval': 10},
        'clustering': {'n_clusters': 10, 'methods': ['kmeans', 'hierarchical']},
        'evaluation': {'metrics': ['silhouette', 'calinski_harabasz', 'davies_bouldin']}
    }
    
    with open('config/medium_task.yaml', 'w') as f:
        yaml.dump(medium_config, f)
    
    # Train medium task
    medium_trainer = VAETrainer('config/medium_task.yaml')
    medium_results = medium_trainer.run_full_pipeline()
    
    # Hard Task
    print("\n" + "=" * 60)
    print("HARD TASK: Beta-VAE + Multi-modal Clustering")
    print("=" * 60)
    
    hard_config = {
        'data': {'audio_dir': 'data/audio/', 'sample_rate': 22050, 'duration': 30, 'max_files': 1000, 'feature_type': 'mfcc'},
        'model': {'type': 'beta', 'latent_dim': 64, 'beta': 4.0},
        'training': {'epochs': 5, 'batch_size': 32, 'learning_rate': 1e-4, 'seed': 42, 'save_interval': 10},
        'clustering': {'n_clusters': 12, 'methods': ['kmeans', 'hierarchical', 'dbscan']},
        'evaluation': {'metrics': ['silhouette', 'calinski_harabasz', 'davies_bouldin', 'ari', 'nmi']}
    }
    
    with open('config/hard_task.yaml', 'w') as f:
        yaml.dump(hard_config, f)
    
    # Train hard task
    hard_trainer = VAETrainer('config/hard_task.yaml')
    hard_results = hard_trainer.run_full_pipeline()
    
    print("\n" + "=" * 60)
    print("ALL TASKS COMPLETED!")
    print("=" * 60)

if __name__ == "__main__":
    main()