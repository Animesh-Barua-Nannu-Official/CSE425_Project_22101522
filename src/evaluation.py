import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.metrics import davies_bouldin_score, adjusted_rand_score
from sklearn.metrics import normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
import pandas as pd
from prettytable import PrettyTable

class ClusterEvaluator:
    """Comprehensive clustering evaluation with all required metrics"""
    
    def __init__(self, true_labels=None):
        """
        Args:
            true_labels: Ground truth labels (if available)
        """
        self.true_labels = true_labels
        self.metrics = {}
        
    def calculate_all_metrics(self, features, pred_labels):
        """Calculate all clustering metrics"""
        
        results = {}
        
        # 1. Silhouette Score
        if len(np.unique(pred_labels)) > 1:
            results['silhouette'] = silhouette_score(features, pred_labels)
        else:
            results['silhouette'] = 0
        
        # 2. Calinski-Harabasz Index
        results['calinski_harabasz'] = calinski_harabasz_score(features, pred_labels)
        
        # 3. Davies-Bouldin Index
        results['davies_bouldin'] = davies_bouldin_score(features, pred_labels)
        
        # 4. Adjusted Rand Index (if ground truth available)
        if self.true_labels is not None:
            results['adjusted_rand'] = adjusted_rand_score(self.true_labels, pred_labels)
        
        # 5. Normalized Mutual Information (if ground truth available)
        if self.true_labels is not None:
            results['nmi'] = normalized_mutual_info_score(self.true_labels, pred_labels)
        
        # 6. Cluster Purity (if ground truth available)
        if self.true_labels is not None:
            results['purity'] = self.calculate_purity(pred_labels, self.true_labels)
        
        self.metrics = results
        return results
    
    def calculate_purity(self, pred_labels, true_labels):
        """Calculate cluster purity"""
        contingency_matrix = np.zeros((len(np.unique(pred_labels)), 
                                      len(np.unique(true_labels))))
        
        for pred, true in zip(pred_labels, true_labels):
            contingency_matrix[pred, true] += 1
        
        # Sum of max values in each row
        purity = np.sum(np.max(contingency_matrix, axis=1)) / len(pred_labels)
        return purity
    
    def calculate_inertia(self, features, labels, centroids=None):
        """Calculate within-cluster inertia"""
        if centroids is None:
            from sklearn.cluster import KMeans
            centroids = np.array([features[labels == i].mean(axis=0) 
                                 for i in np.unique(labels)])
        
        inertia = 0
        for i, cluster_label in enumerate(np.unique(labels)):
            cluster_points = features[labels == cluster_label]
            inertia += np.sum((cluster_points - centroids[i]) ** 2)
        
        return inertia
    
    def compare_methods(self, features_dict, labels_dict):
        """Compare multiple clustering methods"""
        
        comparison_results = []
        
        for method_name, features in features_dict.items():
            if method_name in labels_dict:
                labels = labels_dict[method_name]
                metrics = self.calculate_all_metrics(features, labels)
                metrics['method'] = method_name
                comparison_results.append(metrics)
        
        # Create DataFrame for easy comparison
        df = pd.DataFrame(comparison_results)
        
        # Display as table
        table = PrettyTable()
        table.field_names = ['Method'] + [col for col in df.columns if col != 'method']
        
        for _, row in df.iterrows():
            table.add_row([row['method']] + [f"{row[col]:.4f}" if isinstance(row[col], float) else row[col] 
                                           for col in df.columns if col != 'method'])
        
        print("Clustering Method Comparison:")
        print(table)
        
        return df
    
    def visualize_metrics_comparison(self, comparison_df, save_path=None):
        """Visualize metrics comparison across methods"""
        import matplotlib.pyplot as plt
        
        methods = comparison_df['method']
        metrics_to_plot = [col for col in comparison_df.columns 
                          if col not in ['method', 'davies_bouldin']]
        
        fig, axes = plt.subplots(1, len(metrics_to_plot), figsize=(15, 5))
        
        for idx, metric in enumerate(metrics_to_plot):
            ax = axes[idx] if len(metrics_to_plot) > 1 else axes
            values = comparison_df[metric]
            
            bars = ax.bar(range(len(methods)), values)
            ax.set_title(metric.replace('_', ' ').title())
            ax.set_xticks(range(len(methods)))
            ax.set_xticklabels(methods, rotation=45, ha='right')
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{value:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

class VAEEvaluator:
    """Evaluation specific to VAE models"""
    
    @staticmethod
    def calculate_reconstruction_error(model, dataloader, device='cpu'):
        """Calculate reconstruction error"""
        model.eval()
        total_loss = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch in dataloader:
                features = batch['features']
                # Ensure features have channel dim for conv models
                if features.dim() == 3:
                    features = features.unsqueeze(1)
                features = features.to(device)

                if hasattr(model, 'loss_function'):
                    recon_batch, mu, logvar = model(features)
                    loss, bce, kld = model.loss_function(recon_batch, features, mu, logvar)
                else:
                    recon_batch, mu, logvar = model(features)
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
                
                total_loss += loss.item()
                total_samples += features.size(0)
        
        return total_loss / total_samples
    
    @staticmethod
    def extract_latent_features(model, dataloader, device='cpu'):
        """Extract latent features from trained VAE"""
        model.eval()
        all_features = []
        all_mus = []
        all_logvars = []
        all_filenames = []
        
        with torch.no_grad():
            for batch in dataloader:
                features = batch['features']
                if features.dim() == 3:
                    features = features.unsqueeze(1)
                features = features.to(device)

                # Use model forward which should return (recon, mu, logvar)
                recon, mu, logvar = model(features)
                z = model.reparameterize(mu, logvar)

                all_mus.append(mu.cpu().numpy())
                all_logvars.append(logvar.cpu().numpy())
                all_features.append(z.cpu().numpy())
                all_filenames.extend(batch['filename'])
        
        return (np.vstack(all_features), 
                np.vstack(all_mus), 
                np.vstack(all_logvars), 
                all_filenames)