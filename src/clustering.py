import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
import warnings
warnings.filterwarnings('ignore')

class MusicClustering:
    """Clustering methods for music data"""
    
    def __init__(self, n_clusters=8, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.models = {}
        self.labels = {}
        
    def kmeans_cluster(self, features, n_clusters=None):
        """K-Means clustering"""
        if n_clusters is None:
            n_clusters = self.n_clusters
            
        kmeans = KMeans(n_clusters=n_clusters, 
                       random_state=self.random_state,
                       n_init=10)
        labels = kmeans.fit_predict(features)
        self.models['kmeans'] = kmeans
        self.labels['kmeans'] = labels
        return labels
    
    def hierarchical_cluster(self, features, n_clusters=None, linkage='ward'):
        """Agglomerative hierarchical clustering"""
        if n_clusters is None:
            n_clusters = self.n_clusters
            
        agg = AgglomerativeClustering(n_clusters=n_clusters, 
                                     linkage=linkage)
        labels = agg.fit_predict(features)
        self.models['hierarchical'] = agg
        self.labels['hierarchical'] = labels
        return labels
    
    def dbscan_cluster(self, features, eps=0.5, min_samples=5):
        """DBSCAN clustering"""
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(features)
        self.models['dbscan'] = dbscan
        self.labels['dbscan'] = labels
        return labels
    
    def gmm_cluster(self, features, n_clusters=None):
        """Gaussian Mixture Model clustering"""
        if n_clusters is None:
            n_clusters = self.n_clusters
            
        gmm = GaussianMixture(n_components=n_clusters,
                            random_state=self.random_state)
        labels = gmm.fit_predict(features)
        self.models['gmm'] = gmm
        self.labels['gmm'] = labels
        return labels
    
    def find_optimal_clusters(self, features, method='kmeans', max_clusters=15):
        """Find optimal number of clusters using elbow method and silhouette score"""
        from sklearn.metrics import silhouette_score
        
        inertias = []
        silhouette_scores = []
        
        for k in range(2, max_clusters + 1):
            if method == 'kmeans':
                kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
                labels = kmeans.fit_predict(features)
                inertias.append(kmeans.inertia_)
            elif method == 'gmm':
                gmm = GaussianMixture(n_components=k, random_state=self.random_state)
                labels = gmm.fit_predict(features)
                inertias.append(gmm.bic(features))
            else:
                raise ValueError(f"Unsupported method: {method}")
            
            if len(set(labels)) > 1:  # Need at least 2 clusters for silhouette
                silhouette_scores.append(silhouette_score(features, labels))
            else:
                silhouette_scores.append(0)
        
        return inertias, silhouette_scores
    
    def reduce_dimensions(self, features, method='pca', n_components=2):
        """Dimensionality reduction for visualization"""
        if method == 'pca':
            reducer = PCA(n_components=n_components, random_state=self.random_state)
        elif method == 'tsne':
            reducer = TSNE(n_components=n_components, 
                          random_state=self.random_state,
                          perplexity=30)
        elif method == 'umap':
            reducer = umap.UMAP(n_components=n_components,
                               random_state=self.random_state)
        else:
            raise ValueError(f"Unknown reduction method: {method}")
        
        reduced_features = reducer.fit_transform(features)
        return reduced_features, reducer

class HybridClustering:
    """Multi-modal clustering combining audio and lyrics features"""
    
    def __init__(self, weights=None):
        """
        Args:
            weights: Dictionary with weights for each modality
                    e.g., {'audio': 0.6, 'lyrics': 0.4}
        """
        self.weights = weights or {'audio': 0.7, 'lyrics': 0.3}
        self.normalize_weights()
        
    def normalize_weights(self):
        """Normalize weights to sum to 1"""
        total = sum(self.weights.values())
        for key in self.weights:
            self.weights[key] /= total
    
    def combine_features(self, audio_features, lyrics_features):
        """Combine multi-modal features with weighting"""
        # Normalize each modality
        audio_norm = (audio_features - audio_features.mean(axis=0)) / (audio_features.std(axis=0) + 1e-8)
        lyrics_norm = (lyrics_features - lyrics_features.mean(axis=0)) / (lyrics_features.std(axis=0) + 1e-8)
        
        # Weighted combination
        combined = (self.weights['audio'] * audio_norm + 
                   self.weights['lyrics'] * lyrics_norm)
        
        return combined
    
    def cluster(self, audio_features, lyrics_features=None, method='kmeans', n_clusters=8):
        """Perform clustering on combined features"""
        
        if lyrics_features is None:
            # Use only audio features
            features = audio_features
        else:
            # Combine audio and lyrics
            features = self.combine_features(audio_features, lyrics_features)
        
        # Apply clustering
        clustering = MusicClustering(n_clusters=n_clusters)
        
        if method == 'kmeans':
            labels = clustering.kmeans_cluster(features)
        elif method == 'hierarchical':
            labels = clustering.hierarchical_cluster(features)
        elif method == 'dbscan':
            labels = clustering.dbscan_cluster(features)
        elif method == 'gmm':
            labels = clustering.gmm_cluster(features)
        else:
            raise ValueError(f"Unknown clustering method: {method}")
        
        return labels, features