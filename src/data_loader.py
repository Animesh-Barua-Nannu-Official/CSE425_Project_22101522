import os
import torch
from torch.utils.data import Dataset, DataLoader
import librosa
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class HybridMusicDataset(Dataset):
    """Dataset loader for hybrid language music"""
    
    def __init__(self, audio_dir, metadata_path=None, sr=22050, duration=30, 
                 max_files=1000, feature_type='mfcc'):
        """
        Args:
            audio_dir: Directory with audio files
            metadata_path: Path to metadata CSV (optional)
            sr: Sampling rate
            duration: Duration to load (seconds)
            max_files: Maximum files to load
            feature_type: 'mfcc', 'melspectrogram', or 'raw'
        """
        self.audio_dir = Path(audio_dir)
        self.sr = sr
        self.duration = duration
        self.feature_type = feature_type
        self.max_files = max_files
        
        # Get all audio files
        self.audio_files = []
        for ext in ['*.mp3', '*.wav', '*.flac']:
            self.audio_files.extend(list(self.audio_dir.rglob(ext)))
        
        if len(self.audio_files) > max_files:
            self.audio_files = self.audio_files[:max_files]
            
        # Load metadata if available
        self.metadata = None
        if metadata_path and os.path.exists(metadata_path):
            self.metadata = pd.read_csv(metadata_path)
            
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        audio_path = self.audio_files[idx]
        
        try:
            # Load audio
            audio, _ = librosa.load(audio_path, sr=self.sr, 
                                   duration=self.duration)
            
            # Extract features based on type
            if self.feature_type == 'mfcc':
                features = self.extract_mfcc(audio)
            elif self.feature_type == 'melspectrogram':
                features = self.extract_melspectrogram(audio)
            elif self.feature_type == 'raw':
                # Pad/truncate to fixed length
                target_length = self.sr * self.duration
                if len(audio) < target_length:
                    audio = np.pad(audio, (0, target_length - len(audio)))
                else:
                    audio = audio[:target_length]
                features = audio.astype(np.float32)
            else:
                raise ValueError(f"Unknown feature type: {self.feature_type}")
                
            # Get metadata if available
            metadata = {}
            if self.metadata is not None:
                # Match by filename
                fname = audio_path.stem
                metadata = self.metadata[self.metadata['filename'] == fname].to_dict()
                
            return {
                'features': torch.FloatTensor(features),
                'filepath': str(audio_path),
                'filename': audio_path.name,
                'metadata': metadata
            }
            
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            # Return empty tensor
            return {
                'features': torch.zeros(1, 128),
                'filepath': str(audio_path),
                'filename': audio_path.name,
                'metadata': {}
            }
    
    def extract_mfcc(self, audio, n_mfcc=20):
        """Extract MFCC features"""
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=n_mfcc)
        mfcc_delta = librosa.feature.delta(mfcc)
        mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
        features = np.vstack([mfcc, mfcc_delta, mfcc_delta2])
        
        # Standardize time dimension to fixed size
        target_time_steps = 128
        if features.shape[1] < target_time_steps:
            # Pad with zeros
            pad_width = ((0, 0), (0, target_time_steps - features.shape[1]))
            features = np.pad(features, pad_width, mode='constant', constant_values=0)
        else:
            # Truncate
            features = features[:, :target_time_steps]
        
        # Normalize to [0, 1] for BCE loss
        feature_min = features.min()
        feature_max = features.max()
        if feature_max > feature_min:
            features = (features - feature_min) / (feature_max - feature_min)
        else:
            features = np.zeros_like(features)
        
        return features.astype(np.float32)
    
    def extract_melspectrogram(self, audio, n_mels=128):
        """Extract Mel-spectrogram"""
        mel_spec = librosa.feature.melspectrogram(y=audio, sr=self.sr, n_mels=n_mels)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Standardize time dimension to fixed size
        target_time_steps = 128
        if mel_spec_db.shape[1] < target_time_steps:
            # Pad with zeros
            pad_width = ((0, 0), (0, target_time_steps - mel_spec_db.shape[1]))
            mel_spec_db = np.pad(mel_spec_db, pad_width, mode='constant', constant_values=0)
        else:
            # Truncate
            mel_spec_db = mel_spec_db[:, :target_time_steps]
        
        # Normalize to [0, 1] for BCE loss
        feature_min = mel_spec_db.min()
        feature_max = mel_spec_db.max()
        if feature_max > feature_min:
            mel_spec_db = (mel_spec_db - feature_min) / (feature_max - feature_min)
        else:
            mel_spec_db = np.zeros_like(mel_spec_db)
        
        return mel_spec_db.astype(np.float32)