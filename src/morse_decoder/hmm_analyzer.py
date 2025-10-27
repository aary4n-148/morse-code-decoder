"""
Hidden Markov Model analyzer for Morse code detection.

This module implements HMM-based analysis for converting signal power data
into binary on/off sequences for Morse code detection.
"""

import logging
from typing import Optional, Dict, Any, Tuple
import numpy as np
from hmmlearn.hmm import GaussianHMM

from .constants import HMM_CONFIG, get_hmm_config

logger = logging.getLogger(__name__)


class HMMAnalyzer:
    """
    Hidden Markov Model analyzer for Morse code signal processing.
    
    This class uses Gaussian HMM to model the underlying states of Morse code
    signals and predict the most likely sequence of hidden states (on/off).
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize the HMM analyzer with configuration.
        
        Args:
            config: Optional configuration dictionary. If None, uses defaults.
        """
        self.config = config or get_hmm_config()
        self.model: Optional[GaussianHMM] = None
        self.is_trained = False
        
    def preprocess_data(self, observed_data: np.ndarray) -> np.ndarray:
        """
        Preprocess observed data for HMM training.
        
        This includes reshaping to 2D format and Z-score normalization.
        
        Args:
            observed_data: 1D array of observed signal data.
            
        Returns:
            Preprocessed 2D array suitable for HMM training.
        """
        if observed_data.ndim == 1:
            # Reshape to 2D with single feature
            observed_data = observed_data.reshape(-1, 1)
        elif observed_data.ndim != 2:
            raise ValueError(f"Expected 1D or 2D data, got {observed_data.ndim}D")
        
        # Compute mean and standard deviation for normalization
        data_mean = np.mean(observed_data)
        data_std = np.std(observed_data)
        
        if data_std == 0:
            logger.warning("Data has zero standard deviation, skipping normalization")
            return observed_data
        
        # Apply Z-score normalization
        normalized_data = (observed_data - data_mean) / data_std
        
        logger.debug(f"Preprocessed data: shape={normalized_data.shape}, "
                    f"mean={data_mean:.4f}, std={data_std:.4f}")
        
        return normalized_data
    
    def create_model(self) -> GaussianHMM:
        """
        Create a new Gaussian HMM model with configured parameters.
        
        Returns:
            Configured Gaussian HMM model.
        """
        model = GaussianHMM(
            n_components=self.config['n_components'],
            covariance_type=self.config['covariance_type'],
            n_iter=self.config['n_iter'],
            random_state=self.config['random_state']
        )
        
        logger.debug(f"Created HMM model with {self.config['n_components']} components, "
                    f"covariance_type='{self.config['covariance_type']}'")
        
        return model
    
    def fit_model(self, observed_data: np.ndarray) -> GaussianHMM:
        """
        Train the HMM model on observed data.
        
        Args:
            observed_data: 2D array of observed signal data.
            
        Returns:
            Trained HMM model.
            
        Raises:
            ValueError: If data is not suitable for training.
        """
        if len(observed_data) < self.config['n_components']:
            raise ValueError(f"Not enough data points for {self.config['n_components']} components")
        
        # Preprocess the data
        processed_data = self.preprocess_data(observed_data)
        
        # Create and train the model
        self.model = self.create_model()
        
        try:
            self.model.fit(processed_data)
            self.is_trained = True
            
            logger.info(f"HMM model trained successfully on {len(processed_data)} data points")
            
            # Log model statistics
            if hasattr(self.model, 'means_'):
                logger.debug(f"Model means: {self.model.means_.flatten()}")
            if hasattr(self.model, 'covars_'):
                logger.debug(f"Model covariances: {self.model.covars_.flatten()}")
                
        except Exception as e:
            logger.error(f"Error training HMM model: {str(e)}")
            self.is_trained = False
            raise
        
        return self.model
    
    def predict_states(self, observed_data: np.ndarray) -> np.ndarray:
        """
        Predict hidden states for observed data using trained model.
        
        Args:
            observed_data: 2D array of observed signal data.
            
        Returns:
            Array of predicted hidden states.
            
        Raises:
            ValueError: If model is not trained.
        """
        if not self.is_trained or self.model is None:
            raise ValueError("Model must be trained before prediction")
        
        # Preprocess the data
        processed_data = self.preprocess_data(observed_data)
        
        try:
            hidden_states = self.model.predict(processed_data)
            
            logger.debug(f"Predicted {len(hidden_states)} hidden states")
            
            return hidden_states
            
        except Exception as e:
            logger.error(f"Error predicting states: {str(e)}")
            raise
    
    def fit_and_predict(self, observed_data: np.ndarray) -> Tuple[GaussianHMM, np.ndarray]:
        """
        Complete pipeline: train model and predict states.
        
        Args:
            observed_data: 2D array of observed signal data.
            
        Returns:
            Tuple of (trained_model, predicted_states).
        """
        model = self.fit_model(observed_data)
        states = self.predict_states(observed_data)
        
        return model, states
    
    def get_model_stats(self) -> Optional[Dict[str, Any]]:
        """
        Get statistics about the trained model.
        
        Returns:
            Dictionary with model statistics or None if not trained.
        """
        if not self.is_trained or self.model is None:
            return None
        
        stats = {
            'n_components': self.model.n_components,
            'covariance_type': self.model.covariance_type,
            'n_features': self.model.n_features,
        }
        
        if hasattr(self.model, 'means_'):
            stats['means'] = self.model.means_.flatten().tolist()
        
        if hasattr(self.model, 'covars_'):
            stats['covariances'] = self.model.covars_.flatten().tolist()
        
        if hasattr(self.model, 'transmat_'):
            stats['transition_matrix'] = self.model.transmat_.tolist()
        
        if hasattr(self.model, 'startprob_'):
            stats['initial_probabilities'] = self.model.startprob_.tolist()
        
        return stats
    
    def update_config(self, new_config: Dict[str, Any]) -> None:
        """
        Update HMM configuration parameters.
        
        Args:
            new_config: New configuration parameters.
        """
        self.config.update(new_config)
        logger.info("Updated HMM configuration")
        
        # Reset training state since config changed
        self.is_trained = False
        self.model = None
    
    def get_config(self) -> Dict[str, Any]:
        """
        Get current configuration parameters.
        
        Returns:
            Copy of current configuration.
        """
        return self.config.copy()
    
    def validate_config(self) -> bool:
        """
        Validate configuration parameters.
        
        Returns:
            True if configuration is valid, False otherwise.
        """
        try:
            # Check required parameters
            required_params = ['n_components', 'covariance_type', 'n_iter', 'random_state']
            for param in required_params:
                if param not in self.config:
                    logger.error(f"Missing required parameter: {param}")
                    return False
            
            # Validate parameter values
            if self.config['n_components'] < 1:
                logger.error("n_components must be >= 1")
                return False
            
            valid_cov_types = ['full', 'tied', 'diag', 'spherical']
            if self.config['covariance_type'] not in valid_cov_types:
                logger.error(f"Invalid covariance_type. Must be one of: {valid_cov_types}")
                return False
            
            if self.config['n_iter'] < 1:
                logger.error("n_iter must be >= 1")
                return False
            
            logger.debug("Configuration validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Error validating configuration: {str(e)}")
            return False
    
    def reset_model(self) -> None:
        """Reset the model to untrained state."""
        self.model = None
        self.is_trained = False
        logger.debug("Model reset to untrained state")
    
    def save_model(self, filepath: str) -> bool:
        """
        Save trained model to file.
        
        Args:
            filepath: Path to save the model.
            
        Returns:
            True if successful, False otherwise.
        """
        if not self.is_trained or self.model is None:
            logger.error("Cannot save untrained model")
            return False
        
        try:
            # Note: hmmlearn models can be pickled
            import pickle
            with open(filepath, 'wb') as f:
                pickle.dump(self.model, f)
            
            logger.info(f"Model saved to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            return False
    
    def load_model(self, filepath: str) -> bool:
        """
        Load trained model from file.
        
        Args:
            filepath: Path to load the model from.
            
        Returns:
            True if successful, False otherwise.
        """
        try:
            import pickle
            with open(filepath, 'rb') as f:
                self.model = pickle.load(f)
            
            self.is_trained = True
            logger.info(f"Model loaded from {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            return False


