"""
Tests for HMM analyzer module.
"""

import pytest
import numpy as np
import tempfile
import os

from morse_decoder.hmm_analyzer import HMMAnalyzer


class TestHMMAnalyzer:
    """Test cases for HMMAnalyzer class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.analyzer = HMMAnalyzer()
        
        # Create test data with clear state separation
        np.random.seed(42)
        self.test_data = np.concatenate([
            np.random.normal(0.5, 0.1, 50),   # State 1
            np.random.normal(-0.5, 0.1, 50),  # State 2
            np.random.normal(0.5, 0.1, 50),   # State 1
            np.random.normal(-0.5, 0.1, 50)   # State 2
        ])
    
    def test_initialization(self):
        """Test HMMAnalyzer initialization."""
        analyzer = HMMAnalyzer()
        assert analyzer.model is None
        assert analyzer.is_trained is False
        assert analyzer.config is not None
    
    def test_preprocess_data_1d(self):
        """Test preprocessing of 1D data."""
        processed = self.analyzer.preprocess_data(self.test_data)
        
        assert processed.ndim == 2
        assert processed.shape[1] == 1
        assert processed.shape[0] == len(self.test_data)
        
        # Check normalization
        assert abs(np.mean(processed)) < 1e-10
        assert abs(np.std(processed) - 1.0) < 1e-10
    
    def test_preprocess_data_2d(self):
        """Test preprocessing of 2D data."""
        data_2d = self.test_data.reshape(-1, 1)
        processed = self.analyzer.preprocess_data(data_2d)
        
        assert processed.ndim == 2
        assert processed.shape == data_2d.shape
    
    def test_preprocess_data_zero_std(self):
        """Test preprocessing with zero standard deviation."""
        constant_data = np.ones(100)
        processed = self.analyzer.preprocess_data(constant_data)
        
        # Should return original data when std is zero
        assert np.array_equal(processed.flatten(), constant_data)
    
    def test_preprocess_data_invalid_dimensions(self):
        """Test preprocessing with invalid dimensions."""
        invalid_data = np.random.random((10, 10, 10))  # 3D data
        
        with pytest.raises(ValueError, match="Expected 1D or 2D data"):
            self.analyzer.preprocess_data(invalid_data)
    
    def test_create_model(self):
        """Test model creation."""
        model = self.analyzer.create_model()
        
        assert model is not None
        assert model.n_components == self.analyzer.config['n_components']
        assert model.covariance_type == self.analyzer.config['covariance_type']
    
    def test_fit_model(self):
        """Test model training."""
        model = self.analyzer.fit_model(self.test_data)
        
        assert model is not None
        assert self.analyzer.is_trained is True
        assert self.analyzer.model is not None
    
    def test_fit_model_insufficient_data(self):
        """Test model training with insufficient data."""
        # Create data with fewer points than components
        insufficient_data = np.array([1, 2])  # Only 2 points, but 2 components
        
        with pytest.raises(ValueError, match="Not enough data points"):
            self.analyzer.fit_model(insufficient_data)
    
    def test_predict_states_without_training(self):
        """Test prediction without training."""
        with pytest.raises(ValueError, match="Model must be trained"):
            self.analyzer.predict_states(self.test_data)
    
    def test_predict_states(self):
        """Test state prediction."""
        # First train the model
        self.analyzer.fit_model(self.test_data)
        
        # Then predict states
        states = self.analyzer.predict_states(self.test_data)
        
        assert len(states) == len(self.test_data)
        assert all(state in [0, 1] for state in states)  # Binary states
    
    def test_fit_and_predict(self):
        """Test complete training and prediction pipeline."""
        model, states = self.analyzer.fit_and_predict(self.test_data)
        
        assert model is not None
        assert len(states) == len(self.test_data)
        assert self.analyzer.is_trained is True
    
    def test_get_model_stats_untrained(self):
        """Test getting model stats when not trained."""
        stats = self.analyzer.get_model_stats()
        assert stats is None
    
    def test_get_model_stats_trained(self):
        """Test getting model stats when trained."""
        self.analyzer.fit_model(self.test_data)
        stats = self.analyzer.get_model_stats()
        
        assert stats is not None
        assert 'n_components' in stats
        assert 'covariance_type' in stats
        assert 'n_features' in stats
        assert 'means' in stats
        assert 'covariances' in stats
    
    def test_update_config(self):
        """Test configuration update."""
        new_config = {'n_components': 3, 'n_iter': 50}
        self.analyzer.update_config(new_config)
        
        assert self.analyzer.config['n_components'] == 3
        assert self.analyzer.config['n_iter'] == 50
        assert self.analyzer.is_trained is False  # Should reset training state
    
    def test_get_config(self):
        """Test configuration retrieval."""
        config = self.analyzer.get_config()
        
        assert isinstance(config, dict)
        assert 'n_components' in config
        assert 'covariance_type' in config
        assert 'n_iter' in config
        assert 'random_state' in config
    
    def test_validate_config_valid(self):
        """Test configuration validation with valid config."""
        result = self.analyzer.validate_config()
        assert result is True
    
    def test_validate_config_invalid_components(self):
        """Test configuration validation with invalid components."""
        self.analyzer.config['n_components'] = 0
        
        result = self.analyzer.validate_config()
        assert result is False
    
    def test_validate_config_invalid_covariance_type(self):
        """Test configuration validation with invalid covariance type."""
        self.analyzer.config['covariance_type'] = 'invalid'
        
        result = self.analyzer.validate_config()
        assert result is False
    
    def test_validate_config_invalid_iterations(self):
        """Test configuration validation with invalid iterations."""
        self.analyzer.config['n_iter'] = 0
        
        result = self.analyzer.validate_config()
        assert result is False
    
    def test_reset_model(self):
        """Test model reset."""
        # First train the model
        self.analyzer.fit_model(self.test_data)
        assert self.analyzer.is_trained is True
        
        # Then reset
        self.analyzer.reset_model()
        assert self.analyzer.is_trained is False
        assert self.analyzer.model is None
    
    def test_save_model_untrained(self):
        """Test saving untrained model."""
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp_file:
            result = self.analyzer.save_model(tmp_file.name)
            assert result is False
    
    def test_save_and_load_model(self):
        """Test saving and loading trained model."""
        # Train the model
        self.analyzer.fit_model(self.test_data)
        
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as tmp_file:
            # Save the model
            save_result = self.analyzer.save_model(tmp_file.name)
            assert save_result is True
            
            # Create new analyzer and load the model
            new_analyzer = HMMAnalyzer()
            load_result = new_analyzer.load_model(tmp_file.name)
            assert load_result is True
            assert new_analyzer.is_trained is True
            assert new_analyzer.model is not None
            
            # Clean up
            os.unlink(tmp_file.name)
    
    def test_load_model_file_not_found(self):
        """Test loading model from non-existent file."""
        result = self.analyzer.load_model("nonexistent.pkl")
        assert result is False
    
    def test_custom_config_initialization(self):
        """Test initialization with custom configuration."""
        custom_config = {
            'n_components': 3,
            'covariance_type': 'full',
            'n_iter': 50,
            'random_state': 123
        }
        
        analyzer = HMMAnalyzer(config=custom_config)
        assert analyzer.config == custom_config
    
    def test_random_state_reproducibility(self):
        """Test that random state ensures reproducible results."""
        # Create two analyzers with same random state
        analyzer1 = HMMAnalyzer()
        analyzer2 = HMMAnalyzer()
        
        # Train both with same data
        model1, states1 = analyzer1.fit_and_predict(self.test_data)
        model2, states2 = analyzer2.fit_and_predict(self.test_data)
        
        # Results should be identical due to same random state
        assert np.array_equal(states1, states2)


