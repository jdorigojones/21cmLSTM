'''
Name: 21cmLSTM/Global21cmLSTM/wrapper.py
Author: Johnny Dorigo Jones
Original: May 2022, Edited: November 2025 to include classes for predicting both beam-weighted foreground
Description: A model class which wraps around the 21cmLSTM module for signal model evaluations
'''
from __future__ import division
import time
import os
import numpy as np
from pylinex import LoadableModel
import Global21cmLSTM as Global21cmLSTM
from Global21cmLSTM.eval_foreground_LST import evaluate_foreground1
from Global21cmLSTM.eval_foreground_LST import evaluate_foreground2
from Global21cmLSTM.eval_foreground_LST import evaluate_foreground3
from Global21cmLSTM.eval_foreground_LST import evaluate_foreground4
from Global21cmLSTM.eval_foreground_LST import evaluate_foreground5
from Global21cmLSTM.eval_foreground_LST import evaluate_foreground6
from Global21cmLSTM.eval_foreground_LST import evaluate_foreground7
from Global21cmLSTM.eval_foreground_LST import evaluate_foreground8
from Global21cmLSTM.eval_foreground_LST import evaluate_foreground9
from Global21cmLSTM.eval_foreground_LST import evaluate_foreground10

try:
	# this runs with no issues in python 2 but raises error in python 3
	basestring
except:
	# this try/except allows for python 2/3 compatible string type checking
	basestring = str

#PATH = f"{os.environ.get('AUX_DIR', os.environ.get('HOME'))}/.Global21cmLSTM/"
PATH = '/projects/jodo2960/beam_weighted_foreground/'
model_save_path_foreground1 = PATH+"models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST1_21cmLSTM_3layer_new.h5" #emulator_foreground_beam_10regions_meansub_21cmLSTM_3layer #emulator_foreground_beam_meansub_21cmLSTM_3layer
model_save_path_foreground2 = PATH+"models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST2_21cmLSTM_3layer_new.h5" #emulator_foreground_beam_10regions_meansub_21cmLSTM_3layer #emulator_foreground_beam_meansub_21cmLSTM_3layer
model_save_path_foreground3 = PATH+"models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST3_21cmLSTM_3layer_new.h5" #emulator_foreground_beam_10regions_meansub_21cmLSTM_3layer #emulator_foreground_beam_meansub_21cmLSTM_3layer
model_save_path_foreground4 = PATH+"models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST4_21cmLSTM_3layer_new.h5" #emulator_foreground_beam_10regions_meansub_21cmLSTM_3layer #emulator_foreground_beam_meansub_21cmLSTM_3layer
model_save_path_foreground5 = PATH+"models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST5_21cmLSTM_3layer_new.h5" #emulator_foreground_beam_10regions_meansub_21cmLSTM_3layer #emulator_foreground_beam_meansub_21cmLSTM_3layer
model_save_path_foreground6 = PATH+"models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST6_21cmLSTM_3layer_new.h5"
model_save_path_foreground7 = PATH+"models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST7_21cmLSTM_3layer_new.h5"
model_save_path_foreground8 = PATH+"models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST8_21cmLSTM_3layer_new.h5"
model_save_path_foreground9 = PATH+"models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST9_21cmLSTM_3layer_new.h5"
model_save_path_foreground10 = PATH+"models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST10_21cmLSTM_3layer_new.h5"

class predict_foreground1(LoadableModel):
	def __init__(self, parameters, model_path=model_save_path_foreground1):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		model_path : str
	 		The path to the saved 21cmLSTM model instance
    			Default: '/projects/jodo2960/beam_weighted_foreground/models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST1_21cmLSTM_3layer_new.h5'
       		'''
		self.parameters = parameters
		self.model_path = model_path
	
	@property
	def parameters(self):
		"""
  		Property storing an array of parameters for this model
    		"""
		return self._parameters
	
	@parameters.setter
	def parameters(self, value):
		"""
  		Setter for the array of parameters for this model
    		value: array of parameters to give to the evaluate_on_foreground.__call__() function
      		"""
		self._parameters = [element for element in value]
	
	@property
	def neural_network_predictor(self):
		if not hasattr(self, '_neural_network_predictor'):
			self._neural_network_predictor = evaluate_foreground1(model_path=self.model_path)
		return self._neural_network_predictor
	
	def __call__(self, parameters):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		'''
		signal = self.neural_network_predictor(parameters)
		return signal

class predict_foreground2(LoadableModel):
	def __init__(self, parameters, model_path=model_save_path_foreground2):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		model_path : str
	 		The path to the saved 21cmLSTM model instance
    			Default: '/projects/jodo2960/beam_weighted_foreground/models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST2_21cmLSTM_3layer_new.h5'
       		'''
		self.parameters = parameters
		self.model_path = model_path
	
	@property
	def parameters(self):
		"""
  		Property storing an array of parameters for this model
    		"""
		return self._parameters
	
	@parameters.setter
	def parameters(self, value):
		"""
  		Setter for the array of parameters for this model
    		value: array of parameters to give to the evaluate_on_foreground.__call__() function
      		"""
		self._parameters = [element for element in value]
	
	@property
	def neural_network_predictor(self):
		if not hasattr(self, '_neural_network_predictor'):
			self._neural_network_predictor = evaluate_foreground2(model_path=self.model_path)
		return self._neural_network_predictor
	
	def __call__(self, parameters):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		'''
		signal = self.neural_network_predictor(parameters)
		return signal

class predict_foreground3(LoadableModel):
	def __init__(self, parameters, model_path=model_save_path_foreground3):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		model_path : str
	 		The path to the saved 21cmLSTM model instance
    			Default: '/projects/jodo2960/beam_weighted_foreground/models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST3_21cmLSTM_3layer_new.h5'
       		'''
		self.parameters = parameters
		self.model_path = model_path
	
	@property
	def parameters(self):
		"""
  		Property storing an array of parameters for this model
    		"""
		return self._parameters
	
	@parameters.setter
	def parameters(self, value):
		"""
  		Setter for the array of parameters for this model
    		value: array of parameters to give to the evaluate_on_foreground.__call__() function
      		"""
		self._parameters = [element for element in value]
	
	@property
	def neural_network_predictor(self):
		if not hasattr(self, '_neural_network_predictor'):
			self._neural_network_predictor = evaluate_foreground3(model_path=self.model_path)
		return self._neural_network_predictor
	
	def __call__(self, parameters):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		'''
		signal = self.neural_network_predictor(parameters)
		return signal

class predict_foreground4(LoadableModel):
	def __init__(self, parameters, model_path=model_save_path_foreground4):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		model_path : str
	 		The path to the saved 21cmLSTM model instance
    			Default: '/projects/jodo2960/beam_weighted_foreground/models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST4_21cmLSTM_3layer_new.h5'
       		'''
		self.parameters = parameters
		self.model_path = model_path
	
	@property
	def parameters(self):
		"""
  		Property storing an array of parameters for this model
    		"""
		return self._parameters
	
	@parameters.setter
	def parameters(self, value):
		"""
  		Setter for the array of parameters for this model
    		value: array of parameters to give to the evaluate_on_foreground.__call__() function
      		"""
		self._parameters = [element for element in value]
	
	@property
	def neural_network_predictor(self):
		if not hasattr(self, '_neural_network_predictor'):
			self._neural_network_predictor = evaluate_foreground4(model_path=self.model_path)
		return self._neural_network_predictor
	
	def __call__(self, parameters):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		'''
		signal = self.neural_network_predictor(parameters)
		return signal

class predict_foreground5(LoadableModel):
	def __init__(self, parameters, model_path=model_save_path_foreground5):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		model_path : str
	 		The path to the saved 21cmLSTM model instance
    			Default: '/projects/jodo2960/beam_weighted_foreground/models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST5_21cmLSTM_3layer_new.h5'
       		'''
		self.parameters = parameters
		self.model_path = model_path
	
	@property
	def parameters(self):
		"""
  		Property storing an array of parameters for this model
    		"""
		return self._parameters
	
	@parameters.setter
	def parameters(self, value):
		"""
  		Setter for the array of parameters for this model
    		value: array of parameters to give to the evaluate_on_foreground.__call__() function
      		"""
		self._parameters = [element for element in value]
	
	@property
	def neural_network_predictor(self):
		if not hasattr(self, '_neural_network_predictor'):
			self._neural_network_predictor = evaluate_foreground5(model_path=self.model_path)
		return self._neural_network_predictor
	
	def __call__(self, parameters):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		'''
		signal = self.neural_network_predictor(parameters)
		return signal

class predict_foreground6(LoadableModel):
	def __init__(self, parameters, model_path=model_save_path_foreground6):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		model_path : str
	 		The path to the saved 21cmLSTM model instance
    			Default: '/projects/jodo2960/beam_weighted_foreground/models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST6_21cmLSTM_3layer_new.h5'
       		'''
		self.parameters = parameters
		self.model_path = model_path
	
	@property
	def parameters(self):
		"""
  		Property storing an array of parameters for this model
    		"""
		return self._parameters
	
	@parameters.setter
	def parameters(self, value):
		"""
  		Setter for the array of parameters for this model
    		value: array of parameters to give to the evaluate_on_foreground.__call__() function
      		"""
		self._parameters = [element for element in value]
	
	@property
	def neural_network_predictor(self):
		if not hasattr(self, '_neural_network_predictor'):
			self._neural_network_predictor = evaluate_foreground6(model_path=self.model_path)
		return self._neural_network_predictor
	
	def __call__(self, parameters):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		'''
		signal = self.neural_network_predictor(parameters)
		return signal

class predict_foreground7(LoadableModel):
	def __init__(self, parameters, model_path=model_save_path_foreground7):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		model_path : str
	 		The path to the saved 21cmLSTM model instance
    			Default: '/projects/jodo2960/beam_weighted_foreground/models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST7_21cmLSTM_3layer_new.h5'
       		'''
		self.parameters = parameters
		self.model_path = model_path
	
	@property
	def parameters(self):
		"""
  		Property storing an array of parameters for this model
    		"""
		return self._parameters
	
	@parameters.setter
	def parameters(self, value):
		"""
  		Setter for the array of parameters for this model
    		value: array of parameters to give to the evaluate_on_foreground.__call__() function
      		"""
		self._parameters = [element for element in value]
	
	@property
	def neural_network_predictor(self):
		if not hasattr(self, '_neural_network_predictor'):
			self._neural_network_predictor = evaluate_foreground7(model_path=self.model_path)
		return self._neural_network_predictor
	
	def __call__(self, parameters):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		'''
		signal = self.neural_network_predictor(parameters)
		return signal

class predict_foreground8(LoadableModel):
	def __init__(self, parameters, model_path=model_save_path_foreground8):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		model_path : str
	 		The path to the saved 21cmLSTM model instance
    			Default: '/projects/jodo2960/beam_weighted_foreground/models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST8_21cmLSTM_3layer_new.h5'
       		'''
		self.parameters = parameters
		self.model_path = model_path
	
	@property
	def parameters(self):
		"""
  		Property storing an array of parameters for this model
    		"""
		return self._parameters
	
	@parameters.setter
	def parameters(self, value):
		"""
  		Setter for the array of parameters for this model
    		value: array of parameters to give to the evaluate_on_foreground.__call__() function
      		"""
		self._parameters = [element for element in value]
	
	@property
	def neural_network_predictor(self):
		if not hasattr(self, '_neural_network_predictor'):
			self._neural_network_predictor = evaluate_foreground8(model_path=self.model_path)
		return self._neural_network_predictor
	
	def __call__(self, parameters):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		'''
		signal = self.neural_network_predictor(parameters)
		return signal

class predict_foreground9(LoadableModel):
	def __init__(self, parameters, model_path=model_save_path_foreground9):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		model_path : str
	 		The path to the saved 21cmLSTM model instance
    			Default: '/projects/jodo2960/beam_weighted_foreground/models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST9_21cmLSTM_3layer_new.h5'
       		'''
		self.parameters = parameters
		self.model_path = model_path
	
	@property
	def parameters(self):
		"""
  		Property storing an array of parameters for this model
    		"""
		return self._parameters
	
	@parameters.setter
	def parameters(self, value):
		"""
  		Setter for the array of parameters for this model
    		value: array of parameters to give to the evaluate_on_foreground.__call__() function
      		"""
		self._parameters = [element for element in value]
	
	@property
	def neural_network_predictor(self):
		if not hasattr(self, '_neural_network_predictor'):
			self._neural_network_predictor = evaluate_foreground9(model_path=self.model_path)
		return self._neural_network_predictor
	
	def __call__(self, parameters):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		'''
		signal = self.neural_network_predictor(parameters)
		return signal

class predict_foreground10(LoadableModel):
	def __init__(self, parameters, model_path=model_save_path_foreground10):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		model_path : str
	 		The path to the saved 21cmLSTM model instance
    			Default: '/projects/jodo2960/beam_weighted_foreground/models/emulator_foreground_beam_4regions_spectralindex_meansub_full_LST10_21cmLSTM_3layer_new.h5'
       		'''
		self.parameters = parameters
		self.model_path = model_path
	
	@property
	def parameters(self):
		"""
  		Property storing an array of parameters for this model
    		"""
		return self._parameters
	
	@parameters.setter
	def parameters(self, value):
		"""
  		Setter for the array of parameters for this model
    		value: array of parameters to give to the evaluate_on_foreground.__call__() function
      		"""
		self._parameters = [element for element in value]
	
	@property
	def neural_network_predictor(self):
		if not hasattr(self, '_neural_network_predictor'):
			self._neural_network_predictor = evaluate_foreground10(model_path=self.model_path)
		return self._neural_network_predictor
	
	def __call__(self, parameters):
		'''
  		parameters: np.ndarray
    			list of parameters to accept as input
       		'''
		signal = self.neural_network_predictor(parameters)
		return signal
