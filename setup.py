from setuptools import setup

setup(name='deepRD',
      version='0.1',
      description='Deep learning tools for reaction-diffusion dynamics',
      author='Mauricio J. del Razo',
      author_email='maojrs@gmail.com',
      url='',
      packages=[
      'deepRD',
      'deepRD.diffusionIntegrators',
      'deepRD.noiseSampler',
      'deepRD.noiseSampler.cvaeModels',
      'deepRD.noiseSampler.cvaeModels.cvae',
      'deepRD.noiseSampler.cvaeModels.e3cvae',
      'deepRD.noiseSampler.cvaeModels.corrections',
      'deepRD.noiseSampler.cvaeModels.data',
      'deepRD.noiseSampler.cvaeModels.diagnostics',
      'deepRD.potentials',
      'deepRD.reactionIntegrators',
      'deepRD.reactionModels',
      'deepRD.tools'
      ],
      install_requires=[
      'numpy',
      'scipy',
      'matplotlib',
      'h5py',
      'joblib'
      ],
      extras_require={
      # Neural-network noise samplers (CVAE and E(3)-equivariant CVAE)
      'nn': [
      'torch',
      'e3nn',
      'scikit-learn',
      'pyyaml',
      'tqdm'
      ]
      },
      test_suite='nose.collector',
      tests_require=['nose']
      )
