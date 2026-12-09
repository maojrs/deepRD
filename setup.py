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
      'deepRD.noiseSampler.cvae',
      'deepRD.noiseSampler.e3cvae',
      'deepRD.noiseSampler.e3cvae.reproduce',
      'deepRD.noiseSampler.diagnostics',
      'deepRD.noiseSampler.corrections',
      'deepRD.noiseSampler.data',
      'deepRD.potentials',
      'deepRD.reactionIntegrators',
      'deepRD.reactionModels',
      'deepRD.tools'
      ],
      package_data={
      'deepRD.noiseSampler.e3cvae.reproduce': ['configs/*.yaml', 'README.md']
      },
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
