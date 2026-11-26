from setuptools import find_packages, setup
from glob import glob


package_name = 'pepper_ai'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),

    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Daniele',
    maintainer_email='stormtzx@gmail.com',
    description='TODO: Package description',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },    entry_points={
        'console_scripts': [            
             'agent=pepper_ai.agent:main',
             'supervisor=pepper_ai.supervisor:main',
             'test_node=pepper_ai.test_node:main',
             'llm_manager=pepper_ai.llm_manager:main'
        ],
    },
)
