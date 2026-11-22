"""Approved shared laptop policy-fixture reference, not participant preferences.

Hashes pin the preserved454 source baseline scene and upstream laptop URDF,
independently rechecked on CS01. Derived build records cannot nominate another
source and call it454. Source geometry remains private; these are content IDs.
"""
LAPTOP_USE_IDS=(454,459,464,466,474,476,478,485,489,493,494,500)
REFERENCE_CLIP_ID=454
REFERENCE_QUERY_ID='s10/laptop_use_02'
REFERENCE_INPUT_SCENE_SHA256='303c062af15b75be09caa5af5c33a71d864410ef69268cd3cf4392f20601f3c7'
REFERENCE_URDF_SHA256='c5f3fe710378b6a9186868a192f9032286a39f385714b833c78132d527b74650'


def verify_reference_inputs(build):
    hashes=build.get('input_sha256',{})
    scene={v for k,v in hashes.items() if k.replace('\\','/').endswith('/scene.usdc')}
    urdf={v for k,v in hashes.items() if k.replace('\\','/').endswith('/laptop.urdf')}
    if REFERENCE_INPUT_SCENE_SHA256 not in scene or REFERENCE_URDF_SHA256 not in urdf:
        raise ValueError('Fixture does not derive from the approved454 source scene and laptop URDF')
